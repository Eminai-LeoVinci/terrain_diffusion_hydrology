package com.github.xandergos.terraindiffusionmc.world.river;

import com.github.xandergos.terraindiffusionmc.biome.BiomePalette;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.infinitetensor.FloatTensor;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.WorldPipelineModelConfig;
import com.github.xandergos.terraindiffusionmc.world.HeightConverter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.FutureTask;

/**
 * {@link RiverProvider} backed by Terrain Diffusion's <i>coarse</i> elevation map.
 *
 * <p>Rivers must follow the real generated terrain and reach the real oceans ("faithful"), but
 * sampling the full ML heightmap to route a continental network would be far too expensive. This
 * provider instead reads the model's coarse map — the same ~100× cheaper path the spawn finder and
 * the explorer use — to drive a {@link RiverRouting} network, and caches the built routing per
 * large region so the cost is paid once per region rather than per column.</p>
 *
 * <h2>How a column is answered</h2>
 * <ol>
 *   <li>The column's coarse cell decides which <b>region</b> it belongs to. A region covers
 *       {@link #REGION_CELLS}&times;{@link #REGION_CELLS} coarse cells and is fetched with a
 *       {@link #HALO_CELLS}-cell halo so flow directions near the inner edge see their downhill
 *       neighbour.</li>
 *   <li>The region's {@link RiverRouting} is built lazily (Barnes depression-fill &rarr; D8 flow
 *       &rarr; accumulation) from coarse elevation, then cached.</li>
 *   <li>{@link RiverRouting#sampleColumn} gives channel membership, a monotonically-descending
 *       water surface (metres), and a flow-scaled half-width. The water surface is converted to a
 *       block Y with the <i>same</i> {@link HeightConverter} the terrain uses, and the bed is a
 *       parabolic dip below it (deepest at the centreline, tapering to the banks).</li>
 * </ol>
 *
 * <h2>Calibration</h2>
 * <p>The coarse map is an approximation of the full heightmap, so the coarse-elevation&rarr;block-Y
 * mapping is the main in-game tuning knob (see {@link #WATER_INSET_BLOCKS}). The network density and
 * channel size knobs ({@link #RIVER_THRESHOLD}, {@link #BASE_HALF_WIDTH},
 * {@link #WIDTH_PER_SQRT_FLOW}, {@link #MAX_CHANNEL_DEPTH_BLOCKS}) are deliberately collected here as
 * constants; expect a build&rarr;test&rarr;tune loop, like the caves work.</p>
 *
 * <h2>Known v1 limitations</h2>
 * <ul>
 *   <li>Flow accumulation is per-region, so a through-flowing river's drainage area is undercounted
 *       far from its source; a major river can fade at a region seam. Regions are large
 *       ({@code REGION_CELLS} cells &asymp; tens of thousands of blocks) so seams are rare near
 *       spawn. A global/overlapping accumulation pass is future work.</li>
 *   <li>The water surface comes purely from the coarse map; where the coarse map over-predicts local
 *       height the river can sit slightly above the finer terrain. Raising {@link #WATER_INSET_BLOCKS}
 *       mitigates it; a fine-height clamp is future work.</li>
 * </ul>
 *
 * <p>Thread-safe: {@link #sample} is called concurrently from chunk-generation workers. Region
 * builds are deduplicated through a {@link FutureTask} per region (mirroring
 * {@link LocalTerrainProvider}'s pattern) and the underlying coarse fetch is serialised on the
 * inference thread.</p>
 */
public final class CachedCoarseRiverProvider implements RiverProvider {
    private static final Logger LOG = LoggerFactory.getLogger(CachedCoarseRiverProvider.class);

    // --- Region tiling (coarse-cell units) ---
    /** Inner coarse cells per region edge. One cell = 32*latentCompression*scale blocks (~512 @ scale 2). */
    private static final int REGION_CELLS = 48;
    /** Extra cells fetched around the inner region so edge flow directions and accumulation have context. */
    private static final int HALO_CELLS = 12;

    // --- River-network tuning (calibration knobs; expect in-game iteration) ---
    /** Drainage accumulation (in cells) an edge needs before it counts as a river. Lower = more rivers. */
    private static final double RIVER_THRESHOLD = 40.0;
    /** Smallest-stream half-width, in blocks. */
    private static final double BASE_HALF_WIDTH = 3.0;
    /** Blocks of half-width added per sqrt(accumulation) — big rivers get wider. */
    private static final double WIDTH_PER_SQRT_FLOW = 0.8;
    /** Deepest carve below the water surface, at the channel centreline (tapers to 0 at the banks). */
    private static final int MAX_CHANNEL_DEPTH_BLOCKS = 6;
    /** Base feathered-bank reach beyond the water half-width, in blocks (widened further for tall cuts). */
    private static final double BANK_TAPER_BLOCKS = 34.0;
    /** Superseded by the height-scaled feather below; kept as a reference knob (no longer read). */
    private static final double BANK_TAPER_SLOPE = 0.35;
    /** Max feathered-bank reach beyond the water half-width, in blocks (tall cuts get the widest apron). */
    private static final double BANK_TAPER_MAX_BLOCKS = 96.0;
    /** Extra UPHILL-CUT apron reach per block of wall height -- taller cuts feather much WIDER so they round over into a gentle slope, never a wall. */
    private static final double FEATHER_PER_WALL_BLOCK = 2.2;
    /** Superseded by the smoothstep apron profile (rounds over at the hilltop); kept as a reference knob. */
    private static final double BANK_PROFILE_EXP = 1.7;
    /**
     * Peak +/- wobble of the apron's outer edge, in blocks. Drives how far the bank/cliff face advances
     * and recedes ALONG the river (so a cliff "regresses backwards/forwards" instead of reading as one
     * flat wall). The wobble field ({@link #bankEdgeNoise}) is long-wavelength, so this is a smooth
     * in/out undulation, not a jagged edge. Raise for a more broken, natural cliff line.
     */
    private static final double BANK_EDGE_VARIATION = 10.0;
    /** Fallback wall height (blocks) used to size the apron when the fine surface isn't sampled yet. */
    private static final int BANK_DEFAULT_WALL = 8;
    /**
     * Width (blocks) of the thin containing levee laid on the DOWNHILL side of a river crossing a slope --
     * where the local ground is at or below the water, the bank can't descend below the pool without
     * spilling it, so instead of a wide flat platform that cliffs off (user: "it just looks like it's
     * straight lifting the terrain up") we lay only this narrow lip and hand straight back to the natural
     * terrain. Small = the river hugs the real ground with a minimal bank; larger = a broader levee.
     */
    private static final int BANK_BERM_BLOCKS = 3;
    /** Water surface sits this many blocks below the coarse terrain elevation. Primary anti-flood knob. */
    private static final int WATER_INSET_BLOCKS = 1;
    /**
     * Terrain-following: the water surface is seated this many blocks below the LOCAL FINE terrain
     * (not the coarse map), so the channel sits IN the ground -- contained by a small bank -- rather
     * than perched on or above it. Doubles as the lip-strength knob: raise it to dig rivers deeper
     * into flats (savannas/plains) that otherwise spill the water sideways; lower it for shallower,
     * more flush rivers.
     */
    private static final int RIVER_INCISION_BLOCKS = 2;
    /** Sentinel returned by {@link #sampleFineSurfaceY} when the fine heightmap tile isn't ready yet. */
    private static final int UNKNOWN_SURFACE_Y = Integer.MIN_VALUE;
    /**
     * Half-size (blocks) of the box-average window {@link #sampleFineSurfaceY} applies to the fine
     * heightmap before the water surface is clamped to it. The ML heightmap carries high-frequency
     * elevation noise that is slope-amplified, so it is strongest on steep high-relief terrain
     * (badlands, dunes); clamping the water surface to the raw per-column height stamped that noise
     * straight onto the WATER -- the river's surface mirrored the ground's stair-step pattern, and the
     * column-to-column jumps left air gaps. A window wide enough to span the noise wavelengths (~25
     * blocks across at radius 12 nulls both the ~6- and ~24-block bands) cancels it while still
     * following the broad local grade, so the surface stays smooth AND keeps the 12/n anti-perch clamp.
     * Lower it if a river perches on a genuinely sharp drop; raise it if terrain pattern still bleeds.
     */
    private static final int FINE_SMOOTH_RADIUS = 12;
    /**
     * Tight box-average radius (blocks) used to sample the LOCAL ground for bank shaping. The water datum
     * uses the wide {@link #FINE_SMOOTH_RADIUS} (so the surface stays smooth), but the dry bank must follow
     * the REAL ground -- on a slope the wide average sits well above the true downhill ground, which is what
     * made the bank perch on a platform. A small radius tracks the actual grade so the bank descends to meet
     * lower ground instead of holding flat and cliffing off.
     */
    private static final int LOCAL_SURFACE_RADIUS = 3;
    /**
     * Extra blocks the channel water is seated BELOW the smooth grade, per block of local RELIEF (the
     * standard deviation of the fine surface over the {@link #FINE_SMOOTH_RADIUS} datum window). This makes
     * a river INCISE into sloped/uneven ground (a cut-down channel) instead of perching on top of it -- a
     * perched channel forces the post-gen foundation to build a STONE EMBANKMENT up to the water (user:
     * "it just looks like it's straight lifting the terrain up"), so cutting down at the source removes the
     * embankment. Relief is ~0 on flats (=> drop ~0 => NO over-incision and NO re-run of the round-10
     * stair-step water-noise bug -- the datum stays the smooth box-average), and grows on slopes where the
     * perch was worst. Only ever LOWERS the surface (a min), so the descent to the sea stays downhill.
     */
    private static final double VALLEY_BIAS = 1.5;
    /** Cap on the relief-scaled valley incision, in blocks, so a cliff-edged datum window can't dig a chasm. */
    private static final double VALLEY_MAX_DROP = 10.0;

    // --- River caves (bore through a mountain instead of open-cutting a canyon) ---
    /**
     * Blocks of (smoothed fine) rock that must loom above the river's water surface before the river
     * bores a CAVE through it rather than the carve open-cutting a canyon up to the surface. A large
     * roof means the coarse routing ran the river under a mountain the coarse map didn't resolve;
     * below this, ordinary feathered open banks handle the hill. Raise to tunnel only through the
     * biggest mountains; lower to bore through more modest ridges.
     */
    private static final int TUNNEL_ROOF_THRESHOLD = 24;
    /** Tunnel half-width just inside the entrance, in blocks (the full bore is ~2x this). */
    private static final double TUNNEL_BASE_HALF_WIDTH = 6.0;
    /** Extra tunnel half-width per block of roof above the threshold -- wider deeper into the mountain. */
    private static final double TUNNEL_WIDEN_PER_ROOF = 0.14;
    /** Cap on tunnel half-width (chamber width). */
    private static final double TUNNEL_MAX_HALF_WIDTH = 12.0;
    /**
     * Extra bore half-width right at the cave MOUTH, in blocks, decaying inward over
     * {@link #TUNNEL_ENTRANCE_DECAY} blocks of roof. Without it the bore is narrowest exactly where the
     * wide open cut hands off to it, punching a sudden small hole in the hillside; this opens the mouth
     * so the entrance reads as a real cave opening that narrows inward (user: "cave entrances need work").
     */
    private static final double TUNNEL_ENTRANCE_EXTRA = 4.0;
    /** Roof-height scale (blocks) over which the mouth's entrance flare decays to nothing inside the hill. */
    private static final double TUNNEL_ENTRANCE_DECAY = 12.0;
    /** Air headroom carved above the water surface at the entrance, in blocks. */
    private static final int TUNNEL_BASE_CLEARANCE = 6;
    /** Extra headroom per block of roof above the threshold -- taller cavern deeper in. */
    private static final double TUNNEL_CLEARANCE_PER_ROOF = 0.18;
    /** Cap on tunnel headroom, in blocks. */
    private static final int TUNNEL_MAX_CLEARANCE = 16;
    /** Superseded by the wide-U cave cross-section below; kept as a reference knob (no longer read). */
    private static final double TUNNEL_LEDGE_BLOCKS = 2.0;
    /** Superseded by the wide-U cave cross-section below; kept as a reference knob (no longer read). */
    private static final int TUNNEL_RIM_RISE = 3;
    /**
     * River-cave channel is a single wide-U parabola across the whole bore: deepest at the centreline (a
     * real water channel), rising smoothly to a cupping rim at the bore edge (user: "a wide U shaped
     * terrain holding the water, not flat side walls"). This sets the bowl power: 2 = a parabola; higher
     * = a flatter floor with steeper side walls.
     */
    private static final double CAVE_WALL_EXP = 2.0;
    /**
     * The U rim sits this fraction of the water-to-roof headroom ABOVE the water at the bore edge,
     * leaving open air above it -- a visible cupping trough, not a sealed pipe. The water-surface width
     * follows implicitly (where the parabola crosses the waterline). Raise for taller, more enclosing
     * walls and a narrower water surface; lower for a wider, shallower-cupped channel.
     */
    private static final double CAVE_WALL_HEIGHT_FRAC = 0.55;

    // --- Cave-mouth dome + carved-face erosion (round entrance/exit plugs; rough the cliff faces) ---
    /**
     * The cave-mouth dome (which rounds the rock above an entrance/exit into a feathered arch) fades out
     * as the CENTRELINE roof thickens past the tunnel threshold by this many blocks. This is the
     * LONGITUDINAL localization knob: the dome fires ONLY where the centreline roof is within this many
     * blocks of the threshold -- i.e. only right at a MOUTH, where the roof is thinning toward the
     * opening. Kept SMALL on purpose: a thick-roof ridge crest gets domeFade <= 0 => null => the cave
     * stays buried and INVISIBLE on the map, so the dome can no longer redraw the corridor-long open
     * trench the old wide value (32) carved alongside buried rivers (user: "i dont ever want to see that
     * line"). Raise for a longer, gentler arch (watch for the map line creeping back along LOW ridges,
     * whose crest roof is itself near the threshold); lower to tuck the arch tighter to the opening.
     */
    private static final double DOME_OVER_FADE = 10.0;
    /** The dome surface meets the cave opening this many blocks above the roof (a thin framing lip). */
    private static final int DOME_RIM_LIP = 1;
    /** Horizontal dome reach per block of OPENING depth (effHeight) -- matches the open-cut apron's gentle ratio. */
    private static final double DOME_REACH_PER_HEIGHT = 2.2;
    /**
     * Cap on the dome's lateral reach, in blocks. Matches the open-cut apron cap ({@code BANK_TAPER_MAX_BLOCKS})
     * so a cave-mouth arch feathers down to the ground over the same gentle span as an ordinary feathered bank
     * -- the dome flank is no longer crushed into a side cliff (user: "i dont want those cliff on the side").
     * Raise for an even gentler flank on the tallest mouths (wider open bowl); lower to tuck the opening tighter.
     */
    private static final double DOME_MAX_REACH = 96.0;
    /**
     * Longitudinal mouth fade. The cave-mouth arch opens the cap to the sky, which is only correct AT a
     * REAL mouth -- where the channel actually emerges -- and only for a SHORT stretch back from it. The
     * centreline-roof MAGNITUDE ({@link #DOME_OVER_FADE}) localizes the arch to a thin roof, but its
     * horizontal span is slope-dependent: on a GENTLE exit grade the 10-block roof band stretches the
     * arch ~40 blocks back along the channel, so the cap feathered inward far behind the opening (user:
     * "the taper inwards effect is still prevalent 38-40 blocks back from the exit"). So ALSO bound the
     * arch by a DIRECT longitudinal distance: probe the centreline UP/DOWNSTREAM along the flow tangent
     * for the nearest point whose (smoothed fine) roof drops to <= {@link #TUNNEL_ROOF_THRESHOLD} (the
     * true opening), and fade the dome to nothing by {@link #MOUTH_ARCH_REACH} blocks from it -- a
     * slope-INDEPENDENT tuck that pinches the arch off close to the mouth on any grade. The probe walks
     * {@link #MOUTH_PROBE_COUNT} steps of {@link #MOUTH_PROBE_STEP} blocks each way (reach == arch reach).
     */
    private static final double MOUTH_PROBE_STEP = 4.0;
    private static final int MOUTH_PROBE_COUNT = 6;
    /**
     * Longitudinal reach (blocks) of the cave-mouth arch: the dome fades from full AT the opening to
     * nothing this far UP/DOWNSTREAM along the channel. Set well below the slope-dependent
     * {@link #DOME_OVER_FADE} horizontal span (which overshot to ~40 blocks on gentle exit grades) so the
     * arch tucks tight to the mouth instead of feathering deep back. Raise for a longer, gentler arch;
     * lower to tuck it tighter (watch for the mouth reading as an abrupt punched hole if set too small).
     */
    private static final double MOUTH_ARCH_REACH = 24.0;
    /** Peak +/- erosion displacement of a carved cliff/dome face, in blocks (gouges/ledges, not a smooth slope). */
    private static final double EROSION_DEPTH = 3.0;
    /** Wall height (blocks) at which apron erosion reaches full strength -- short banks stay smooth, tall cliffs erode. */
    private static final double EROSION_FULL_HEIGHT = 18.0;
    /**
     * Peak amplitude (blocks) of the per-column river-cave ceiling bump. The flat carve ceiling is
     * displaced up/down by a small noise field so the cavern roof reads pointy/round/tall instead of a
     * machined plane. Raise for a rougher, more dramatic roof; lower for a calmer one.
     */
    private static final double CEIL_BUMP_BLOCKS = 4.0;
    /**
     * Minimum rock left above the (bumpy) river-cave ceiling, in blocks. The bump shapes the underside
     * but never thins the roof to a hole -- no skylights this round -- so the ceiling is clamped to at
     * least this far below the fine surface.
     */
    private static final int CEIL_MIN_ROOF = 3;
    /** Minimum air headroom kept above the water surface in a river cave, even where the ceiling dips. */
    private static final int CEIL_MIN_HEADROOM = 3;
    /**
     * Mouth drawdown. Near the coast the water surface is capped to at most this many blocks above
     * sea level per block of flow-distance from the sea, so a river ramps down to sea level at its
     * mouth instead of perching above the ocean or striding across a gulf (the coarse map
     * over-predicts height across fine-scale water). Lower = longer, gentler ramp starting further
     * inland (pulls more of a coastal crossing down to the sea); higher = shorter, steeper ramp.
     */
    private static final double OCEAN_RAMP_RISE_PER_BLOCK = 0.02;
    /**
     * A river also STOPS where the smoothed fine ground sits at least this many blocks BELOW sea level
     * -- a real water basin (lake/gulf/ocean inlet) the coarse chord would otherwise stride across to
     * the far side. The margin keeps a flat coast sitting right AT sea level (which reaches the true
     * sea a little further on) from tripping it, so this kills the gulf-skip without re-stranding
     * rivers on coastal flats (the round-8 regression).
     */
    private static final int GULF_STOP_MARGIN = 3;
    /**
     * Flow-distance to the sea (blocks) over which the mouth flares open (widens + shallows) into a
     * broad delta -- the wide ocean opening from the reference (Valley) shots. Larger = the river starts
     * fanning out further inland, so the mouth reads as a real estuary rather than a pipe meeting the sea.
     */
    private static final double MOUTH_FLARE_DIST = 112.0;
    /** Peak extra channel width at the very shore, as a fraction of the normal half-width (3.0 = +300%). */
    private static final double MOUTH_FLARE_WIDEN = 3.0;
    /** Peak fraction of channel depth removed at the very shore (1.0 = bed lifts fully to sea level). */
    private static final double MOUTH_FLARE_SHALLOW = 1.0;

    /** Terrain Diffusion encodes sea level as elevation 0 in coarse metres. */
    private static final double SEA_LEVEL_METERS = 0.0;

    private final long seed;
    private final int scale;
    /** Blocks per coarse cell = 32 * latentCompression * scale. */
    private final int cellSizeBlocks;

    /** regionKey -> routing (built lazily, deduplicated via FutureTask). */
    private final ConcurrentHashMap<Long, FutureTask<RiverRouting>> regions = new ConcurrentHashMap<>();

    /**
     * Per-thread direct-mapped column cache. River geometry at a column is queried many times over
     * during generation: the carve density function hits every Y in the column, and then the fluid
     * picker and the post-gen foundation pass each re-query every column. {@link #computeColumn} is the
     * expensive part -- a Catmull-Rom spline projection against every nearby river edge, plus a
     * box-average of the fine heightmap -- so recomputing it once per pass was the bulk of the "terrain
     * near rivers generates slowly" cost. The OLD cache held a single entry, which only collapsed the
     * per-Y repeats within one column; each later pass then recomputed all 256 columns from scratch.
     * This small direct-mapped table (keyed by the packed (x,z)) holds several chunks' worth of columns,
     * so those later passes hit it instead. {@link RiverColumn} is immutable and {@link #computeColumn}
     * is a pure, deterministic function of (x,z), so a cached value is always valid -- a slot collision
     * just forces a recompute that yields the identical result, never a wrong one.
     */
    private static final class ColumnCache {
        static final int BITS = 14;            // 16384 slots (~0.25 MB/thread) -- many chunks of columns
        static final int SIZE = 1 << BITS;
        final long[] keys = new long[SIZE];
        final boolean[] present = new boolean[SIZE];
        final RiverColumn[] vals = new RiverColumn[SIZE];
    }
    private final ThreadLocal<ColumnCache> columnCache = ThreadLocal.withInitial(ColumnCache::new);

    public CachedCoarseRiverProvider(long seed, int scale) {
        this.seed = seed;
        this.scale = Math.max(1, scale);
        int coarseToNative = 32 * WorldPipelineModelConfig.latentCompression();
        this.cellSizeBlocks = coarseToNative * this.scale;
    }

    @Override
    public RiverColumn sample(int blockX, int blockZ) {
        long key = (((long) blockX) << 32) | (blockZ & 0xffffffffL);
        ColumnCache cc = columnCache.get();
        int slot = (int) ((key * 0x9E3779B97F4A7C15L) >>> (64 - ColumnCache.BITS));
        if (cc.present[slot] && cc.keys[slot] == key) {
            return cc.vals[slot];
        }
        RiverColumn result = computeColumn(blockX, blockZ);
        cc.keys[slot] = key;
        cc.vals[slot] = result;
        cc.present[slot] = true;
        return result;
    }

    private RiverColumn computeColumn(int blockX, int blockZ) {
        int ci = Math.floorDiv(blockZ, cellSizeBlocks);
        int cj = Math.floorDiv(blockX, cellSizeBlocks);
        int regionRow = Math.floorDiv(ci + REGION_CELLS / 2, REGION_CELLS);
        int regionCol = Math.floorDiv(cj + REGION_CELLS / 2, REGION_CELLS);

        RiverRouting routing;
        try {
            routing = regionFor(regionRow, regionCol);
        } catch (Exception e) {
            return null; // already logged; treat as "no river here" so worldgen continues
        }
        if (routing == null) {
            return null;
        }

        RiverRouting.Sample s = routing.sampleColumn(blockX, blockZ);
        double halfWidth = s.halfWidthBlocks;
        if (halfWidth <= 1e-6) {
            return null;
        }
        // Carve the water channel (within the half-width) plus a tapered dry bank just outside it,
        // so the river edge slopes into the terrain instead of being cut as a vertical wall.
        // Generous early-out boundary: include the mouth flare so a widened delta near the coast is
        // never clipped by this cull (it only skips columns far outside any possible channel + bank).
        double bankOuter = halfWidth * (1.0 + MOUTH_FLARE_WIDEN) + BANK_TAPER_MAX_BLOCKS + BANK_EDGE_VARIATION;
        if (s.distanceBlocks > bankOuter) {
            return null;
        }

        double clampedMeters = Math.max(-32768.0, Math.min(32767.0, s.waterSurfaceMeters));
        int waterSurfaceY = HeightConverter.convertToMinecraftHeight((short) Math.round(clampedMeters), scale)
                - WATER_INSET_BLOCKS;
        int seaLevelY = HeightConverter.convertToMinecraftHeight((short) 0, scale);

        // Fetch the fine heightmap tile ONCE for this column and reuse it for the ocean gate and both
        // surface-datum box-averages below -- they all read the same tile, so this saves two redundant
        // tile lookups + window-bounds calcs per river-near column. Columns far from any channel already
        // returned at the bankOuter cull above, so this only runs where a river is actually near.
        FineTile fineTile = fetchFineTile(blockX, blockZ);

        // Stop only at the ACTUAL ocean. A flat coast often drops to sea level a fair way before the
        // real sea begins, so gating on "fine terrain <= sea level" stranded the channel on a dry
        // sand flat short of the water. Instead gate on the ocean BIOME (the same data the fluid
        // picker reads): keep producing river water (floored at sea level, below) right across the
        // coastal flat until we reach a real ocean column, where the vanilla ocean fill takes over.
        // The channel thus runs flush into the sea -- no dry gap, no inland wall, no sub-sea trench.
        if (fineTile != null && isOceanColumn(fineTile, blockX, blockZ)) {
            return null;
        }

        // Mouth drawdown: near the sea, cap the surface to a gentle ramp up from sea level so the
        // river meets the ocean flush instead of perching above it (coarse height over-predicts
        // across fine-scale gulfs/coastlines). Far inland the cap exceeds the terrain and does
        // nothing; oceanDistanceBlocks < 0 means no sea was found downstream in-region -> no cap.
        if (s.oceanDistanceBlocks >= 0.0) {
            int rampCapY = seaLevelY + (int) Math.round(s.oceanDistanceBlocks * OCEAN_RAMP_RISE_PER_BLOCK);
            if (rampCapY < waterSurfaceY) {
                waterSurfaceY = rampCapY;
            }
        }

        // MONOTONE FINE-FLOOR CLAMP (terrain-following). The surface so far comes only from the COARSE map,
        // which over-predicts local height -> the smooth coarse surface sits ABOVE the real fine ground and
        // the river perches. Pull it down onto the fine valley floor. CRITICAL: use the routing's MONOTONE
        // per-node floor sampled at the CENTRELINE (s.fineFloorY) -- one value lerped along the centreline,
        // NOT the per-column fine grade. The old per-column clamp varied across the channel (water TERRACED
        // sideways) and followed the bumpy ground up/down (water climbed back UPHILL out of every hollow =
        // "flowing the wrong direction", user). The monotone centreline floor is flat across the width and
        // never rises downstream. Only ever LOWERS the coarse surface (a min of two monotone-descending
        // values stays monotone). The per-column grade is still computed below -- it feeds roofHeight (the
        // cave decision) and the gulf stop, and is the FALLBACK seat where the routing had no fine data yet.
        FineStats fineStats = (fineTile != null)
                ? sampleFineStats(fineTile, blockX, blockZ, FINE_SMOOTH_RADIUS)
                : null;
        int fineSurfaceY = (fineStats != null) ? fineStats.gradeY : UNKNOWN_SURFACE_Y;
        if (s.fineFloorY != RiverRouting.UNKNOWN_FLOOR_Y) {
            int seatedY = s.fineFloorY - RIVER_INCISION_BLOCKS;
            if (seatedY < waterSurfaceY) {
                waterSurfaceY = seatedY;
            }
        } else if (fineSurfaceY != UNKNOWN_SURFACE_Y) {
            // FALLBACK (routing had no fine tile for this edge yet): the old per-column relief-incised seat.
            int valleyDrop = (int) Math.round(Math.min(VALLEY_MAX_DROP, VALLEY_BIAS * fineStats.relief));
            int seatedY = fineSurfaceY - RIVER_INCISION_BLOCKS - valleyDrop;
            if (seatedY < waterSurfaceY) {
                waterSurfaceY = seatedY;
            }
        }

        // STOP AT FINE-SCALE WATER (kill the gulf-skip). The straight coarse chord can cross a fine bay
        // or lake the coarse map reads as land and keep emitting water to the far side. If the smoothed
        // fine ground is clearly BELOW sea level here, this column is a real water basin -- stop the
        // channel and let the natural lake/ocean water take over rather than striding across it. The
        // GULF_STOP_MARGIN keeps a flat coast right at sea level (which reaches the sea further on, via
        // the ocean-biome gate above) from tripping this, so it doesn't re-strand rivers on the shore.
        if (fineSurfaceY != UNKNOWN_SURFACE_Y && fineSurfaceY <= seaLevelY - GULF_STOP_MARGIN) {
            return null;
        }

        // Never let the river's water surface sit below sea level: floor it at the base level so the
        // mouth meets the ocean flush instead of perching, while the bed clamp below guarantees the
        // channel never incises beneath the sea. The actual hand-off to the ocean happens at the
        // fine-terrain gate above; here we just keep the surface well-behaved as it ramps to the coast.
        if (waterSurfaceY < seaLevelY) {
            waterSurfaceY = seaLevelY;
        }

        // RIVER CAVE (bore through a mountain). When the smoothed fine terrain looms far above the
        // coarse-driven water surface, the coarse routing ran the river under a mountain the coarse map
        // didn't resolve. Open-cutting it makes the giant canyon/cliffs the user dislikes; instead carve
        // a wide-U TUBE around the water and leave the rock above as a roof (ceilY), so the river runs
        // THROUGH the mountain. The bore opens at the mouth (entrance flare), then widens/heightens
        // deeper in (higher roof) into a chamber. The channel CROSS-SECTION is a broad U: a central
        // water core, then a solid floor that climbs a parabola up toward the roof on each side, cupping
        // the water (user: "a wide U shaped terrain holding the water, not flat side walls"). Where a
        // pre-existing cavern carved that rock away, the post-gen foundation pass rebuilds the U wall
        // solid. Columns outside the bore return null -> solid mountain rock.
        int roofHeight = (fineSurfaceY != UNKNOWN_SURFACE_Y) ? (fineSurfaceY - waterSurfaceY) : 0;
        if (roofHeight > TUNNEL_ROOF_THRESHOLD) {
            // Decide tunnel-vs-open by the roof over the river's CENTRELINE, not this column. A tall bank
            // BESIDE an open river has a high per-column roof but a low centreline roof; keying off the
            // column misread such banks as "mountain" and left them as vertical plugs / steep dome walls
            // (user: "the flat raised walls on the side"). Keying off the centreline lets an open river
            // feather ALL its banks (the open-cut apron below) and reserves the bore/dome for where the
            // CHANNEL itself runs under high terrain. Sample the centreline point's OWN tile (cheap,
            // tile-cached) so a far centreline isn't mis-read by clamping to this column's tile.
            int centreRoof = roofHeight;
            FineTile centreTile = fetchFineTile((int) Math.round(s.nearestX), (int) Math.round(s.nearestZ));
            if (centreTile != null) {
                int centreSurfaceY = sampleFineSurfaceY(centreTile,
                        (int) Math.round(s.nearestX), (int) Math.round(s.nearestZ), LOCAL_SURFACE_RADIUS);
                if (centreSurfaceY != UNKNOWN_SURFACE_Y) {
                    centreRoof = centreSurfaceY - waterSurfaceY;
                }
            }
            if (centreRoof > TUNNEL_ROOF_THRESHOLD) {
            double over = centreRoof - TUNNEL_ROOF_THRESHOLD;
            double entranceFlare = TUNNEL_ENTRANCE_EXTRA * Math.exp(-over / TUNNEL_ENTRANCE_DECAY);
            double tunnelHalf = Math.min(TUNNEL_MAX_HALF_WIDTH,
                    TUNNEL_BASE_HALF_WIDTH + TUNNEL_WIDEN_PER_ROOF * over + entranceFlare);
            // Roof Y (shared by the bore and the mouth dome): displace the otherwise-flat ceiling per
            // column (pointy/round/tall), keep >= CEIL_MIN_ROOF rock above it (no skylights) and
            // CEIL_MIN_HEADROOM air above the water. fineSurfaceY is known here (roofHeight > threshold).
            int clearance = (int) Math.round(Math.min((double) TUNNEL_MAX_CLEARANCE,
                    TUNNEL_BASE_CLEARANCE + TUNNEL_CLEARANCE_PER_ROOF * over));
            int ceilY = waterSurfaceY + clearance + ceilingBump(blockX, blockZ);
            int maxCeilY = fineSurfaceY - CEIL_MIN_ROOF;
            if (ceilY > maxCeilY) ceilY = maxCeilY;
            if (ceilY < waterSurfaceY + CEIL_MIN_HEADROOM) ceilY = waterSurfaceY + CEIL_MIN_HEADROOM;

            if (s.distanceBlocks > tunnelHalf) {
                // MOUTH-LOCALIZED CAVE-MOUTH ARCH. Outside the bore the mountain is solid rock so the cave
                // stays ROOFED and INVISIBLE on the map (30/n) -- EXCEPT right at a mouth, where the rock
                // above the opening is rounded down into a feathered arch that blends the cave entrance into
                // the hillside (user: "if it was feathered out it would make for a nice arch... fix the
                // blending a bit more"). The arch is an OPEN-SKY convex flank carved from the cave opening up
                // to the natural surface, with erosion noise so it reads as eroded rock, not a machined
                // slope; the foundation pass biome-skins it into a grassy/snowy rounded hill over the cave.
                //
                // The fade is keyed to the CENTRELINE roof (`over`) and is deliberately TIGHT
                // (DOME_OVER_FADE=10): domeFade > 0 only where the centreline roof is within ~10 blocks of
                // the threshold -- i.e. only at the longitudinal MOUTH, where the roof is thinning toward the
                // opening. A thick-roof ridge crest gets domeFade <= 0 => null => the cave stays buried, so
                // this does NOT reintroduce the corridor-long open trench the old wide fade (32) drew on the
                // map. (This is the localized re-add promised when 30/n removed the wide dome.)
                double domeFade = 1.0 - over / DOME_OVER_FADE;     // 1 at a thin-roof mouth, 0 a bit deeper in
                if (domeFade <= 0.0) {
                    return null; // not at a mouth: solid rock, keep the cave roofed + invisible on the map
                }
                // LONGITUDINAL MOUTH FADE. domeFade (centreline-roof magnitude) localizes the arch to a
                // THIN roof, but its horizontal span is slope-dependent -- on a gentle EXIT grade the
                // 10-block roof band stretched the arch ~40 blocks back, feathering the cap inward far
                // behind the opening (user: "taper inwards ... 38-40 blocks back from the exit"). So ALSO
                // bound it by a direct longitudinal distance: find the nearest true opening (roof drops to
                // the threshold) up/downstream along the flow, and fade the dome to nothing by
                // MOUTH_ARCH_REACH blocks from it. mouthDist == MAX_VALUE (no opening within reach) => fade
                // 0 => null: cap stays solid + cave buried (this also subsumes the old mid-corridor gate).
                // lonFade only ever SHRINKS the arch vs domeFade alone, so it cannot add carving.
                double mouthDist = mouthDistanceBlocks(s.nearestX, s.nearestZ, s.tangentX, s.tangentZ, waterSurfaceY);
                double lonFade = smoothstep01(1.0 - mouthDist / MOUTH_ARCH_REACH); // 1 AT the opening -> 0 by the reach
                if (lonFade <= 0.0) {
                    return null; // no opening within the arch's longitudinal reach: cap stays solid + buried
                }
                int mouthY = ceilY + DOME_RIM_LIP;                 // arch meets the cave opening at the roof line
                int domeHeight = fineSurfaceY - mouthY;            // FULL plug height standing above the opening
                if (domeHeight <= 0) {
                    return null; // nothing protruding to round
                }
                // DECOUPLE the longitudinal localization from the LATERAL flank slope. The old reach was
                // min(reach, k*domeHeight) * domeFade * lonFade -- away from the true opening the SAME tall plug
                // (domeHeight) was rounded over a fade-CRUSHED reach, so the arch's sides reared up as a near-
                // vertical CLIFF (user: "i dont want those cliff on the side anymore ... taper ... till it
                // reaches the ground"). Instead let the fades set how DEEP the arch opens here (effHeight) and
                // scale the lateral reach to THAT depth at the open-cut apron's gentle ratio (DOME_REACH_PER_HEIGHT,
                // cap DOME_MAX_REACH, NO fade multiplier). The flank then keeps a ~constant gentle grade wherever
                // it fires -- always rounding all the way down to the ground -- while the opening still pinches
                // shut longitudinally (effHeight -> 0 back from the mouth) so the cap stays solid and the cave is
                // not redrawn corridor-long on the map (the 36/n longitudinal tuck is preserved verbatim above).
                double openFrac = domeFade * lonFade;              // 0..1 longitudinal localization of the opening
                int effHeight = (int) Math.round(openFrac * domeHeight); // how DEEP the arch actually opens here
                if (effHeight <= 0) {
                    return null; // pinched shut at this point along the flow: solid cap, cave stays buried
                }
                int effFloorY = fineSurfaceY - effHeight;          // arch floor: == mouthY at a full opening, never below the cave roof
                double domeReach = Math.min(DOME_MAX_REACH, DOME_REACH_PER_HEIGHT * effHeight)
                        + BANK_EDGE_VARIATION * bankEdgeNoise(blockX, blockZ); // undulate the edge like the apron (no flat wall line)
                double d = s.distanceBlocks - tunnelHalf;
                if (d > domeReach) {
                    return null; // beyond the feathered arch flank: undisturbed natural terrain
                }
                double t = domeReach > 1e-6 ? d / domeReach : 1.0; // 0 at the bore rim, 1 at the flank's ground edge
                double domeProfile = 1.0 - (1.0 - t) * (1.0 - t);  // convex: an arch face at the rim, easing FLAT into the ground
                double erodeAmp = EROSION_DEPTH * Math.min(1.0, effHeight / EROSION_FULL_HEIGHT);
                int domeSurfaceY = effFloorY + (int) Math.round(domeProfile * effHeight
                        + erodeAmp * erosionNoise(blockX, blockZ) * t); // erosion grows outward -> stepped/terraced face, clean rim
                return new RiverColumn(waterSurfaceY, domeSurfaceY); // OPEN-SKY dry rounded arch/hill
            }

            // Wide-U cross-section: ONE parabola for the solid floor across the whole bore -- deepest at
            // the centreline (a real water channel), rising smoothly to a cupping rim at the bore edge.
            // The water fills the bottom of the U implicitly (wherever the floor sits below the surface),
            // so the channel is held by a broad bowl rather than boxed by vertical walls. (The foundation
            // pass rebuilds this floor solid where a pre-existing cavern carved it away.)
            int headroom = ceilY - waterSurfaceY;
            int wallRise = Math.max(2, (int) Math.round(headroom * CAVE_WALL_HEIGHT_FRAC)); // rim height above water
            double frac = tunnelHalf > 1e-6 ? s.distanceBlocks / tunnelHalf : 1.0;          // 0 centre, 1 bore edge
            double bowl = -MAX_CHANNEL_DEPTH_BLOCKS
                    + Math.pow(frac, CAVE_WALL_EXP) * (MAX_CHANNEL_DEPTH_BLOCKS + wallRise);
            int caveBedY = waterSurfaceY + (int) Math.round(bowl);
            return new RiverColumn(waterSurfaceY, caveBedY, ceilY);
            }
            // Open river with a tall bank beside it (centre roof <= threshold): fall through to the open-cut
            // apron below, so the bank feathers into a slope instead of being left as a vertical wall.
        }

        // MOUTH FLARE: approaching the sea, widen the channel and pull the bed UP toward sea level, so
        // the river opens into a shallow, broad delta instead of butting a deep narrow trench against the
        // seafloor (the abrupt "wall" mouth the user keeps flagging). flare ramps 0 (inland) -> 1 (at the
        // shore) over MOUTH_FLARE_DIST of flow-distance to the sea; oceanDistance < 0 (no sea found
        // downstream in-region) leaves flare 0, so only real coastal mouths open up.
        double flare = 0.0;
        if (s.oceanDistanceBlocks >= 0.0 && s.oceanDistanceBlocks < MOUTH_FLARE_DIST) {
            double f = 1.0 - s.oceanDistanceBlocks / MOUTH_FLARE_DIST; // 0 inland -> 1 at the shore
            flare = f * f * (3.0 - 2.0 * f); // smoothstep: gentle inland, opening fast near the shore (trumpet)
        }
        double effHalfWidth = halfWidth * (1.0 + MOUTH_FLARE_WIDEN * flare);
        int effDepth = (int) Math.round(MAX_CHANNEL_DEPTH_BLOCKS * (1.0 - MOUTH_FLARE_SHALLOW * flare));
        if (effDepth < 0) {
            effDepth = 0;
        }

        int bedY;
        if (s.distanceBlocks <= effHalfWidth) {
            // Underwater channel: parabolic cross-section, deepest at the centreline (frac 0), rising to
            // the water surface at the bank edge (frac 1). Near the mouth effDepth shrinks toward 0 so
            // the bed lifts to sea level and blends into the seafloor instead of leaving a wall.
            double frac = effHalfWidth > 1e-6 ? s.distanceBlocks / effHalfWidth : 1.0;
            int depthBlocks = (int) Math.round(effDepth * (1.0 - frac * frac));
            bedY = waterSurfaceY - Math.max(0, depthBlocks);
        } else {
            // NATURAL BANK THAT FOLLOWS THE LOCAL GROUND (asymmetric: wide gentle cut uphill, thin levee
            // downhill). The old apron always rose from the waterline to a fixed wall height, so where a
            // river crossed a slope its DOWNHILL side held a flat platform out to the apron edge and then
            // dropped off a hidden stone cliff -- the "river riding a raised stripe / jagged cliff" the user
            // dislikes ("it just looks like it's straight lifting the terrain up"). Decide per column from
            // the LOCAL (tightly-sampled) surface, which follows the real ground rather than the
            // wide-smoothed water datum:
            //   * UPHILL (local ground ABOVE the water): feather the cut DOWN over a wide smoothstep apron
            //     so the bank is a gentle rounded slope, never a wall; reach scales with height so tall
            //     cuts feather widest, and erosion roughens tall faces (user: "some erosion to the cliff").
            //   * DOWNHILL/FLUSH (local ground AT or BELOW the water): the bank can't descend below the pool
            //     without spilling it, so lay only a thin containing levee at the waterline and hand straight
            //     back to the natural terrain -- the river sits IN the land with a small bank instead of on a
            //     built-up platform.
            // (Walls taller than TUNNEL_ROOF_THRESHOLD never reach here -- those bore a cave instead.)
            int localSurfaceY = (fineTile != null)
                    ? sampleFineSurfaceY(fineTile, blockX, blockZ, LOCAL_SURFACE_RADIUS)
                    : UNKNOWN_SURFACE_Y;
            int targetTopY = (localSurfaceY != UNKNOWN_SURFACE_Y)
                    ? localSurfaceY : waterSurfaceY + BANK_DEFAULT_WALL;
            double over = s.distanceBlocks - effHalfWidth;
            if (targetTopY > waterSurfaceY) {
                // Uphill cut: gentle wide rounded slope from the waterline lip up to the real ground.
                int wallHeight = targetTopY - waterSurfaceY;
                double bankReach = Math.min(BANK_TAPER_MAX_BLOCKS,
                        BANK_TAPER_BLOCKS + FEATHER_PER_WALL_BLOCK * wallHeight)
                        + BANK_EDGE_VARIATION * bankEdgeNoise(blockX, blockZ);
                if (over > bankReach) {
                    return null; // past the feathered apron: undisturbed natural terrain
                }
                double u = bankReach > 1e-6 ? over / bankReach : 1.0;   // 0 at the waterline, 1 at the apron top
                double erodeAmp = EROSION_DEPTH * Math.min(1.0, wallHeight / EROSION_FULL_HEIGHT);
                int rise = (int) Math.round(smoothstep01(u) * wallHeight
                        + erodeAmp * erosionNoise(blockX, blockZ) * u); // eased ramp meets the ground flush, rougher higher up
                bedY = waterSurfaceY + Math.max(RIVER_INCISION_BLOCKS, rise); // low containing lip at the edge
            } else {
                // Downhill / flush: thin levee only, then natural ground takes over (no raised platform).
                if (over > BANK_BERM_BLOCKS) {
                    return null; // beyond the levee: undisturbed natural downhill terrain
                }
                bedY = waterSurfaceY + RIVER_INCISION_BLOCKS; // thin lip holding the pool at the channel edge
            }
        }
        // The water SURFACE is floored at sea level (above), but the BED is deliberately NOT clamped
        // there: the channel is allowed to sit a few blocks below the waterline so the river has real
        // depth (3-6 blocks), even at the mouth where the surface is pinned to sea level. The bed can
        // therefore reach waterSurfaceY - MAX_CHANNEL_DEPTH_BLOCKS (never deeper than ~6 below sea).
        // This does NOT trench the sea: the ocean-biome gate above stops emission at the real ocean,
        // so open water is never carved ("no Moses").

        return new RiverColumn(waterSurfaceY, bedY);
    }

    /**
     * The fine heightmap tile covering a column, plus its block-space origin -- fetched once per column
     * (see {@link #fetchFineTile}) and shared by the ocean gate and the surface-datum box-averages, so a
     * river-near column probes the tile cache once instead of three times.
     */
    private static final class FineTile {
        final LocalTerrainProvider.HeightmapData data;
        final int blockStartX;
        final int blockStartZ;
        FineTile(LocalTerrainProvider.HeightmapData data, int blockStartX, int blockStartZ) {
            this.data = data;
            this.blockStartX = blockStartX;
            this.blockStartZ = blockStartZ;
        }
    }

    /**
     * Fetch the tile-cached fine heightmap covering {@code (blockX, blockZ)} (the SAME tile the fluid
     * picker uses), or {@code null} if it isn't ready yet. One fetch per river-near column; the result
     * feeds {@link #isOceanColumn} and both {@link #sampleFineSurfaceY} radii below.
     */
    private FineTile fetchFineTile(int blockX, int blockZ) {
        try {
            int tileSize = TerrainDiffusionConfig.tileSize();
            int tileShift = Integer.numberOfTrailingZeros(tileSize);
            int blockStartX = (blockX >> tileShift) << tileShift;
            int blockStartZ = (blockZ >> tileShift) << tileShift;
            int blockEndX = blockStartX + tileSize;
            int blockEndZ = blockStartZ + tileSize;
            LocalTerrainProvider.HeightmapData data = LocalTerrainProvider.getInstance()
                    .fetchHeightmap(blockStartZ, blockStartX, blockEndZ, blockEndX);
            if (data == null) {
                return null;
            }
            return new FineTile(data, blockStartX, blockStartZ);
        } catch (Exception e) {
            return null; // never block worldgen on a probe failure
        }
    }

    /**
     * {@link RiverRouting.FineFloorSampler}: smoothed fine ground block Y at a world position (the same
     * box-averaged datum the water clamp/bank shaping use), or {@link RiverRouting#UNKNOWN_FLOOR_Y} if the
     * tile/probe isn't available -- so the routing keeps the coarse profile rather than baking a wrong one.
     * Injected per region in {@link #buildRegion}; the routing calls it once per river node and caches the
     * result, so this forces at most a bounded number of fine tiles ahead along a river corridor.
     */
    private int sampleFloorYAtWorld(double worldX, double worldZ) {
        int bx = (int) Math.round(worldX);
        int bz = (int) Math.round(worldZ);
        FineTile tile = fetchFineTile(bx, bz);
        if (tile == null) {
            return RiverRouting.UNKNOWN_FLOOR_Y;
        }
        int sy = sampleFineSurfaceY(tile, bx, bz, FINE_SMOOTH_RADIUS);
        return (sy == UNKNOWN_SURFACE_Y) ? RiverRouting.UNKNOWN_FLOOR_Y : sy;
    }

    /**
     * Whether a column is real ocean (sea), read from the SAME biome data the fluid picker uses, off the
     * already-fetched {@link FineTile}. The river stops emitting here so it hands off to the vanilla ocean
     * fill exactly at the sea instead of drying up on the coastal flat short of the water. Returns
     * {@code false} on any missing data, so the river keeps flowing rather than blocking on the probe.
     */
    private boolean isOceanColumn(FineTile tile, int blockX, int blockZ) {
        try {
            LocalTerrainProvider.HeightmapData data = tile.data;
            if (data.biomeIds == null) {
                return false;
            }
            int lx = Math.max(0, Math.min(data.width - 1, blockX - tile.blockStartX));
            int lz = Math.max(0, Math.min(data.height - 1, blockZ - tile.blockStartZ));
            return isOceanBiome(data.biomeIds[lz][lx]);
        } catch (Exception e) {
            return false; // never block worldgen on a probe failure
        }
    }

    /**
     * The FINE ML terrain surface Y at a column, BOX-AVERAGED over a {@link #FINE_SMOOTH_RADIUS} window
     * -- a low-pass of the bare-ground heightmap the chunks are built from (BEFORE any trees/features
     * are placed; canopy is NOT in this height) -- or {@link #UNKNOWN_SURFACE_Y} if the tile isn't ready.
     * Reads the SAME tile-cached {@link LocalTerrainProvider#fetchHeightmap}+{@link HeightConverter} the
     * fluid picker uses (1-arg overload, current scale), shared with {@link #isOceanColumn}.
     *
     * <p>It is deliberately SMOOTHED, not the raw per-column height: the ML heightmap carries
     * high-frequency, slope-amplified elevation noise (strongest on steep high-relief terrain --
     * badlands, dunes), and clamping the water surface to the raw height stamped that noise straight
     * onto the water, so the river's surface mirrored the ground's stair-step pattern (and the
     * column-to-column jumps left air gaps). Averaging over the window cancels the noise while still
     * tracking the broad local grade, so the surface stays smooth AND still stops perching above the
     * real ground. The whole window comes from the one already-fetched tile (it only clamps at the
     * tile edge), so there is no extra fetch -- just cheap arithmetic over a strip the river is near.</p>
     */
    private int sampleFineSurfaceY(FineTile tile, int blockX, int blockZ, int radius) {
        try {
            LocalTerrainProvider.HeightmapData data = tile.data;
            if (data.heightmap == null) {
                return UNKNOWN_SURFACE_Y;
            }
            int cx = blockX - tile.blockStartX;
            int cz = blockZ - tile.blockStartZ;
            int lx0 = Math.max(0, cx - radius);
            int lx1 = Math.min(data.width - 1, cx + radius);
            int lz0 = Math.max(0, cz - radius);
            int lz1 = Math.min(data.height - 1, cz + radius);
            long sum = 0L;
            int count = 0;
            for (int lz = lz0; lz <= lz1; lz++) {
                for (int lx = lx0; lx <= lx1; lx++) {
                    sum += HeightConverter.convertToMinecraftHeight(data.heightmap[lz][lx]);
                    count++;
                }
            }
            if (count == 0) {
                return UNKNOWN_SURFACE_Y;
            }
            return (int) Math.round((double) sum / (double) count);
        } catch (Exception e) {
            return UNKNOWN_SURFACE_Y; // never block worldgen on a probe failure
        }
    }

    /**
     * Longitudinal distance (blocks) from the river's nearest centreline point to the nearest true cave
     * MOUTH -- the closest point UP or DOWNSTREAM along the flow tangent whose (smoothed fine) roof over
     * the centreline drops to at most {@link #TUNNEL_ROOF_THRESHOLD}, i.e. where the channel opens to the
     * sky. Returns {@link Double#MAX_VALUE} if the roof stays thick both ways within
     * {@code MOUTH_PROBE_STEP*MOUTH_PROBE_COUNT} blocks (a buried stretch, not a mouth). Used to fade the
     * cave-mouth arch out with distance from the opening so it tucks tight to the mouth instead of
     * feathering deep back along the buried channel. The water-surface datum is the query column's (it
     * changes only slightly over the short probe), so this is a cheap roof estimate, not an exact
     * re-route; probes reuse the tile-cached fine heightmap. Returns {@code 0.0} (treat as AT a mouth)
     * when the tangent is unavailable, so a legit mouth is never suppressed by a missing flow direction.
     */
    private double mouthDistanceBlocks(double nearestX, double nearestZ, double tangentX, double tangentZ,
                                       int waterSurfaceY) {
        double tl = Math.sqrt(tangentX * tangentX + tangentZ * tangentZ);
        if (tl < 1e-6) {
            return 0.0; // no flow direction to probe -> treat as AT a mouth (fire), never suppress one
        }
        double ux = tangentX / tl, uz = tangentZ / tl;
        double best = Double.MAX_VALUE;
        for (int sgn = -1; sgn <= 1; sgn += 2) {       // -1 = upstream, +1 = downstream
            for (int k = 1; k <= MOUTH_PROBE_COUNT; k++) {
                double dist = k * MOUTH_PROBE_STEP;
                int px = (int) Math.round(nearestX + ux * sgn * dist);
                int pz = (int) Math.round(nearestZ + uz * sgn * dist);
                FineTile t = fetchFineTile(px, pz);
                if (t == null) {
                    continue; // tile not ready -> can't judge this probe, try the others
                }
                int sy = sampleFineSurfaceY(t, px, pz, LOCAL_SURFACE_RADIUS);
                if (sy == UNKNOWN_SURFACE_Y) {
                    continue;
                }
                if (sy - waterSurfaceY <= TUNNEL_ROOF_THRESHOLD) {
                    if (dist < best) {
                        best = dist; // nearest opening in this direction (k ascends -> first hit is nearest)
                    }
                    break; // farther probes this way are only farther from the opening
                }
            }
        }
        return best; // MAX_VALUE if the roof stays thick both ways within reach -> a buried stretch
    }

    /** The smooth grade (box-average surface Y) plus the local relief (stdev of surface Y) over a window. */
    private static final class FineStats {
        final int gradeY;
        final double relief;
        FineStats(int gradeY, double relief) {
            this.gradeY = gradeY;
            this.relief = relief;
        }
    }

    /**
     * Box-average surface Y AND its relief (standard deviation) over a {@code radius}-block window of the
     * already-fetched {@link FineTile}, in ONE pass. The average is the smooth water datum (as
     * {@link #sampleFineSurfaceY}); the stdev is a cheap, smooth local-relief proxy (~0 on flats, larger on
     * slopes) that drives the {@link #VALLEY_BIAS} valley incision. Returns {@code null} if the tile isn't
     * ready. Same window the datum already used, so this costs no extra fetch -- just a sumSq accumulation.
     */
    private FineStats sampleFineStats(FineTile tile, int blockX, int blockZ, int radius) {
        try {
            LocalTerrainProvider.HeightmapData data = tile.data;
            if (data.heightmap == null) {
                return null;
            }
            int cx = blockX - tile.blockStartX;
            int cz = blockZ - tile.blockStartZ;
            int lx0 = Math.max(0, cx - radius);
            int lx1 = Math.min(data.width - 1, cx + radius);
            int lz0 = Math.max(0, cz - radius);
            int lz1 = Math.min(data.height - 1, cz + radius);
            long sum = 0L;
            double sumSq = 0.0;
            int count = 0;
            for (int lz = lz0; lz <= lz1; lz++) {
                for (int lx = lx0; lx <= lx1; lx++) {
                    int y = HeightConverter.convertToMinecraftHeight(data.heightmap[lz][lx]);
                    sum += y;
                    sumSq += (double) y * (double) y;
                    count++;
                }
            }
            if (count == 0) {
                return null;
            }
            double mean = (double) sum / (double) count;
            double var = sumSq / (double) count - mean * mean;
            if (var < 0.0) {
                var = 0.0; // guard tiny negative from float round-off
            }
            return new FineStats((int) Math.round(mean), Math.sqrt(var));
        } catch (Exception e) {
            return null; // never block worldgen on a probe failure
        }
    }

    /**
     * Smooth deterministic value in [-1, 1] that makes the bank/cliff face undulate in and out along the
     * river. Long wavelengths (~110-185 blocks) so the wall advances and recedes in broad, smooth sweeps
     * (user: "let the wall regress backwards or forwards, not flat... a bit more smoothing") rather than
     * the short jagged wobble it had before.
     */
    private static double bankEdgeNoise(int x, int z) {
        double m = 0.6 * Math.sin(x * 0.034 + z * 0.027)
                 + 0.4 * Math.sin(x * 0.058 - z * 0.041);
        if (m < -1.0) m = -1.0;
        if (m > 1.0) m = 1.0;
        return m;
    }

    /** Smoothstep on [0,1] (ease-in-ease-out): hits 0 and 1 with zero slope, so the apron leaves a flat
     *  lip at the waterline and rounds over flat into the hilltop instead of cliffing at either end. */
    private static double smoothstep01(double u) {
        if (u <= 0.0) return 0.0;
        if (u >= 1.0) return 1.0;
        return u * u * (3.0 - 2.0 * u);
    }

    /** Mixed-wavelength deterministic erosion field in ~[-1, 1] -- block-scale gouges/ledges so a carved
     *  cliff or dome face reads as eroded rock, not a smooth machined slope. */
    private static double erosionNoise(int x, int z) {
        double n = 0.5 * Math.sin(x * 0.21 + z * 0.13)
                 + 0.3 * Math.sin(x * 0.43 - z * 0.29)
                 + 0.2 * Math.sin(x * 0.81 + z * 0.61);
        if (n < -1.0) n = -1.0;
        if (n > 1.0) n = 1.0;
        return n;
    }

    /**
     * Per-column river-cave ceiling displacement, in blocks. A small mixed-wavelength noise field,
     * biased slightly upward so the roof is mostly domed pockets with the occasional downward point --
     * shaping the otherwise-flat carve ceiling pointy/round/tall. The caller clamps the result so the
     * roof never thins to a hole.
     */
    private static int ceilingBump(int x, int z) {
        double n = 0.6 * Math.sin(x * 0.50 + z * 0.37)
                 + 0.4 * Math.sin(x * 0.23 - z * 0.61); // ~[-1, 1], short mixed wavelengths
        return (int) Math.round(n * CEIL_BUMP_BLOCKS + 1.5);
    }

    /** The ocean (sea) biomes. Rivers/coasts are deliberately excluded so the channel runs to the real sea. */
    private static boolean isOceanBiome(short biomeId) {
        return switch (biomeId) {
            case BiomePalette.WARM_OCEAN,
                 BiomePalette.LUKEWARM_OCEAN,
                 BiomePalette.DEEP_LUKEWARM_OCEAN,
                 BiomePalette.OCEAN,
                 BiomePalette.DEEP_OCEAN,
                 BiomePalette.COLD_OCEAN,
                 BiomePalette.DEEP_COLD_OCEAN,
                 BiomePalette.FROZEN_OCEAN,
                 BiomePalette.DEEP_FROZEN_OCEAN -> true;
            default -> false;
        };
    }

    /**
     * Per-cell river flow-accumulation grid for a coarse window — backs the explorer's river overlay.
     *
     * <p><b>Faithful preview:</b> this reuses the very same cached per-region {@link RiverRouting}s
     * the carving density function queries, so what the overlay draws is exactly what the world will
     * carve (region seams and all). Each entry is the cell's drainage accumulation when it is a river
     * node, or {@code 0} when it is not. Indexing matches the explorer's {@code coarse.png}: row-major,
     * {@code H = ci1-ci0} rows (Z) by {@code W = cj1-cj0} cols (X), with coarse cell
     * {@code (ci0+r, cj0+c)} at {@code flow[r*W + c]}.</p>
     *
     * <p>Safe to call off the chunk-gen path (e.g. the explorer HTTP thread): region builds route
     * through the same {@link #regionFor} dedup + inference-thread fetch as {@link #sample}.</p>
     */
    public float[] riverFlowGrid(int ci0, int ci1, int cj0, int cj1) {
        int H = Math.max(0, ci1 - ci0);
        int W = Math.max(0, cj1 - cj0);
        float[] flow = new float[H * W];
        java.util.HashSet<Long> failedRegions = new java.util.HashSet<>();
        for (int r = 0; r < H; r++) {
            int ci = ci0 + r;
            int regionRow = Math.floorDiv(ci + REGION_CELLS / 2, REGION_CELLS);
            int fr0 = regionFetchOrigin(regionRow);
            for (int c = 0; c < W; c++) {
                int cj = cj0 + c;
                int regionCol = Math.floorDiv(cj + REGION_CELLS / 2, REGION_CELLS);
                long rkey = (((long) regionRow) << 32) | (regionCol & 0xffffffffL);
                if (failedRegions.contains(rkey)) {
                    continue;
                }
                RiverRouting routing;
                try {
                    routing = regionFor(regionRow, regionCol);
                } catch (Exception e) {
                    failedRegions.add(rkey); // already logged in regionFor; don't re-attempt this call
                    continue;
                }
                if (routing == null) {
                    continue;
                }
                int fc0 = regionFetchOrigin(regionCol);
                int lr = ci - fr0;
                int lc = cj - fc0;
                if (lr >= 0 && lr < routing.rows() && lc >= 0 && lc < routing.cols() && routing.riverAt(lr, lc)) {
                    flow[r * W + c] = routing.accumAt(lr, lc);
                }
            }
        }
        return flow;
    }

    private RiverRouting regionFor(int regionRow, int regionCol) throws Exception {
        long key = (((long) regionRow) << 32) | (regionCol & 0xffffffffL);
        FutureTask<RiverRouting> task = regions.get(key);
        if (task == null) {
            FutureTask<RiverRouting> created = new FutureTask<>(() -> buildRegion(regionRow, regionCol));
            FutureTask<RiverRouting> existing = regions.putIfAbsent(key, created);
            if (existing == null) {
                task = created;
                task.run(); // builds on this thread; getPipelineCoarse hops to the inference thread internally
            } else {
                task = existing;
            }
        }
        try {
            return task.get();
        } catch (Exception e) {
            regions.remove(key); // let a later column retry rather than caching the failure forever
            LOG.warn("Rivers: failed to build routing region ({}, {}); no rivers there", regionRow, regionCol, e);
            throw e;
        }
    }

    /**
     * Coarse-cell index of a region's fetched-grid origin (its {@code [0,*]}/{@code [*,0]} corner):
     * the inner region's low edge minus the halo. Shared by {@link #buildRegion} (to fetch the grid)
     * and {@link #riverFlowGrid} (to map a global coarse cell back into that grid's local routing
     * coordinates) so the two can never disagree about where a region's cells live.
     */
    private static int regionFetchOrigin(int regionIndex) {
        return regionIndex * REGION_CELLS - REGION_CELLS / 2 - HALO_CELLS;
    }

    private RiverRouting buildRegion(int regionRow, int regionCol) throws Exception {
        // Fetch range = inner region padded by the halo (coarse-cell indices; row = ci = Z, col = cj = X).
        int fr0 = regionFetchOrigin(regionRow);
        int fc0 = regionFetchOrigin(regionCol);
        int fr1 = fr0 + REGION_CELLS + 2 * HALO_CELLS;
        int fc1 = fc0 + REGION_CELLS + 2 * HALO_CELLS;

        int rows = fr1 - fr0;
        int cols = fc1 - fc0;

        FloatTensor slice = LocalTerrainProvider.getPipelineCoarse(fr0, fc0, fr1, fc1); // shape [7, rows, cols]
        int hw = rows * cols;
        float[] elevation = new float[hw];
        for (int px = 0; px < hw; px++) {
            float w = slice.data[6 * hw + px];                 // channel 6 = blend weight
            float raw = (w > 1e-8f) ? slice.data[px] / w : 0f; // channel 0 = elevation, un-normalized
            elevation[px] = (float) (Math.signum(raw) * raw * raw); // undo signed-sqrt -> metres
        }

        int originX = fc0 * cellSizeBlocks; // world block X of node [*, 0]
        int originZ = fr0 * cellSizeBlocks; // world block Z of node [0, *]

        RiverRouting routing = new RiverRouting(
                elevation, rows, cols, cellSizeBlocks, originX, originZ,
                SEA_LEVEL_METERS, seed,
                RIVER_THRESHOLD, BASE_HALF_WIDTH, WIDTH_PER_SQRT_FLOW,
                0.0,  // channelDepth: handled in block space here, not in routing metres
                0.0); // waterBelowTerrain: water inset applied in block space (WATER_INSET_BLOCKS)
        // Seat the water surface on the real fine valley floor via a MONOTONE per-node profile (probed
        // lazily at river nodes, cached). Keeps RiverRouting MC-free; see sampleFloorYAtWorld.
        routing.setFineFloorSampler(this::sampleFloorYAtWorld);
        return routing;
    }
}
