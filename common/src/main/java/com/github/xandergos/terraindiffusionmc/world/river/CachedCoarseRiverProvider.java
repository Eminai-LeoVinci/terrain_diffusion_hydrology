package com.github.xandergos.terraindiffusionmc.world.river;

import com.github.xandergos.terraindiffusionmc.biome.BiomePalette;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.infinitetensor.FloatTensor;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.WorldPipelineModelConfig;
import com.github.xandergos.terraindiffusionmc.world.HeightConverter;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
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
    /**
     * Drainage accumulation (in cells) an edge needs before it counts as a river. Lower = MORE rivers, and
     * each river turns ON further UPSTREAM (a river "starts" at the cell where its growing accumulation first
     * crosses this), so lowering it also pushes sources further INLAND and lengthens existing rivers (user:
     * "allow for more rivers to start inland"). Nudged 40 -> 30: a denser inland network without dropping to
     * thread-thin creeks -- width scales with sqrt(accum), so a threshold-30 source still opens ~15 blocks
     * wide. Lower further for still more/longer rivers (watch for the map filling with small tributaries);
     * raise back toward 40 if inland creeks get too busy. Pairs with {@link #SOURCE_MAX_BLOCK_Y} (the altitude
     * ceiling): raise that instead/as-well for higher-altitude headwaters, at the peak-perch risk its own note
     * describes. The stubby byproducts of a low threshold (lone cells that dive straight into the sea) are
     * culled separately by {@link #MIN_RIVER_LENGTH_CELLS}, so this can stay low for density.
     */
    private static final double RIVER_THRESHOLD = 30.0;
    /**
     * Minimum river LENGTH, in coarse cells (one cell = cellSizeBlocks, ~512 @ scale 2). A river NETWORK
     * whose longest source-&gt;mouth chain is shorter than this is dropped entirely by the routing core's
     * minimum-length prune, so a low {@link #RIVER_THRESHOLD} buys a dense inland network without peppering
     * the map with stubs: a lone river cell whose single edge dives into the sea renders as a ~chunk-long nub
     * (user: "a lot of single dot river highlights ... no more than a chunk in length ... make rivers have a
     * minimum length"). 3 drops 1- and 2-cell networks (the dots + the shortest single-edge stubs) while
     * keeping every multi-cell river the lowered threshold gained. Lower to 2 to delete only the literal
     * single dots; raise for a sparser map of just long rivers. MUST stay &lt;= {@link #HALO_CELLS}: an inner
     * cell has that many cells of routing context each way, so a network meeting the minimum always reads as
     * long enough in the region that owns it; a larger value could prune a long river near a region seam
     * (flicker).
     */
    private static final int MIN_RIVER_LENGTH_CELLS = 3;
    /**
     * Master switch for the GLOBAL drainage tier ({@link GlobalDrainageProvider}). When on, each region's
     * {@link RiverRouting} is given a continental ocean-distance sampler so a river whose sea lies beyond its
     * ~72-cell window still ramps its mouth to the real coast instead of perching/ending inland (the dominant
     * "rivers end just shy of the ocean" case). River DETECTION stays purely per-region: the tier's catchment
     * query is NOT wired into the threshold (an earlier attempt was reverted -- the synthetic drainage topology
     * doesn't match the locally-routed channels, so it spawned short stubs; see {@code GlobalDrainageSampler}).
     * The tier is cheap (synthetic elevation field, no ML inference) and deterministic; set false to A/B against
     * the pure per-region behaviour.
     */
    private static final boolean GLOBAL_ROUTING_ENABLED = true;
    /**
     * Source-altitude clip: rivers only exist at/below this block-Y. ROUND-34 LESSON: an ABSOLUTE cap is a
     * blunt instrument -- it truncates rivers running through perfectly good VALLEYS whose floor rises as it
     * goes inland (a Y=150 valley floor between Y=250 peaks is a legit medium river, but a low cap chops it),
     * so at 120 rivers were tiny coastal stubs. "Avoiding high terrain" is really about RELATIVE height
     * (valley vs peak), which the cost routing's relief penalty already handles -- so this is now just a HIGH
     * guard that excludes only extreme-peak headwater sources, set well above the inland valley-floor band to
     * restore river length. Expressed in block-Y (intuitive; sea level = 63) and converted to coarse metres
     * via the model resolution in the constructor. Lower for a stricter low-altitude-only feel (watch river
     * length); raise to let sources sit higher. (A relief-based source gate -- only start where LOCAL relief
     * is low, i.e. a real valley not a mountainside -- is the proper future lever if a tighter altitude feel
     * is wanted without shortening rivers.)
     */
    private static final int SOURCE_MAX_BLOCK_Y = 220;
    /** Smallest-stream half-width, in blocks. */
    private static final double BASE_HALF_WIDTH = 3.0;
    /** Blocks of half-width added per sqrt(accumulation) — big rivers get wider. */
    private static final double WIDTH_PER_SQRT_FLOW = 0.8;
    /** Deepest carve below the water surface, at the channel centreline (tapers to 0 at the banks). */
    private static final int MAX_CHANNEL_DEPTH_BLOCKS = 6;
    /** Base feathered-bank reach beyond the water half-width, in blocks (widened further for tall cuts).
     *  Tightened 34 -> 16 so the natural terrain comes CLOSER to the river's sides instead of holding a wide
     *  flat shelf (user: "the sides of the rivers are too flat... let the taper for the terrain be closer to
     *  the sides of the river"). The smoothstep apron still leaves a flat lip + rounds into the ground (no
     *  vertical stone), just over a shorter run. Raise if banks ever cliff; lower to hug the water tighter. */
    private static final double BANK_TAPER_BLOCKS = 16.0;
    /** Superseded by the height-scaled feather below; kept as a reference knob (no longer read). */
    private static final double BANK_TAPER_SLOPE = 0.35;
    /**
     * Max feathered-bank reach beyond the water half-width, in blocks. Sized so even a TALL cut tapers all
     * the way down to the ground at the gentle {@link #FEATHER_PER_WALL_BLOCK} grade -- a grassy slope, not a
     * vertical stone wall (user: "i need these to blend into the terrain by showing no stone. taper the land
     * till it meet the ground"). At 96 the cap bit for any wall over ~28 blocks, crushing high-relief banks
     * into a steep stone face; at this reach the gentle grade holds for walls up to ~64 blocks and stays
     * grass-friendly well beyond. The bank cull ({@code bankOuter}, L361) is DERIVED from this, so raising it
     * widens both the apron AND the columns considered. Raise further if the tallest walls still show stone
     * (watch gen perf -- a wider apron probes more fine tiles per column); lower if rivers carve too broad a
     * valley. {@link #DOME_MAX_REACH} tracks this so a cave-mouth flank feathers over the same span.
     */
    private static final double BANK_TAPER_MAX_BLOCKS = 176.0;
    /** Extra UPHILL-CUT apron reach per block of wall height -- taller cuts feather WIDER so they round over
     *  into a gentle slope, never a wall. Nudged 2.2 -> 1.8 -> 1.2: on CARVED land the height-scaled apron held
     *  a wide, dead-flat smooth shelf that stepped down with the channel and read man-made/rectangular (user:
     *  "the feather makes it flat for several blocks out... allow the landscape to be closer to the river when
     *  its carved the land"). The narrower reach brings natural terrain back close to the water; the
     *  {@link #bankRise} profile (gentle toe-kick off the waterline, flush at the top) keeps it a feathered
     *  1-block-stepped slope rather than a sheer wall, while its toe-kick stops the wide dead-flat shelf the
     *  reach used to hold. Lower further to hug tighter; raise if tall cuts ever cliff. */
    private static final double FEATHER_PER_WALL_BLOCK = 1.2;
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
     * SUPERSEDED by the grassy downhill TALUS (see the downhill branch in {@link #computeColumn}): the old
     * code laid only this {@code BANK_BERM_BLOCKS}-wide levee on the downhill side and handed straight back
     * to natural ground, which left the support pass to fill the perch with a vertical STONE embankment (the
     * cliff the river "rides", user: "taper the land till it meet the ground"). Kept as a reference knob.
     */
    private static final int BANK_BERM_BLOCKS = 3;
    /**
     * Downhill grassy TALUS (the perched-bank fix). When a river is perched above the land on its DOWNHILL
     * side, the dry bank can't drop below the pool, so instead of leaving the perch as a stone embankment we
     * taper it into a gentle grassy ramp from the containing lip down to the local ground. These size that
     * ramp; it mirrors the uphill apron but DESCENDS (a graded fill the foundation pass skins + supports):
     *   - {@code TALUS_BASE_BLOCKS}: base reach (a shallow/flush perch gets ~this, so it stays a tight lip).
     *   - {@code TALUS_RUN_PER_DROP}: horizontal run per block of perch height (the grade; 2.2 = ~1:2.2, the
     *       same gentle slope as the uphill apron, so the carved valley reads symmetric).
     *   - {@code TALUS_MAX_REACH}: cap on the ramp run. The downhill ramp is a FILL embankment (more terrain
     *       built + more gen cost than an uphill cut), so this is held BELOW the uphill cap on purpose; a
     *       perch deeper than ~{@code (cap-base)/run} tapers grassy-but-steeper rather than building an
     *       ever-wider plateau. Raise for gentler tall perches (watch fill volume + perf), lower to tuck it.
     */
    private static final double TALUS_BASE_BLOCKS = 6.0; // tightened 8 -> 6 to match the closer uphill apron
    private static final double TALUS_RUN_PER_DROP = 2.2;
    private static final double TALUS_MAX_REACH = 96.0;
    /**
     * A downhill-talus column is returned DRY by reporting its water surface this many blocks below the ramp
     * top, so the fluid picker's water band ({@code [bedY-2, waterSurfaceY]}) is empty and no water spills
     * down the slope. Must exceed {@code RIVER_SEAFLOOR_SEEP_DEPTH} (2) in the picker; 3 is the minimum.
     */
    private static final int TALUS_DRY_GAP_BLOCKS = 3;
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
    /**
     * Bank LIP height (blocks) -- how far the dry bank's innermost ring sits above the water surface, i.e. the
     * height of the first "rail" at the channel edge. Decoupled from {@link #RIVER_INCISION_BLOCKS} (which stays
     * the WATER-SEATING depth, an anti-flood knob) and lowered to 1: the shared value of 2 made the innermost
     * rail a hard 2-block step up from the water with no intermediate course (user: "the inner rails are 2
     * blocks tall when id like to see it step in 1 block increments"). At 1 the bank rises from the waterline in
     * clean 1-block steps. A 1-block lip still fully contains a still pool -- the channel-edge column is already
     * solid at the water level and the picker fills only {@code [bedY+1 .. waterSurfaceY]} (empty on any bank,
     * whose {@code bedY >= waterSurfaceY+1}) -- so this is purely the visible rail height. Raise toward 2 if a
     * bank ever weeps water over the lip; it never needs to exceed the seating depth.
     */
    private static final int BANK_LIP_BLOCKS = 1;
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

    // --- River caves (high-mountain springs that dive on a gentle gradient; see CaveRiverRouting) ---
    /**
     * Master switch for CAVE rivers. When {@code true}, each region also builds a {@link CaveRiverRouting}
     * (sparse, world-anchored high-mountain springs -- {@link #CAVE_SOURCE_MIN_BLOCK_Y}) and
     * {@link #computeColumn} probes it FIRST ({@link RiverRouting#sampleCaveColumn}); a column inside a cave
     * channel uses the cave's GRADIENT water surface and rides the bore/dome carve below (roofed where it runs
     * under high terrain, daylighting where the land drops below it). Surface rivers are UNAFFECTED: the bore
     * branch is gated on the per-column {@code isCave} flag (not this switch), so a surface river that meets
     * high terrain still open-cuts exactly as before. Set {@code false} to disable cave rivers entirely
     * (surface-only behaviour, byte-identical to before this feature).
     */
    private static final boolean CAVE_RIVERS_ENABLED = true;
    /** Cave-river SOURCE gate: a spring only forms on coarse terrain at/above this block-Y (deep enough in a
     *  hill/mountain for a roof). Primary frequency/feel knob -- raise for rarer, higher mountain-only caves. */
    private static final int CAVE_SOURCE_MIN_BLOCK_Y = 150;
    /** Burial depth (blocks) at the SPRING: the cavity-lake surface (and the channel water) start this far below
     *  the mountain surface, then the planner TAPERS the depth to ~0 by the end lake. The primary "how deep /
     *  how buried" knob -- raise so the river starts lower and does not hug the surface so soon (user). */
    private static final int CAVE_SOURCE_ROOF_BLOCKS = 60;
    /** Minimum gentle descent (blocks of drop per block of flow) enforced on the cave water surface so it stays
     *  STRICTLY downhill across flat/rising terrain. With the tapering-depth profile this is just the anti-uphill
     *  floor (not the primary descent, which follows the terrain down) -- keep it small so it never overshoots. */
    private static final double CAVE_GRADIENT_BLOCKS_PER_BLOCK = 0.012;
    /** A cave river may not end until the land has dropped at least this many blocks below its source. */
    private static final int CAVE_MIN_DROP_BLOCKS = 30;
    /** Local terrain slope (blocks/block) at/under which the land reads as a flat basin -- the end lake. */
    private static final double CAVE_FLAT_SLOPE_BLOCKS_PER_BLOCK = 0.06;
    /** Block-Y the cave river descends to before it ENDS -- now SEA LEVEL, because the destination is the OCEAN
     *  (the sea water takes over at the terminus), not a plains lake. Doubles as the sea-reach gate on sources:
     *  a spring forms only if its down[] chain reaches this Y within MAX_LENGTH_CELLS (high ground CLOSE to the
     *  ocean), so every cave river can run to the sea and emerge instead of boring forever underground. */
    private static final int CAVE_END_MAX_BLOCK_Y = 63;
    /** Cells of contiguous plains scanned past the first low+flat cell to centre the end lake on the basin floor
     *  (so it sits inside the plain, not on its rim). */
    private static final int CAVE_END_PLAINS_RUN_CELLS = 4;
    /** Final fraction of each cave river's flow distance FORCED open on the surface as a backstop, even if a
     *  roof still happens to fit there -- so the channel always daylights into the end lake. The taper already
     *  thins the roof out near the end, so this is secondary; keep it modest to favour "mostly underground". */
    private static final double CAVE_EMERGENCE_FRACTION = 0.20;
    /** Minimum CENTRELINE roof (blocks of rock over the water) for a cave column to BORE (stay buried) rather
     *  than open-cut (surface). Decided on the centreline so the whole channel width agrees (no half-bore seam).
     *  Lower = stays buried through thinner cover; higher = surfaces sooner. The river open-cuts -- surfaces --
     *  wherever the descending terrain thins the roof below this, which the taper drives to happen near the end. */
    private static final int CAVE_BURIED_MIN_ROOF_BLOCKS = 8;

    // --- Cave END LAKE: the open, plains-floor lake a cave river spills into (mirror of the source cavity, open) ---
    /** Radius (blocks) of the end lake's water pool (~2x = the lake width); a parabolic bowl within it. */
    private static final double CAVE_END_LAKE_RADIUS_BLOCKS = 27.0;
    /** Water depth (blocks) at the end-lake centre; the bowl shallows parabolically to 0 at the pool rim. */
    private static final int CAVE_END_LAKE_DEPTH_BLOCKS = 7;
    /** Gentle rise (blocks per block) of the dry shore beyond the end-lake pool rim, feathering up to the plain. */
    private static final double CAVE_END_LAKE_SHORE_SLOPE = 0.4;
    /** Footprint radius (blocks) for finding the nearest end lake: the pool radius plus its shore reach. */
    private static final double CAVE_END_LAKE_FOOTPRINT_RADIUS = 48.0;

    // --- Cave SOURCE CAVITY: the domed, submerged STARTING LAKE at each spring ("Large hall" preset) ---
    /** Radius (blocks) of the source lake's water pool. Within it the floor is a bowl; beyond it a dry shore. */
    private static final double CAVE_LAKE_RADIUS_BLOCKS = 18.0;
    /** Water depth (blocks) at the lake centre; the bowl shallows parabolically to 0 at the pool rim. */
    private static final int CAVE_LAKE_DEPTH_BLOCKS = 8;
    /** Air clearance (blocks) of the rock dome above the water at the chamber centre. */
    private static final int CAVE_DOME_CLEARANCE_BLOCKS = 18;
    /** Horizontal reach (blocks) of the dome from the lake centre; past where it meets the rising floor the
     *  chamber wall closes to solid rock. Doubles as the footprint radius for finding the nearest source. */
    private static final double CAVE_DOME_RADIUS_BLOCKS = 34.0;
    /** Gentle rise (blocks per block) of the dry shore beyond the pool rim, climbing toward the chamber wall. */
    private static final double CAVE_SHORE_SLOPE = 0.5;
    /** Half-width (blocks) of the OUTFLOW SPILLWAY breach cut through the lake rim toward the source's downstream
     *  node, so the lake drains into the cave channel instead of sitting as a sealed bowl. A column whose
     *  perpendicular distance to the outflow centreline is within this band is carved as part of the breach. */
    private static final double CAVE_SPILLWAY_HALF_WIDTH = 5.0;
    /** Water depth (blocks below the lake surface) of the spillway groove; kept wet end-to-end so the breach
     *  carries water continuously from the lake out to where the channel carve takes over downstream. */
    private static final int CAVE_SPILLWAY_DEPTH_BLOCKS = 3;
    /** Minimum air clearance (blocks) kept above the spillway water where it stays roofed; if the terrain is too
     *  thin to fit this under the surface, the breach opens to the sky as a short outflow canyon instead. */
    private static final int CAVE_SPILLWAY_HEADROOM_BLOCKS = 6;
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
    /** The dome surface meets the cave opening this many blocks above the roof (a thin framing lip). */
    private static final int DOME_RIM_LIP = 1;
    /** Horizontal dome reach per block of cap height -- matches the open-cut apron's gentle ratio. */
    private static final double DOME_REACH_PER_HEIGHT = 2.2;
    /**
     * Cap on the dome's LATERAL reach, in blocks. Matches the open-cut apron cap ({@code BANK_TAPER_MAX_BLOCKS})
     * so a cave-mouth arch feathers down to the ground over the same gentle span as an ordinary feathered bank
     * -- the dome flank is no longer crushed into a side cliff (user: "i dont want those cliff on the side").
     * Tracks {@link #BANK_TAPER_MAX_BLOCKS} literally so it can never drift from the apron; replace the
     * reference with a distinct literal here if a mouth flank ever needs a different span than an open bank.
     */
    private static final double DOME_MAX_REACH = BANK_TAPER_MAX_BLOCKS;
    /**
     * Cap on the dome's LONGITUDINAL reach, in blocks -- how far the mouth crater feathers UP/DOWNSTREAM
     * along the channel, back into the hill. This is the entrance/exit-FACE taper: the rock at the mouth
     * used to rear up as a vertical stone wall along the flow axis (the dome feathered only the LATERAL
     * flanks), so the face is now rounded back over this span the same way the sides are (user: "the
     * entrances and exits ... i dont want to see a stone wall ... gradually make its way down"). Held
     * BELOW the lateral cap ({@link #DOME_MAX_REACH}) on purpose: the crater must still pinch shut along a
     * buried corridor so its middle stays roofed + INVISIBLE on the map (user: "i dont ever want to see
     * that line"). A corridor longer than ~2x this keeps a buried middle; a ridge thinner than that gets
     * notched open (acceptable -- a short notch, not a corridor-long trench). Raise for a gentler, longer
     * entrance ramp (watch the map for open patches bridging short ridges); lower to tuck mouths tighter.
     */
    private static final double LON_MAX_REACH = 48.0;
    /**
     * ENTRANCE TAPER zone, in blocks along the flow. Within this distance of a true opening the river is
     * kept OPEN -- handed to the feathered open-cut apron instead of bored -- so a cave entrance/exit ramps
     * its banks down to the water over a short run rather than rearing up as a vertical face on the flow
     * axis (the dome only ever feathered the LATERAL flanks, never the head-on mouth face). Kept short so
     * the buried middle of any longer corridor still bores and stays roofed/invisible on the map (user:
     * "its okay for 10-15 blocks or so to allow the cliff entrances to smooth out to the rivers side").
     * Raise for a longer open approach (watch the map for short ridges notching open); lower to tuck mouths
     * tighter. Resolved at {@link #MOUTH_PROBE_STEP}-block granularity by {@link #mouthDistanceBlocks}.
     */
    private static final double MOUTH_OPEN_ZONE = 14.0;
    /**
     * The longitudinal reach is realised by probing the centreline UP/DOWNSTREAM along the flow tangent
     * for the nearest point whose (smoothed fine) roof drops to <= {@link #TUNNEL_ROOF_THRESHOLD} (the
     * true opening); that distance is the crater's longitudinal axis (0 AT the opening). The probe walks
     * {@link #MOUTH_PROBE_COUNT} steps of {@link #MOUTH_PROBE_STEP} blocks each way, so its reach
     * ({@code STEP*COUNT}) must cover {@link #LON_MAX_REACH} -- beyond it the roof reads as a buried
     * stretch and the cave stays roofed. Probes reuse the tile-cached fine heightmap (cheap once warm).
     */
    private static final double MOUTH_PROBE_STEP = 4.0;
    private static final int MOUTH_PROBE_COUNT = 12;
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
    /** Blocks per coarse metre (1/resolution); passed to {@link RiverRouting} to scale its routing cost. */
    private final double blocksPerMeter;
    /** Coarse-elevation (metres) ceiling for river sources, derived from {@link #SOURCE_MAX_BLOCK_Y}. */
    private final double maxSourceElevationMeters;
    /** Cave-river params in pipeline metres (derived from the block-Y knobs above via the model resolution),
     *  passed to {@link RiverRouting#setupCaveRivers}. */
    private final double caveSourceMinElevationMeters;
    private final double caveSourceRoofMeters;
    private final double caveGradientMetersPerBlock;
    private final double caveMinDropMeters;
    private final double caveFlatSlopeMetersPerBlock;
    private final double caveEndMaxElevationMeters;
    /** Continental drainage tier feeding every region's {@link RiverRouting} a global ocean-distance +
     *  catchment; null when {@link #GLOBAL_ROUTING_ENABLED} is false. */
    private final GlobalDrainageProvider globalDrainage;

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
        // Map block-Y <-> coarse metres via the model resolution -- the SAME mapping HeightConverter uses for
        // positive heights (blockY = meters/resolution + seaLevelY). blocksPerMeter scales the routing cost
        // into block units (so the W_* weights are resolution-independent); the source-altitude ceiling is
        // SOURCE_MAX_BLOCK_Y converted back to metres, so elevation <= cap  <=>  blockY <= SOURCE_MAX_BLOCK_Y.
        float resolution = WorldPipelineModelConfig.nativeResolution() / WorldScaleManager.clampScale(this.scale);
        this.blocksPerMeter = 1.0 / resolution;
        int seaLevelY = HeightConverter.convertToMinecraftHeight((short) 0, this.scale);
        this.maxSourceElevationMeters = (SOURCE_MAX_BLOCK_Y - seaLevelY) * resolution;
        // Cave-river knobs (block-Y / blocks / slope) -> pipeline metres, same resolution mapping as above.
        this.caveSourceMinElevationMeters = (CAVE_SOURCE_MIN_BLOCK_Y - seaLevelY) * resolution;
        this.caveSourceRoofMeters = CAVE_SOURCE_ROOF_BLOCKS * resolution;
        this.caveGradientMetersPerBlock = CAVE_GRADIENT_BLOCKS_PER_BLOCK * resolution;
        this.caveMinDropMeters = CAVE_MIN_DROP_BLOCKS * resolution;
        this.caveFlatSlopeMetersPerBlock = CAVE_FLAT_SLOPE_BLOCKS_PER_BLOCK * resolution;
        this.caveEndMaxElevationMeters = (CAVE_END_MAX_BLOCK_Y - seaLevelY) * resolution;
        this.globalDrainage = GLOBAL_ROUTING_ENABLED ? new GlobalDrainageProvider(seed, this.scale) : null;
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

        // CAVE SOURCE CAVITY first: the domed, roofed, submerged STARTING LAKE around each high spring. If this
        // column lies inside a cavity footprint, carve the chamber and return -- it OWNS the column (the channel
        // + surface massaging below are skipped). Returns null at the chamber rim/wall (dome met the floor) or
        // where fine data is missing, so the column then falls through to the cave CHANNEL carve -- which is
        // exactly how the river drains OUT of the lake and heads downstream.
        if (CAVE_RIVERS_ENABLED) {
            RiverRouting.CaveSource cavSrc = routing.sampleCaveSource(blockX, blockZ, CAVE_DOME_RADIUS_BLOCKS);
            if (cavSrc != null) {
                RiverColumn cavity = carveSourceCavity(blockX, blockZ, cavSrc);
                if (cavity != null) {
                    return cavity;
                }
            }
        }

        // CAVE END LAKE next: the open plains lake a cave river spills into. Like the source cavity it OWNS its
        // footprint (carved open to the sky, biome-skinned). Outside the pool + shore the carve returns null, so
        // the column falls through to the emergent open channel that feeds the lake.
        if (CAVE_RIVERS_ENABLED) {
            RiverRouting.CaveEnd cavEnd = routing.sampleCaveEnd(blockX, blockZ, CAVE_END_LAKE_FOOTPRINT_RADIUS);
            if (cavEnd != null) {
                RiverColumn lake = carveEndLake(blockX, blockZ, cavEnd);
                if (lake != null) {
                    return lake;
                }
            }
        }

        // CAVE rivers first: a sparse high-mountain spring network with a GRADIENT water surface. If this
        // column lies within a cave channel's footprint, use that sample (isCave) -- the surface-only steps
        // below (ocean ramp, valley-floor seat, gulf stop, sea-level floor) are skipped and the bore branch
        // is enabled for it. Otherwise fall through to the surface network exactly as before.
        RiverRouting.Sample s;
        boolean isCave = false;
        if (CAVE_RIVERS_ENABLED) {
            RiverRouting.Sample caveS = routing.sampleCaveColumn(blockX, blockZ);
            double caveOuter = caveS.halfWidthBlocks * (1.0 + MOUTH_FLARE_WIDEN)
                    + BANK_TAPER_MAX_BLOCKS + BANK_EDGE_VARIATION;
            if (caveS.distanceBlocks <= caveOuter) {
                s = caveS;
                isCave = true;
            } else {
                s = routing.sampleColumn(blockX, blockZ);
            }
        } else {
            s = routing.sampleColumn(blockX, blockZ);
        }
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
        if (!isCave && s.fineFloorY != RiverRouting.UNKNOWN_FLOOR_Y) {
            int seatedY = s.fineFloorY - RIVER_INCISION_BLOCKS;
            if (seatedY < waterSurfaceY) {
                waterSurfaceY = seatedY;
            }
        } else if (!isCave && fineSurfaceY != UNKNOWN_SURFACE_Y) {
            // FALLBACK (routing had no fine tile for this edge yet): the old per-column relief-incised seat.
            int valleyDrop = (int) Math.round(Math.min(VALLEY_MAX_DROP, VALLEY_BIAS * fineStats.relief));
            int seatedY = fineSurfaceY - RIVER_INCISION_BLOCKS - valleyDrop;
            if (seatedY < waterSurfaceY) {
                waterSurfaceY = seatedY;
            }
        } else if (isCave) {
            // CAVE: clamp the tapering water DOWN so it never floats above the ground, seated on the MONOTONE
            // CENTRELINE floor (s.fineFloorY) -- one value lerped along the centreline, FLAT across the channel
            // width -- exactly like a surface river. The old clamp used the per-column fine grade, which varied
            // across the width and along flow, so the water TERRACED into mismatched steps ("water against the
            // stream", user). min of two descending values stays monotone and only ever LOWERS the water: under
            // high ground the taper is far below the surface so this does nothing (the channel stays deep +
            // buried), and only near the end -- where the terrain has descended onto the water -- does it seat
            // the water just under the surface so it daylights. Fall back to the per-column grade only at a
            // region edge with no centreline floor data (rare).
            int seatY = (s.fineFloorY != RiverRouting.UNKNOWN_FLOOR_Y)
                    ? s.fineFloorY - RIVER_INCISION_BLOCKS
                    : (fineSurfaceY != UNKNOWN_SURFACE_Y ? fineSurfaceY - RIVER_INCISION_BLOCKS : waterSurfaceY);
            if (seatY < waterSurfaceY) {
                waterSurfaceY = seatY;
            }
        }

        // STOP AT FINE-SCALE WATER (kill the gulf-skip). The straight coarse chord can cross a fine bay
        // or lake the coarse map reads as land and keep emitting water to the far side. If the smoothed
        // fine ground is clearly BELOW sea level here, this column is a real water basin -- stop the
        // channel and let the natural lake/ocean water take over rather than striding across it. The
        // GULF_STOP_MARGIN keeps a flat coast right at sea level (which reaches the sea further on, via
        // the ocean-biome gate above) from tripping this, so it doesn't re-strand rivers on the shore.
        if (!isCave && fineSurfaceY != UNKNOWN_SURFACE_Y && fineSurfaceY <= seaLevelY - GULF_STOP_MARGIN) {
            return null;
        }

        // Never let the river's water surface sit below sea level: floor it at the base level so the
        // mouth meets the ocean flush instead of perching, while the bed clamp below guarantees the
        // channel never incises beneath the sea. The actual hand-off to the ocean happens at the
        // fine-terrain gate above; here we just keep the surface well-behaved as it ramps to the coast.
        if (!isCave && waterSurfaceY < seaLevelY) {
            waterSurfaceY = seaLevelY;
        }

        // RIVER CAVE (buried bore) vs OPEN-CUT (surface). A cave river stays UNDERGROUND while real rock stands
        // over the water, and surfaces only where the descending land thins that roof out -- which, routing to
        // the OCEAN, happens near the COAST. The decision is made PURELY on the CENTRELINE roof (s.fineFloorY -
        // water), uniform across the channel width (a per-column test would bore one bank and daylight the
        // other). Bore where centrelineRoof >= CAVE_BURIED_MIN_ROOF_BLOCKS; otherwise open-cut. THIS IS THE
        // CRATER FIX: open-cut fires ONLY where the roof is already thin (the water sits within a few blocks of
        // the fine surface), so the cut is always shallow -- never a deep feathered "meteor strike" bowl down to
        // water that sits far below a coarse-low / fine-high spot (the old forced-emergence failure). Inside a
        // bore, columns beyond the tunnel half-width are solid rock (return null). (The old mouth-crater /
        // entrance feathering is retired -- mouthDistanceBlocks, the DOME_*/TUNNEL_ENTRANCE_* knobs are kept for
        // a later emergence-mouth polish pass; the caveEmergent flag is retained but no longer drives the carve.)
        int roofHeight = (fineSurfaceY != UNKNOWN_SURFACE_Y) ? (fineSurfaceY - waterSurfaceY) : 0;
        int centrelineRoof = (isCave && s.fineFloorY != RiverRouting.UNKNOWN_FLOOR_Y)
                ? (s.fineFloorY - waterSurfaceY) : roofHeight;
        boolean caveBore = isCave && centrelineRoof >= CAVE_BURIED_MIN_ROOF_BLOCKS;
        if (caveBore && fineSurfaceY != UNKNOWN_SURFACE_Y) {
            double over = Math.max(0.0, roofHeight - TUNNEL_ROOF_THRESHOLD); // 0 under modest cover, grows under peaks
            double tunnelHalf = Math.min(TUNNEL_MAX_HALF_WIDTH,
                    TUNNEL_BASE_HALF_WIDTH + TUNNEL_WIDEN_PER_ROOF * over);
            if (s.distanceBlocks > tunnelHalf) {
                return null; // outside the bore: solid mountain rock (roof + walls)
            }
            int clearance = (int) Math.round(Math.min((double) TUNNEL_MAX_CLEARANCE,
                    TUNNEL_BASE_CLEARANCE + TUNNEL_CLEARANCE_PER_ROOF * over));
            int ceilY = waterSurfaceY + clearance + ceilingBump(blockX, blockZ);
            int maxCeilY = fineSurfaceY - CEIL_MIN_ROOF;                      // keep >= CEIL_MIN_ROOF rock (no skylight)
            if (ceilY > maxCeilY) ceilY = maxCeilY;
            if (ceilY < waterSurfaceY + CEIL_MIN_HEADROOM) ceilY = waterSurfaceY + CEIL_MIN_HEADROOM;
            // Wide-U cross-section: one parabola for the solid floor across the bore -- deepest at the centreline
            // (a real water channel), rising to a cupping rim at the bore edge. (The foundation rebuilds this U
            // wall solid where a pre-existing cavern carved it away.)
            int headroom = ceilY - waterSurfaceY;
            int wallRise = Math.max(2, (int) Math.round(headroom * CAVE_WALL_HEIGHT_FRAC));
            double frac = tunnelHalf > 1e-6 ? s.distanceBlocks / tunnelHalf : 1.0; // 0 centre, 1 bore edge
            double bowl = -MAX_CHANNEL_DEPTH_BLOCKS
                    + Math.pow(frac, CAVE_WALL_EXP) * (MAX_CHANNEL_DEPTH_BLOCKS + wallRise);
            int caveBedY = waterSurfaceY + (int) Math.round(bowl);
            return new RiverColumn(waterSurfaceY, caveBedY, ceilY, isCave);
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
            // NATURAL BANK THAT FOLLOWS THE LOCAL GROUND (asymmetric: wide gentle cut uphill, grassy ramp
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
            //     without spilling it, so taper the perch into a gentle grassy RAMP from the lip down to the
            //     local ground (a graded fill the foundation skins + supports), instead of leaving the support
            //     pass to fill the perch with a vertical stone embankment (the cliff the river used to "ride").
            // (Walls taller than TUNNEL_ROOF_THRESHOLD reach here only within a cave's entrance zone -- the
            // MOUTH_OPEN_ZONE fall-through above keeps the mouth open so it feathers; elsewhere they bore.)
            int localSurfaceY = (fineTile != null)
                    ? sampleFineSurfaceY(fineTile, blockX, blockZ, LOCAL_SURFACE_RADIUS)
                    : UNKNOWN_SURFACE_Y;
            int targetTopY = (localSurfaceY != UNKNOWN_SURFACE_Y)
                    ? localSurfaceY : waterSurfaceY + BANK_DEFAULT_WALL;
            double over = s.distanceBlocks - effHalfWidth;
            if (targetTopY > waterSurfaceY) {
                // Uphill cut: rounded slope that climbs off the waterline lip and rounds flush into the real ground.
                int wallHeight = targetTopY - waterSurfaceY;
                double bankReach = Math.min(BANK_TAPER_MAX_BLOCKS,
                        BANK_TAPER_BLOCKS + FEATHER_PER_WALL_BLOCK * wallHeight)
                        + BANK_EDGE_VARIATION * bankEdgeNoise(blockX, blockZ);
                if (over > bankReach) {
                    return null; // past the feathered apron: undisturbed natural terrain
                }
                double u = bankReach > 1e-6 ? over / bankReach : 1.0;   // 0 at the waterline, 1 at the apron top
                double erodeAmp = EROSION_DEPTH * Math.min(1.0, wallHeight / EROSION_FULL_HEIGHT);
                // bankRise (smoothstep body + a gentle toe-kick) instead of smoothstep alone, whose dead-flat
                // toe laid a wide flat shelf beside the water that stepped down with the channel and read
                // man-made on carved land -- and instead of the reverted pure ease-out, whose steep toe lost the
                // outward taper (flat vertical walls, user). The gentle toe hugs carved terrain close to the
                // water (tiny lip, no shelf) yet keeps the rounded, flush-topped taper. erosionWindow fades the
                // gouges to 0 at BOTH ends (clean 1-block lip, flush top) so the cut never ends on a raised
                // erosion ridge that cliffs to natural ground (the "guard rail with no feather"), while still
                // roughing the mid-face.
                int rise = (int) Math.round(bankRise(u) * wallHeight
                        + erodeAmp * erosionNoise(blockX, blockZ) * erosionWindow(u));
                bedY = waterSurfaceY + Math.max(BANK_LIP_BLOCKS, rise); // 1-block containing lip, then 1-block steps
            } else {
                // DOWNHILL: the river is PERCHED above the land on this side (coarse routing ran it across a
                // slope). The dry bank can't drop below the pool without spilling it, so the old code laid a
                // 3-block levee and handed straight back to natural ground -- but the foundation support pass
                // then fills the gap between the perched channel and the lower ground with a vertical STONE
                // embankment, which reads as the cliff the river "rides" (user: "i need these to blend into
                // the terrain by showing no stone. taper the land till it meet the ground" -- the wall is the
                // perched DOWNHILL face, NOT the uphill cut). Instead taper that drop into a gentle grassy
                // ramp: a bankRise descent (gentle toe-kick) from the containing lip down to the local ground, mirroring the
                // uphill apron. The ramp surface stays ABOVE the real ground (a graded fill), so the carve
                // leaves it (can only remove) and the foundation pass skins it the biome surface + supports
                // it solid -- a grassy hillside, not a stone wall. Returned as a DRY column (the reported
                // water surface is dropped TALUS_DRY_GAP_BLOCKS below the ramp top, so the fluid picker's
                // [bedY-2, waterSurfaceY] water band is empty) so no water spills down the slope; the real
                // channel water is held by the wet columns within the half-width. bankRise hits 1 at
                // over==reach, so the ramp meets the natural ground flush there -- no residual step.
                int lipY = waterSurfaceY + BANK_LIP_BLOCKS;              // 1-block containing lip at the channel edge
                int dropHeight = lipY - targetTopY;                      // perch: lip height above local ground
                double talusReach = Math.min(TALUS_MAX_REACH,
                        TALUS_BASE_BLOCKS + TALUS_RUN_PER_DROP * dropHeight)
                        + BANK_EDGE_VARIATION * bankEdgeNoise(blockX, blockZ); // undulate the toe like the apron
                if (over > talusReach) {
                    return null; // past the grassy talus: undisturbed natural downhill terrain
                }
                double u = talusReach > 1e-6 ? over / talusReach : 1.0;  // 0 at the lip, 1 where it meets ground
                double erodeAmp = EROSION_DEPTH * Math.min(1.0, dropHeight / EROSION_FULL_HEIGHT);
                // Mirror the uphill bank: bankRise descent (gentle off the lip, flush at the toe) +
                // erosionWindow (gouges fade to 0 at the lip and where it meets ground) so the downhill fill
                // ramp hugs the channel and dies flush into the natural ground, no flat berm or eroded toe step.
                int descent = (int) Math.round(bankRise(u) * dropHeight
                        + erodeAmp * erosionNoise(blockX, blockZ) * erosionWindow(u));
                int talusSurfaceY = lipY - descent;                      // grassy ramp surface (>= local ground)
                if (talusSurfaceY <= targetTopY) {
                    return null; // reached/below the natural ground: hand back to undisturbed terrain
                }
                // DRY column: pin the reported water surface just under the ramp top so the picker places no
                // water on the slope. ceilY stays OPEN_SKY (2-arg) -> the foundation skins it BAND_LAND_BANK.
                return new RiverColumn(talusSurfaceY - TALUS_DRY_GAP_BLOCKS, talusSurfaceY, RiverColumn.OPEN_SKY, isCave);
            }
        }
        // The water SURFACE is floored at sea level (above), but the BED is deliberately NOT clamped
        // there: the channel is allowed to sit a few blocks below the waterline so the river has real
        // depth (3-6 blocks), even at the mouth where the surface is pinned to sea level. The bed can
        // therefore reach waterSurfaceY - MAX_CHANNEL_DEPTH_BLOCKS (never deeper than ~6 below sea).
        // This does NOT trench the sea: the ocean-biome gate above stops emission at the real ocean,
        // so open water is never carved ("no Moses").

        return new RiverColumn(waterSurfaceY, bedY, RiverColumn.OPEN_SKY, isCave);
    }

    /**
     * Carve the domed, submerged STARTING LAKE around a cave spring. Given this column's horizontal distance
     * to the lake centre ({@code src.distanceBlocks}) and the still-water level ({@code src.lakeSurfaceMeters}),
     * shape a parabolic water bowl ringed by a gentle dry shore, all enclosed under a rock dome that eases down
     * to meet the floor at the chamber rim. The column is roofed (finite {@code ceilY}) and flagged LUSH so the
     * foundation pass skins the bed + shore green. Returns {@code null} at the rim/wall (the dome has met the
     * rising floor -> solid rock) or where the fine surface is unknown (so we cannot guarantee the dome stays
     * under the terrain) -- the column then falls through to the channel carve, which drains the lake out.
     */
    private RiverColumn carveSourceCavity(int blockX, int blockZ, RiverRouting.CaveSource src) {
        double d = src.distanceBlocks;

        double clampedMeters = Math.max(-32768.0, Math.min(32767.0, src.lakeSurfaceMeters));
        int lakeSurfaceY = HeightConverter.convertToMinecraftHeight((short) Math.round(clampedMeters), scale)
                - WATER_INSET_BLOCKS;

        // The dome roof must stay UNDER the (smoothed) fine terrain so it never punches a skylight; with no
        // fine data here we cannot guarantee that, so skip the cavity for this column (it falls through).
        FineTile fineTile = fetchFineTile(blockX, blockZ);
        if (fineTile == null) {
            return null;
        }
        FineStats fineStats = sampleFineStats(fineTile, blockX, blockZ, FINE_SMOOTH_RADIUS);
        if (fineStats == null || fineStats.gradeY == UNKNOWN_SURFACE_Y) {
            return null;
        }
        int fineSurfaceY = fineStats.gradeY;
        int maxCeilY = fineSurfaceY - CEIL_MIN_ROOF;
        // Guarantee a ROOFED starting lake even where the fine terrain is thinner than the dome wants: drop the
        // lake surface so a roof + headroom always fit (so EVERY spring gets a starting lake -- no orphaned
        // daylighting channel -- and never an open-sky lake on a slope). The cap keeps CEIL_MIN_ROOF rock plus
        // CEIL_MIN_HEADROOM of air above the water; the deep tapering spring level usually sits well below it.
        int roofedSurfaceCap = maxCeilY - CEIL_MIN_HEADROOM;
        if (lakeSurfaceY > roofedSurfaceCap) {
            lakeSurfaceY = roofedSurfaceCap;
        }

        // OUTFLOW SPILLWAY: this column lies on the breach iff it is within a narrow band of the source's outflow
        // centreline (the same spline edge source->down[source] the channel carve uses). The breach cuts a wet
        // groove through the rim so the lake DRAINS into the downstream channel instead of sitting as a sealed
        // bowl (user: "the lake needs an opening for the river to flow"). Off the breach the chamber stays domed
        // and walled exactly as before -- only the downstream outflow side is notched open.
        boolean spillway = src.outflowPerpBlocks <= CAVE_SPILLWAY_HALF_WIDTH;

        // FLOOR: a parabolic water bowl within the lake radius (deepest at the centre, rising to the waterline
        // at the pool rim), then a gentle dry shore climbing beyond it toward the chamber wall.
        int floorY;
        boolean wet;
        if (d <= CAVE_LAKE_RADIUS_BLOCKS) {
            double frac = CAVE_LAKE_RADIUS_BLOCKS > 1e-6 ? d / CAVE_LAKE_RADIUS_BLOCKS : 1.0;
            int depth = (int) Math.round(CAVE_LAKE_DEPTH_BLOCKS * (1.0 - frac * frac));
            if (depth > 0) {
                floorY = lakeSurfaceY - depth;
                wet = true;
            } else {
                floorY = lakeSurfaceY; // exact pool rim: floor sits at the waterline
                wet = false;
            }
        } else {
            double over = d - CAVE_LAKE_RADIUS_BLOCKS;
            floorY = lakeSurfaceY + 1 + (int) Math.round(over * CAVE_SHORE_SLOPE);
            wet = false;
        }

        // Carve the spillway groove: keep the DEEPER of the bowl floor vs the breach floor, so mid-lake stays a
        // deep pool while the rising rim/shore is cut back down to a wet channel at the lake level. Always wet.
        if (spillway) {
            int spillFloorY = lakeSurfaceY - CAVE_SPILLWAY_DEPTH_BLOCKS;
            if (spillFloorY < floorY) {
                floorY = spillFloorY;
            }
            wet = true;
        }

        // DOME: a half-ellipsoid roof, tallest at the centre, easing to the waterline by the dome radius and
        // bumped per column like the bore ceiling; clamped to keep >= CEIL_MIN_ROOF rock above it (no skylight).
        double domeFrac = CAVE_DOME_RADIUS_BLOCKS > 1e-6 ? d / CAVE_DOME_RADIUS_BLOCKS : 1.0;
        double domeProfile = Math.sqrt(Math.max(0.0, 1.0 - domeFrac * domeFrac));
        int ceilY = lakeSurfaceY + (int) Math.round(CAVE_DOME_CLEARANCE_BLOCKS * domeProfile)
                + ceilingBump(blockX, blockZ);
        if (ceilY > maxCeilY) {
            ceilY = maxCeilY;
        }

        if (spillway) {
            // Keep the breach OPEN end-to-end -- never re-seal it with rock at the rim, and (per the user's "no
            // rivers out the side of the mountain") never open it to the SKY either: where the terrain is too
            // thin to roof at this groove depth, DEEPEN the groove so a roof still fits. It carries the lake's
            // water out UNDER cover, so the lake and the buried channel stay connected.
            int spillCeilY = Math.max(ceilY, lakeSurfaceY + CAVE_SPILLWAY_HEADROOM_BLOCKS);
            if (spillCeilY > maxCeilY) {
                spillCeilY = maxCeilY;
            }
            if (spillCeilY - floorY < CEIL_MIN_HEADROOM) {
                floorY = spillCeilY - CEIL_MIN_HEADROOM; // deepen the groove to keep a roof (was: open to the sky)
            }
            return new RiverColumn(lakeSurfaceY, floorY, spillCeilY, true, true);
        }

        // Where the dome has descended onto the rising floor (the chamber rim/wall), there is no chamber here
        // -> solid rock. Return null so the column falls through to the channel carve (the lake's outflow).
        if (ceilY - floorY < CEIL_MIN_HEADROOM) {
            return null;
        }

        if (wet) {
            // Water-bowl column: the lake fills floorY..lakeSurfaceY; roofed + lush.
            return new RiverColumn(lakeSurfaceY, floorY, ceilY, true, true);
        }
        // Dry shore/wall under the dome: report the water surface below the floor so the picker lays no water
        // here (the lake itself is held by the wet bowl columns); roofed + lush so the shore is skinned green.
        return new RiverColumn(floorY - TALUS_DRY_GAP_BLOCKS, floorY, ceilY, true, true);
    }

    /**
     * Carve the OPEN plains END LAKE a cave river spills into -- the mirror of {@link #carveSourceCavity}, but
     * open to the sky and biome-skinned (not a roofed lush dome). Shapes a parabolic water bowl ringed by a
     * gentle dry shore that feathers up to the surrounding plain. Returns {@code null} beyond the shore (where it
     * meets the natural ground), so the column falls through to the emergent open channel that feeds the lake.
     */
    private RiverColumn carveEndLake(int blockX, int blockZ, RiverRouting.CaveEnd end) {
        double d = end.distanceBlocks;

        double clampedMeters = Math.max(-32768.0, Math.min(32767.0, end.lakeSurfaceMeters));
        int lakeSurfaceY = HeightConverter.convertToMinecraftHeight((short) Math.round(clampedMeters), scale)
                - WATER_INSET_BLOCKS;

        // Seat the lake IN the basin: keep its surface at/under the smoothed fine grade so it never perches above
        // the plain. (No fine data here -> still carve the pool; the shore feather just cannot clamp to ground.)
        FineTile fineTile = fetchFineTile(blockX, blockZ);
        int fineSurfaceY = UNKNOWN_SURFACE_Y;
        if (fineTile != null) {
            FineStats fineStats = sampleFineStats(fineTile, blockX, blockZ, FINE_SMOOTH_RADIUS);
            if (fineStats != null) {
                fineSurfaceY = fineStats.gradeY;
            }
        }
        if (fineSurfaceY != UNKNOWN_SURFACE_Y && lakeSurfaceY > fineSurfaceY - 1) {
            lakeSurfaceY = fineSurfaceY - 1; // sit just below the plain surface (a flush basin pond)
        }

        if (d <= CAVE_END_LAKE_RADIUS_BLOCKS) {
            // Parabolic water bowl: deepest at the centre, shallowing to the waterline at the pool rim.
            double frac = CAVE_END_LAKE_RADIUS_BLOCKS > 1e-6 ? d / CAVE_END_LAKE_RADIUS_BLOCKS : 1.0;
            int depth = (int) Math.round(CAVE_END_LAKE_DEPTH_BLOCKS * (1.0 - frac * frac));
            if (depth > 0) {
                return new RiverColumn(lakeSurfaceY, lakeSurfaceY - depth, RiverColumn.OPEN_SKY, true, false);
            }
            // Exact pool rim: bed at the waterline, no water laid here (dry).
            return new RiverColumn(lakeSurfaceY - TALUS_DRY_GAP_BLOCKS, lakeSurfaceY,
                    RiverColumn.OPEN_SKY, true, false);
        }
        // Dry shore: a gentle ramp climbing from the pool rim toward the plain; hand back to natural ground once
        // the ramp reaches the fine surface (so the lake never raises a mound above the plain).
        double over = d - CAVE_END_LAKE_RADIUS_BLOCKS;
        int shoreTopY = lakeSurfaceY + 1 + (int) Math.round(over * CAVE_END_LAKE_SHORE_SLOPE);
        if (fineSurfaceY != UNKNOWN_SURFACE_Y && shoreTopY >= fineSurfaceY) {
            return null; // the ramp met the plain: undisturbed natural terrain
        }
        return new RiverColumn(shoreTopY - TALUS_DRY_GAP_BLOCKS, shoreTopY, RiverColumn.OPEN_SKY, true, false);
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
     * {@code MOUTH_PROBE_STEP*MOUTH_PROBE_COUNT} blocks (a buried stretch, not a mouth). This is the
     * LONGITUDINAL axis of the open mouth crater: it rounds the entrance/exit face down over this distance
     * and hands back to roofed (invisible) mountain beyond it, so the cave stays buried mid-corridor. The
     * water-surface datum is the query column's (it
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

    /** Toe-kick strength of {@link #bankRise}: the bank profile's SLOPE right at the waterline lip (u=0).
     *  0 == pure smoothstep (a dead-flat toe -> the wide flat shelf on carved land); ~2 == the reverted 48/n
     *  ease-out (a steep, near-vertical toe -> banks that "lost their taper outwards", user). This small
     *  positive kick is the middle ground: the bank eases OUT of the lip on a gentle grade (keeps the outward
     *  taper) yet climbs off the 1-block lip fast enough that no wide flat shelf forms beside a carved channel.
     *  Raise toward 1.5 to pull carved terrain tighter to the water (steeper toe, smaller shelf); lower toward
     *  0.3 for an even gentler taper (closer to the old smoothstep, but the carved shelf creeps back). */
    private static final double BANK_TOE_KICK = 0.75;

    /**
     * Bank/talus rise profile in [0,1]: a smoothstep S-curve body PLUS a small linear toe-kick. It leaves the
     * waterline lip on a GENTLE outward grade (slope {@link #BANK_TOE_KICK} at u=0 -- not smoothstep's dead-flat
     * 0, not the reverted ease-out's steep 2) and still rounds FLUSH into the natural ground at the far end
     * (slope 0 at u=1). Why the blend: smoothstep's flat toe laid a wide dead-flat shelf beside a carved channel
     * that read man-made (the 47/n "red circle" strip); the 48/n pure ease-out killed the shelf but rose so
     * steeply off the lip that banks lost their outward taper and read as flat vertical walls (user). The
     * toe-kick decouples the two: a gentle-but-nonzero toe hugs carved terrain close to the water (tiny ~1-block
     * lip, no shelf) while the smoothstep body keeps the gentle, flush-topped taper the user liked. The sum is
     * monotonic and stays within [0,1] (the kick {@code u(1-u)^2} is 0 at both ends and peaks ~0.15), so the
     * bank never overshoots the natural ground. Paired with the reach knob {@link #FEATHER_PER_WALL_BLOCK}.
     */
    private static double bankRise(double u) {
        if (u <= 0.0) return 0.0;
        if (u >= 1.0) return 1.0;
        double smooth = u * u * (3.0 - 2.0 * u);                // S-curve body: gentle taper, flush (slope 0) at the top
        double toe = BANK_TOE_KICK * u * (1.0 - u) * (1.0 - u); // small slope off the lip -> no wide flat shelf
        return smooth + toe;
    }

    /**
     * Window in [0,1] applied to the bank/talus erosion noise: {@code 4u^2(1-u)}. Zero at BOTH ends with a
     * gentle quadratic ramp off u=0, so the eroded gouges vanish at the waterline lip (clean 1-block rail) and
     * at the apron top / talus toe (flush meeting with natural ground -- no raised erosion ridge that would
     * cliff off as a "guard rail with no feather"), while keeping full gouge strength across the mid-face (the
     * value matches the old linear {@code u} weighting at u=0.5, so tall cliffs erode as before). Peak at u=2/3.
     */
    private static double erosionWindow(double u) {
        if (u <= 0.0 || u >= 1.0) return 0.0;
        return 4.0 * u * u * (1.0 - u);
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

    /**
     * Per-cell CAVE-river mask for a coarse window — backs the explorer's cave overlay, exactly as
     * {@link #riverFlowGrid} backs the surface overlay (same tiling, same {@link #regionFor} dedup, same
     * row-major {@code (ci0+r, cj0+c) -> [r*W + c]} indexing). {@code true} where the cell carries a cave
     * channel, {@code false} otherwise. The cave network never accumulates surface flow, so it is absent
     * from {@code riverFlowGrid}; this is its parallel preview. All-{@code false} when caves are disabled.
     */
    public boolean[] caveRiverGrid(int ci0, int ci1, int cj0, int cj1) {
        int H = Math.max(0, ci1 - ci0);
        int W = Math.max(0, cj1 - cj0);
        boolean[] cave = new boolean[H * W];
        if (!CAVE_RIVERS_ENABLED) {
            return cave; // caves off: nothing to draw
        }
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
                if (lr >= 0 && lr < routing.rows() && lc >= 0 && lc < routing.cols() && routing.caveRiverAt(lr, lc)) {
                    cave[r * W + c] = true;
                }
            }
        }
        return cave;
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
                0.0,  // waterBelowTerrain: water inset applied in block space (WATER_INSET_BLOCKS)
                maxSourceElevationMeters, blocksPerMeter, // medium-altitude source clip + cost-routing scale
                MIN_RIVER_LENGTH_CELLS);                  // drop sub-minimum-length networks (kills single-dot stubs)
        // Seat the water surface on the real fine valley floor via a MONOTONE per-node profile (probed
        // lazily at river nodes, cached). Keeps RiverRouting MC-free; see sampleFloorYAtWorld.
        routing.setFineFloorSampler(this::sampleFloorYAtWorld);
        // Feed the continental tier so a river whose sea / catchment falls outside this region's window still
        // ramps to the real coast and stays detected across seams (see GlobalDrainageProvider). World-anchored
        // + deterministic; null when GLOBAL_ROUTING_ENABLED is false (then behaviour is exactly per-region).
        if (globalDrainage != null) {
            routing.setGlobalDrainageSampler(globalDrainage);
        }
        // CAVE rivers: build the high-mountain spring network over this region's filled elevation + down[].
        if (CAVE_RIVERS_ENABLED) {
            routing.setupCaveRivers(caveSourceMinElevationMeters, caveSourceRoofMeters,
                    caveGradientMetersPerBlock, caveMinDropMeters, caveFlatSlopeMetersPerBlock,
                    caveEndMaxElevationMeters, CAVE_END_PLAINS_RUN_CELLS, CAVE_EMERGENCE_FRACTION);
        }
        return routing;
    }
}
