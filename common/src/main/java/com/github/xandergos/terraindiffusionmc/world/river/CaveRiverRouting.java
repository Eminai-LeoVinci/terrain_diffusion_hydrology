package com.github.xandergos.terraindiffusionmc.world.river;

/**
 * Pure, MC-free planner for CAVE rivers -- the user's "cave rivers are their own future project with their
 * own starting rules" feature (see {@code CachedCoarseRiverProvider.CAVE_RIVERS_ENABLED}). Unlike surface
 * rivers (which turn ON only once they drop BELOW the medium-altitude band, see
 * {@link RiverRouting#rawRiverCell}), a cave river is SOURCED HIGH -- deep inside a mountain -- and dives
 * down on a gentle gradient toward a lower basin, running under a roof of rock the whole way until the land
 * descends to meet it.
 *
 * <p><b>Method B (downstream growth), not A (two-point connect).</b> A cave river is a high source cell plus
 * the existing steepest-descent {@code down[]} chain from {@link RiverRouting} -- the same oceanward routing
 * the surface rivers use -- with a cave-specific WATER-SURFACE profile imposed on top. It never fights gravity
 * (the chain is monotone-descending after depression fill) and never has to scan a distant basin on the
 * synthetic continental field (whose drainage topology does NOT match the local channels -- the lesson of the
 * 52/n revert). The destination EMERGES locally where the descent flattens.</p>
 *
 * <p><b>What this class computes</b> (pure function of the inputs + seed; no Minecraft, no inference):</p>
 * <ul>
 *   <li><b>Sources</b> -- a sparse, deterministic, world-anchored set of high-terrain cells. At most one
 *       candidate per {@link #SUPER_CELLS}x{@link #SUPER_CELLS} super-block of coarse cells: the block's
 *       candidate cell is a seed-jittered point near the block centre ("a selected area within a circle, not
 *       the exact centre" -- user), promoted to a source iff its elevation clears
 *       {@code minSourceElevationMeters} (deep mountain) and it has a downhill exit. Keying the jitter off the
 *       ABSOLUTE super-block index (as {@link RiverRouting#jitter} keys off absolute cells) makes a source a
 *       pure function of (world position, seed): overlapping region windows agree, so sources never shuffle
 *       across a seam or when the region/halo tiling changes.</li>
 *   <li><b>Paths</b> -- from each source, follow {@code down[]} downstream, marking {@link #isPathCell}.</li>
 *   <li><b>Tapering-depth water surface</b> -- {@link #waterMeters} per path cell: the terrain elevation minus
 *       a burial depth that TAPERS from {@code sourceRoofMeters} at the spring to ~0 at the end, then a
 *       downstream running-min (each cell at least {@code gradientMetersPerBlock * step} below the last) so it
 *       descends STRICTLY -- never uphill, and never overshooting far below the end terrain (the failure of a
 *       fixed gradient on long paths, which stranded the channel deep underground at the lake). The channel
 *       thus runs a decent depth under the high ground and rises to daylight only as it nears the end; the
 *       provider's bore/open carve reads the roof height and roofs or surfaces each column accordingly.</li>
 *   <li><b>Ends</b> -- {@link #isEnd}: where the path stops. Following {@code down[]} oceanward it ends at the
 *       FIRST cell that has dropped at least {@code minDropMeters} below the source AND fallen to/below
 *       {@code endMaxElevationMeters} (genuinely low -- "nearest path to ocean", NOT hunting for flat ground,
 *       which marched the path on through hills); it then scans up to {@code plainsRunCells} further cells and
 *       ends on the LOWEST, flagged {@link #isEndLake} for an open end lake. It also stops at a sink/edge, the
 *       {@link #MAX_LENGTH_CELLS} cap, or a merge into an already-claimed cave path (the lower-indexed source
 *       wins, order-independent); a low end opens a lake, a merge does not (it flows into the claimed path).</li>
 *   <li><b>Emergence</b> -- {@link #isEmergent}: the final {@code emergenceFraction} of each path's flow runs
 *       OPEN on the surface (the river daylights and meanders to the end lake); the earlier majority stays
 *       buried, so the provider roofs it and never daylights a cave on a mountainside.</li>
 * </ul>
 *
 * <p>Distances use the same D8 step convention as {@link RiverRouting#computeOceanDistance} (orthogonal step
 * = {@code cellSize} blocks, diagonal = {@code sqrt(2) * cellSize}). Elevation is the caller's already
 * depression-FILLED coarse grid (metres), so the {@code down[]} chain is guaranteed acyclic and descending.</p>
 *
 * <p><b>Not yet wired:</b> this is the Phase-1 routing core, validated by an offline self-test. Phase 2
 * consumes it from {@link RiverRouting}/{@code CachedCoarseRiverProvider} behind {@code CAVE_RIVERS_ENABLED}.</p>
 */
public final class CaveRiverRouting {

    /** One candidate cave source per this many coarse cells, each way (a {@code SUPER_CELLS}^2 super-block).
     *  Larger = sparser cave rivers. At scale 2 one cell is ~512 blocks, so 6 ~= a candidate every ~3 km. */
    static final int SUPER_CELLS = 6;
    /** The per-block candidate may sit up to this many cells off the block centre (the jitter "circle"). Kept
     *  below {@code SUPER_CELLS/2} so a candidate always stays inside its own super-block (one source/block). */
    static final int JITTER_RADIUS_CELLS = 2;
    /** Hard cap on a cave river's length in cells, so a pathological chain that never flattens still ends. */
    static final int MAX_LENGTH_CELLS = 96;

    private static final double SQRT2 = 1.4142135623730951;

    private final float[] elevation; // FILLED coarse elevation, metres, row-major [r*cols + c]
    private final int[] down;        // RiverRouting's steepest-descent downstream chain (-1 = sink/edge)
    private final int rows;
    private final int cols;
    private final int cellSize;
    private final int originX;       // world block X of cell [*,0]; an exact multiple of cellSize
    private final int originZ;       // world block Z of cell [0,*]; an exact multiple of cellSize
    private final long seed;

    private final double minSourceElevationMeters;  // deep-mountain gate (metres)
    private final double sourceRoofMeters;          // cavity-lake surface sits this far below the mountain surface
    private final double gradientMetersPerBlock;    // gentle descent of the water surface per block of flow
    private final double minDropMeters;             // a path must drop at least this far before it may end
    private final double flatSlopeMetersPerBlock;   // local slope at/under this counts as "flat" -> end basin
    private final double endMaxElevationMeters;     // a path may end only at/below this elevation (the low-plains gate)
    private final int plainsRunCells;               // cells of contiguous plains scanned past the rim to centre the end lake
    private final double emergenceFraction;         // final fraction of the flow distance carved OPEN on the surface

    private final boolean[] source;   // source (cavity-lake centre) cells
    private final boolean[] path;     // all cells on a cave-river path (source..end inclusive)
    private final boolean[] end;      // end cells (channel terminus; excluded from the channel draw)
    private final boolean[] endLake;  // end cells that qualify for an OPEN plains end-lake (low + flat)
    private final boolean[] emergent; // path cells in the final emergenceFraction (surface run); buried elsewhere
    private final float[] waterMeters; // gradient water-surface metres per path cell; NaN off-path
    private int sourceCount;

    /**
     * @param elevation     FILLED coarse elevation grid (metres), {@code rows*cols}, row-major
     * @param down          steepest-descent downstream index per cell, or -1 (from {@link RiverRouting})
     * @param rows          grid rows (Z); {@code cols} columns (X)
     * @param cellSize      blocks per coarse cell
     * @param originX       world block X of cell [*,0] (a multiple of {@code cellSize})
     * @param originZ       world block Z of cell [0,*] (a multiple of {@code cellSize})
     * @param seed          world seed (drives the deterministic, world-anchored source jitter)
     * @param minSourceElevationMeters elevation a cell must clear to host a cave source (the deep-mountain gate)
     * @param sourceRoofMeters         metres the cavity-lake surface sits below the mountain surface at the source
     * @param gradientMetersPerBlock   gentle water-surface descent per block of flow distance (&gt; 0)
     * @param minDropMeters            a path may not end until the land has dropped at least this far
     * @param flatSlopeMetersPerBlock  local slope (metres/block) at/under which the land reads as a flat basin
     * @param endMaxElevationMeters    a path may end only once it has descended to/below this elevation (low-plains gate)
     * @param plainsRunCells           cells of contiguous plains scanned past the rim to centre the end lake on the basin floor
     * @param emergenceFraction        final fraction (0..1) of the flow distance carved OPEN on the surface (the rest is buried)
     */
    public CaveRiverRouting(float[] elevation, int[] down, int rows, int cols, int cellSize,
                            int originX, int originZ, long seed,
                            double minSourceElevationMeters, double sourceRoofMeters,
                            double gradientMetersPerBlock, double minDropMeters,
                            double flatSlopeMetersPerBlock, double endMaxElevationMeters,
                            int plainsRunCells, double emergenceFraction) {
        if (elevation.length != rows * cols) {
            throw new IllegalArgumentException("elevation length " + elevation.length + " != " + (rows * cols));
        }
        if (down.length != rows * cols) {
            throw new IllegalArgumentException("down length " + down.length + " != " + (rows * cols));
        }
        if (gradientMetersPerBlock <= 0.0) {
            throw new IllegalArgumentException("gradientMetersPerBlock must be > 0 (water must descend)");
        }
        if (plainsRunCells < 1) {
            throw new IllegalArgumentException("plainsRunCells must be >= 1");
        }
        if (emergenceFraction < 0.0 || emergenceFraction > 1.0) {
            throw new IllegalArgumentException("emergenceFraction must be in [0, 1]");
        }
        this.elevation = elevation;
        this.down = down;
        this.rows = rows;
        this.cols = cols;
        this.cellSize = cellSize;
        this.originX = originX;
        this.originZ = originZ;
        this.seed = seed;
        this.minSourceElevationMeters = minSourceElevationMeters;
        this.sourceRoofMeters = sourceRoofMeters;
        this.gradientMetersPerBlock = gradientMetersPerBlock;
        this.minDropMeters = minDropMeters;
        this.flatSlopeMetersPerBlock = flatSlopeMetersPerBlock;
        this.endMaxElevationMeters = endMaxElevationMeters;
        this.plainsRunCells = plainsRunCells;
        this.emergenceFraction = emergenceFraction;

        int n = rows * cols;
        this.source = new boolean[n];
        this.path = new boolean[n];
        this.end = new boolean[n];
        this.endLake = new boolean[n];
        this.emergent = new boolean[n];
        this.waterMeters = new float[n];
        java.util.Arrays.fill(this.waterMeters, Float.NaN);

        detectSources();
        tracePaths();
    }

    // --- Queries (used by the provider in Phase 2 and by the offline self-test) ---

    /** @return true if cell {@code i} is a cave-river source (cavity-lake centre). */
    public boolean isSource(int i) { return source[i]; }
    /** @return true if cell {@code i} lies on a cave-river path (source..end inclusive). */
    public boolean isPathCell(int i) { return path[i]; }
    /** @return true if cell {@code i} is a cave-river end (channel terminus; excluded from the channel draw). */
    public boolean isEnd(int i) { return end[i]; }
    /** @return true if cell {@code i} is a plains end-lake centre (a low + flat terminus to carve an open lake). */
    public boolean isEndLake(int i) { return endLake[i]; }
    /** @return true if cell {@code i} is in the EMERGENT (open surface) final stretch; false where buried. */
    public boolean isEmergent(int i) { return emergent[i]; }
    /** @return the gradient water-surface elevation (metres) at path cell {@code i}, or {@code NaN} off-path. */
    public float waterMeters(int i) { return waterMeters[i]; }
    /** @return number of cave sources found in this window. */
    public int sourceCount() { return sourceCount; }

    /** Absolute coarse-cell column (X) of local cell {@code i} -- region/halo-invariant (as {@link RiverRouting#jitter}). */
    private int absCellCol(int i) { return originX / cellSize + (i % cols); }
    /** Absolute coarse-cell row (Z) of local cell {@code i} -- region/halo-invariant (as {@link RiverRouting#jitter}). */
    private int absCellRow(int i) { return originZ / cellSize + (i / cols); }

    /**
     * One candidate per absolute super-block, promoted to a source iff high enough and it has a downhill exit.
     * The candidate's absolute cell is a pure function of (super-block index, seed), so the same world block
     * yields the same candidate in every overlapping region window (seam-stable, tiling-invariant).
     */
    private void detectSources() {
        for (int i = 0; i < source.length; i++) {
            int absC = absCellCol(i);
            int absR = absCellRow(i);
            int sbC = Math.floorDiv(absC, SUPER_CELLS);
            int sbR = Math.floorDiv(absR, SUPER_CELLS);
            int candAbsC = sbC * SUPER_CELLS + SUPER_CELLS / 2
                    + (int) Math.round(jitter(sbC, sbR, 0xCA1E) * JITTER_RADIUS_CELLS);
            int candAbsR = sbR * SUPER_CELLS + SUPER_CELLS / 2
                    + (int) Math.round(jitter(sbC, sbR, 0x7A9E) * JITTER_RADIUS_CELLS);
            if (absC == candAbsC && absR == candAbsR
                    && elevation[i] >= minSourceElevationMeters
                    && down[i] >= 0) {
                source[i] = true;
                sourceCount++;
            }
        }
    }

    /**
     * From each source (ascending cell index, for order-independence) walk {@code down[]} downstream -- the same
     * oceanward steepest-descent chain the surface rivers use -- imposing a water surface that sits a depth
     * below the terrain TAPERING from {@link #sourceRoofMeters} at the spring to ~0 at the end (so it stays
     * buried under high ground and rises to daylight only near the end). The path ends at the FIRST genuinely
     * LOW cell ({@code elevation <= endMaxElevationMeters} after dropping {@code minDropMeters}), centred on the
     * lowest of the next {@link #plainsRunCells} cells and flagged {@link #isEndLake} for an open end lake -- or
     * at a sink/edge, an already-claimed cave cell, or the {@link #MAX_LENGTH_CELLS} cap. The final
     * {@link #emergenceFraction} of the flow is flagged {@link #isEmergent} (the open surface run).
     */
    private void tracePaths() {
        int[] cells = new int[MAX_LENGTH_CELLS + 1];        // scratch: this path's cells, source-first
        double[] dists = new double[MAX_LENGTH_CELLS + 1];  // cumulative flow-distance (blocks) per cell
        for (int s = 0; s < source.length; s++) {
            if (!source[s]) {
                continue;
            }
            double surf = elevation[s];
            int n = 0;
            cells[n] = s;
            dists[n] = 0.0;
            n++;
            int i = s;
            double dist = 0.0;
            int plainsIdx = -1; // index into cells[] of the first plains-qualified cell (-1 = none yet)
            while (n <= MAX_LENGTH_CELLS) {
                int d = down[i];
                if (d < 0 || path[d]) {
                    break; // drained off the grid / into a sink, or merged into a claimed path: stop at i
                }
                int ri = i / cols, ci = i % cols;
                int dr = d / cols, dc = d % cols;
                double step = (ri != dr && ci != dc) ? SQRT2 * cellSize : (double) cellSize;
                dist += step;
                cells[n] = d;
                dists[n] = dist;
                n++;
                double dropFromSource = surf - elevation[d];
                // End at the FIRST genuinely LOW cell on the oceanward down[] chain. The old gate also required
                // the cell be FLAT, which made the path march on through hills hunting for flat ground ("hitting
                // hills a lot more", user); following down[] to the nearest low point IS the "nearest path to
                // ocean" routing they asked to restore. (neighborhoodMaxSlope/flatSlopeMetersPerBlock now unused.)
                boolean low = dropFromSource >= minDropMeters
                        && elevation[d] <= endMaxElevationMeters;
                if (plainsIdx < 0) {
                    if (low) {
                        plainsIdx = n - 1;
                        if (plainsRunCells <= 1) {
                            break; // a one-cell centring window ends right at the rim
                        }
                    }
                } else if (elevation[d] > endMaxElevationMeters || (n - 1 - plainsIdx) >= plainsRunCells - 1) {
                    break; // left the low area, or scanned the whole centring window
                }
                i = d;
            }
            // Choose the end cell. A plains stop centres on the LOWEST cell of the window (the basin floor);
            // any other stop just terminates underground at the last cell walked.
            int endIdx;
            boolean plainsEnd;
            if (plainsIdx >= 0) {
                int lo = plainsIdx;
                for (int k = plainsIdx + 1; k < n; k++) {
                    if (elevation[cells[k]] < elevation[cells[lo]]) {
                        lo = k;
                    }
                }
                endIdx = lo;
                plainsEnd = true;
            } else {
                endIdx = n - 1;
                plainsEnd = false;
            }
            // Claim [0..endIdx] and impose the cave water surface: the terrain elevation minus a burial depth
            // that TAPERS from sourceRoofMeters at the spring to ~0 at the end, so the channel runs a decent
            // depth beneath the mountains and rises to daylight only as it nears the end lake (user). A
            // downstream running-min -- each cell at least gradientMetersPerBlock*step below the last -- keeps it
            // STRICTLY descending (never uphill, never a step back up) and, because the taper pins the end cell
            // to its own terrain, it cannot overshoot far below the surface and strand the channel underground
            // at the lake (the "weird near the end" the fixed gradient produced on long paths). The final
            // emergenceFraction is flagged EMERGENT (forced open) as a backstop to the roof-thins-out surfacing.
            double totalLen = dists[endIdx];
            double emergeStart = totalLen * (1.0 - emergenceFraction);
            double prevW = surf - sourceRoofMeters; // spring lake level: sourceRoofMeters below the mountain surface
            for (int k = 0; k <= endIdx; k++) {
                int c = cells[k];
                path[c] = true;
                double frac = (totalLen > 0.0) ? dists[k] / totalLen : 1.0;          // 0 at the spring, 1 at the end
                double depth = sourceRoofMeters * (1.0 - frac);                      // burial depth: roof -> 0
                double target = elevation[c] - depth;                                // follow terrain down at depth
                double step = (k > 0) ? (dists[k] - dists[k - 1]) : 0.0;
                double w = Math.min(target, prevW - gradientMetersPerBlock * step);  // cap rises -> monotone descent
                waterMeters[c] = (float) w;
                prevW = w;
                if (totalLen > 0.0 && dists[k] >= emergeStart) {
                    emergent[c] = true;
                }
            }
            int endCell = cells[endIdx];
            end[endCell] = true;
            if (plainsEnd) {
                endLake[endCell] = true;
            }
        }
    }

    /** Max per-block slope (metres/block) from cell {@code i} to any in-bounds 8-neighbour -- the local relief
     *  used to test for genuinely FLAT plains (vs a steep bench that merely dipped to a low elevation). */
    private double neighborhoodMaxSlope(int i) {
        int r = i / cols, c = i % cols;
        double e = elevation[i];
        double maxSlope = 0.0;
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                if (dr == 0 && dc == 0) {
                    continue;
                }
                int nr = r + dr, nc = c + dc;
                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                    continue;
                }
                double stepBlocks = (dr != 0 && dc != 0) ? SQRT2 * cellSize : (double) cellSize;
                double slope = Math.abs(e - elevation[nr * cols + nc]) / stepBlocks;
                if (slope > maxSlope) {
                    maxSlope = slope;
                }
            }
        }
        return maxSlope;
    }

    /**
     * Deterministic value in [-1, 1] for the given super-block, seeded by the world seed -- the same hash
     * mix {@link RiverRouting#jitter} uses, keyed off the ABSOLUTE super-block index so a source's position is
     * a pure function of (world position, seed) and never shuffles across a seam or a tiling change.
     */
    private double jitter(int sbC, int sbR, int salt) {
        long h = seed ^ (salt * 0x9E3779B97F4A7C15L);
        h ^= (long) sbR * 0xC2B2AE3D27D4EB4FL;
        h = Long.rotateLeft(h, 27);
        h ^= (long) sbC * 0x165667B19E3779F9L;
        h ^= h >>> 33;
        h *= 0xFF51AFD7ED558CCDL;
        h ^= h >>> 29;
        return ((h >>> 40) / (double) (1L << 24)) * 2.0 - 1.0;
    }
}
