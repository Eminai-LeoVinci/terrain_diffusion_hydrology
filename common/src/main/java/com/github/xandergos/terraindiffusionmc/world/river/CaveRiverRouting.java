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
 *   <li><b>Gradient-dive water surface</b> -- {@link #waterMeters} per path cell: the source's cavity-lake
 *       level ({@code surface - sourceRoofMeters}) minus {@code gradientMetersPerBlock * flowDistance}. It
 *       descends STRICTLY and gently, so where the mountain surface falls faster than the gradient the roof
 *       thins to a cave mouth, and where it falls slower the channel burrows deeper -- the "natural gradient
 *       dive" the user chose. The provider's existing bore/dome carve reads the resulting roof height and
 *       roofs or daylights each column accordingly.</li>
 *   <li><b>Ends</b> -- {@link #isEnd}: the cell where a path stops because the land has dropped at least
 *       {@code minDropMeters} below the source AND flattened (local slope &le; {@code flatSlopeMetersPerBlock}),
 *       i.e. a lower flat basin -- the open end lake. Also stops at a sink/edge, the {@link #MAX_LENGTH_CELLS}
 *       cap, or where it would merge into an already-claimed cave path (the lower-indexed source wins, keeping
 *       the result order-independent and deterministic).</li>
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

    private final boolean[] source;   // source (cavity-lake centre) cells
    private final boolean[] path;     // all cells on a cave-river path (source..end inclusive)
    private final boolean[] end;      // end (open end-lake) cells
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
     */
    public CaveRiverRouting(float[] elevation, int[] down, int rows, int cols, int cellSize,
                            int originX, int originZ, long seed,
                            double minSourceElevationMeters, double sourceRoofMeters,
                            double gradientMetersPerBlock, double minDropMeters,
                            double flatSlopeMetersPerBlock) {
        if (elevation.length != rows * cols) {
            throw new IllegalArgumentException("elevation length " + elevation.length + " != " + (rows * cols));
        }
        if (down.length != rows * cols) {
            throw new IllegalArgumentException("down length " + down.length + " != " + (rows * cols));
        }
        if (gradientMetersPerBlock <= 0.0) {
            throw new IllegalArgumentException("gradientMetersPerBlock must be > 0 (water must descend)");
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

        int n = rows * cols;
        this.source = new boolean[n];
        this.path = new boolean[n];
        this.end = new boolean[n];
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
    /** @return true if cell {@code i} is a cave-river end (open end-lake centre). */
    public boolean isEnd(int i) { return end[i]; }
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
     * From each source (ascending cell index, for order-independence), walk {@code down[]} and impose the
     * gradient water surface, stopping at the first lower-flat basin / a sink / the length cap / an
     * already-claimed cave cell.
     */
    private void tracePaths() {
        for (int s = 0; s < source.length; s++) {
            if (!source[s]) {
                continue;
            }
            double surf = elevation[s];
            double w0 = surf - sourceRoofMeters;
            int i = s;
            path[i] = true;
            waterMeters[i] = (float) w0;
            double dist = 0.0;
            int steps = 0;
            while (true) {
                int d = down[i];
                if (d < 0) {
                    end[i] = true; // drained off the grid edge / into a sink: end here
                    break;
                }
                if (path[d]) {
                    end[i] = true; // joined an already-claimed cave path: the lower-indexed source owns it
                    break;
                }
                int ri = i / cols, ci = i % cols;
                int dr = d / cols, dc = d % cols;
                double step = (ri != dr && ci != dc) ? SQRT2 * cellSize : (double) cellSize;
                dist += step;
                steps++;
                double wd = w0 - gradientMetersPerBlock * dist;
                double dropFromSource = surf - elevation[d];
                double localSlope = Math.abs(elevation[i] - elevation[d]) / step;
                boolean lowerFlat = dropFromSource >= minDropMeters && localSlope <= flatSlopeMetersPerBlock;
                path[d] = true;
                waterMeters[d] = (float) wd;
                if (lowerFlat || steps >= MAX_LENGTH_CELLS) {
                    end[d] = true; // reached the lower flat basin (open end lake) or the hard length cap
                    break;
                }
                i = d;
            }
        }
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
