package com.github.xandergos.terraindiffusionmc.world.river;

/**
 * Pure, deterministic CONTINENTAL drainage solver for the global river tier.
 *
 * <p><b>No Minecraft dependencies.</b> Like {@link RiverRouting} this operates purely on a coarse
 * elevation grid so it can be unit-tested offline. It is much coarser-grained in PURPOSE than
 * {@link RiverRouting}: it does not carve, meander, or shape a channel -- it only answers two scalar
 * questions per coarse cell over a LARGE (super-tile) window:</p>
 * <ol>
 *   <li><b>distance-to-sea</b> (blocks) following the drainage network, or {@link #OCEAN_DIST_UNKNOWN}
 *       if even this large window found no sea downstream;</li>
 *   <li><b>flow accumulation</b> (the true upstream catchment, in cells).</li>
 * </ol>
 *
 * <p>The per-region {@link RiverRouting} routes only a ~72-cell window, so a river whose sea (or whose
 * full catchment) lies further away gets {@code oceanDistance < 0} (perches/ends inland) or fades below
 * the river threshold at a region seam. This tier is built over a MUCH wider window from the cheap
 * synthetic elevation field (the conditioning the coarse model refines -- see
 * {@code GlobalDrainageProvider}), so {@link RiverRouting} can MERGE these globals in to ramp a river to
 * the real coast and keep it detected across seams, without changing any local channel geometry.</p>
 *
 * <p><b>Routing is on the raw elevation field directly</b> (the synthetic {@code elev_sqrt}). Distance and
 * accumulation only need a monotone height for ordering, and {@code elev_sqrt} is a monotone transform of
 * elevation, so the drainage topology is identical to routing on metres -- and sea level is simply
 * {@code elev <= seaLevel} (= 0 for {@code elev_sqrt}). Distances come from cell-step counts times
 * {@code cellSize}.</p>
 *
 * <p><b>World-anchored / deterministic:</b> queries are by ABSOLUTE coarse-cell index, and the synthetic
 * field is a pure function of (cell, seed), so two overlapping super-tiles return identical values for any
 * shared cell -- seam-consistent regardless of which thread/tile built first.</p>
 */
public final class GlobalDrainage {

    // 8-neighbour offsets (E, NE, N, NW, W, SW, S, SE) -- same convention as RiverRouting.
    private static final int[] DX = { 1, 1, 0, -1, -1, -1, 0, 1 };
    private static final int[] DZ = { 0, -1, -1, -1, 0, 1, 1, 1 };

    /** {@link #oceanDistanceBlocks} sentinel: no sea reached downstream within this super-tile + halo. */
    public static final float OCEAN_DIST_UNKNOWN = -1f;

    private final int rows;
    private final int cols;
    private final int cellSize;     // blocks per coarse cell
    private final int originCellX;  // absolute coarse-cell column (X) of local cell [*,0]
    private final int originCellZ;  // absolute coarse-cell row (Z) of local cell [0,*]
    private final double seaLevel;  // elevation at/below which a cell is sea (0 for elev_sqrt)

    private final float[] elevation;   // filled in place, row-major [r*cols + c]
    private final int[] down;          // steepest-descent downstream cell index, or -1 (sea / pour point)
    private final float[] accum;       // drainage accumulation (cells)
    private final float[] distToOcean; // flow-distance to the sea in blocks, or OCEAN_DIST_UNKNOWN

    /**
     * @param elevation   row-major elevation grid ({@code rows*cols} entries); routed on directly (elev_sqrt)
     * @param rows        grid rows (Z); {@code cols} columns (X)
     * @param cellSize    blocks per coarse cell
     * @param originCellX absolute coarse-cell column (X) of cell [*,0]
     * @param originCellZ absolute coarse-cell row (Z) of cell [0,*]
     * @param seaLevel    elevation at/below which a cell is sea (0.0 for the synthetic elev_sqrt field)
     */
    public GlobalDrainage(float[] elevation, int rows, int cols, int cellSize,
                          int originCellX, int originCellZ, double seaLevel) {
        if (elevation.length != rows * cols) {
            throw new IllegalArgumentException("elevation length " + elevation.length + " != " + (rows * cols));
        }
        this.elevation = elevation.clone(); // filled in place; don't mutate the caller's array
        this.rows = rows;
        this.cols = cols;
        this.cellSize = cellSize;
        this.originCellX = originCellX;
        this.originCellZ = originCellZ;
        this.seaLevel = seaLevel;
        this.down = new int[rows * cols];
        this.accum = new float[rows * cols];
        this.distToOcean = new float[rows * cols];
        fillDepressions();
        computeDown();
        computeAccumulation();
        computeOceanDistance();
    }

    private int idx(int r, int c) { return r * cols + c; }

    private boolean inBounds(int r, int c) { return r >= 0 && r < rows && c >= 0 && c < cols; }

    /**
     * Barnes priority-flood (+epsilon): seed every border cell and every sea cell as an outlet, then raise
     * interior pits to their lowest spill level (plus a tiny outward gradient) so every cell drains to an
     * outlet. Identical in shape to {@link RiverRouting#fillDepressions()}; the wide window means almost
     * every land cell can drain to a real sea cell rather than a window border.
     */
    private void fillDepressions() {
        final double eps = 1e-4;
        boolean[] closed = new boolean[rows * cols];
        java.util.PriorityQueue<long[]> pq = new java.util.PriorityQueue<>(
                (a, b) -> Double.compare(Double.longBitsToDouble(a[0]), Double.longBitsToDouble(b[0])));
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int i = idx(r, c);
                boolean border = (r == 0 || c == 0 || r == rows - 1 || c == cols - 1);
                if (border || elevation[i] <= seaLevel) {
                    closed[i] = true;
                    pq.add(new long[] { Double.doubleToRawLongBits(elevation[i]), i });
                }
            }
        }
        while (!pq.isEmpty()) {
            long[] top = pq.poll();
            double level = Double.longBitsToDouble(top[0]);
            int i = (int) top[1];
            int r = i / cols, c = i % cols;
            for (int d = 0; d < 8; d++) {
                int nr = r + DZ[d], nc = c + DX[d];
                if (!inBounds(nr, nc)) continue;
                int ni = idx(nr, nc);
                if (closed[ni]) continue;
                closed[ni] = true;
                if (elevation[ni] <= level) {
                    elevation[ni] = (float) (level + eps);
                }
                pq.add(new long[] { Double.doubleToRawLongBits(elevation[ni]), ni });
            }
        }
    }

    /**
     * Steepest-descent {@code down[]} on the filled elevation: each land cell drains to the strictly-lower
     * neighbour with the greatest gradient. Sea cells and border pour points get {@code down=-1} (outlets).
     * Steepest descent (not cost routing) is enough here -- we only need a valid drainage topology for
     * distance + accumulation, not a hill-avoiding carved path (that stays {@link RiverRouting}'s job).
     */
    private void computeDown() {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int i = idx(r, c);
                if (elevation[i] <= seaLevel) {
                    down[i] = -1; // the sea: a free outlet
                    continue;
                }
                double e = elevation[i];
                int best = -1;
                double bestDrop = 0.0;
                for (int d = 0; d < 8; d++) {
                    int nr = r + DZ[d], nc = c + DX[d];
                    if (!inBounds(nr, nc)) continue;
                    int ni = idx(nr, nc);
                    if (elevation[ni] >= e) continue; // strictly downhill only
                    double stepLen = (DX[d] != 0 && DZ[d] != 0) ? 1.4142135623730951 : 1.0;
                    double drop = (e - elevation[ni]) / stepLen;
                    if (best < 0 || drop > bestDrop) {
                        bestDrop = drop;
                        best = ni;
                    }
                }
                down[i] = best; // -1 if no strictly-lower neighbour (a border pour point)
            }
        }
    }

    /** Flow accumulation: process cells high-to-low, pushing accumulated count downstream. */
    private void computeAccumulation() {
        java.util.Arrays.fill(accum, 1.0f);
        Integer[] order = orderByElevation(false); // descending
        for (int k = 0; k < order.length; k++) {
            int i = order[k];
            int d = down[i];
            if (d >= 0) {
                accum[d] += accum[i];
            }
        }
    }

    /**
     * Flow-distance (blocks) from each cell down to the sea. Sea cells are 0; a land cell is its downstream
     * cell's distance plus the step length. Cells whose downstream path leaves this window without reaching
     * a sea cell stay {@link #OCEAN_DIST_UNKNOWN}. Processed ascending so each cell's lower downstream
     * neighbour is finished first.
     */
    private void computeOceanDistance() {
        java.util.Arrays.fill(distToOcean, OCEAN_DIST_UNKNOWN);
        Integer[] order = orderByElevation(true); // ascending
        for (int k = 0; k < order.length; k++) {
            int i = order[k];
            if (elevation[i] <= seaLevel) {
                distToOcean[i] = 0f; // the sea: mouth datum
                continue;
            }
            int d = down[i];
            if (d < 0) continue; // drains off the window edge above sea level: distance unknown
            float dd = distToOcean[d];
            if (dd < 0f) continue; // downstream never reaches the sea within this window
            int ri = i / cols, ci = i % cols, dr = d / cols, dc = d % cols;
            double stepLen = (ri != dr && ci != dc) ? 1.4142135623730951 : 1.0;
            distToOcean[i] = (float) (dd + stepLen * cellSize);
        }
    }

    private Integer[] orderByElevation(boolean ascending) {
        Integer[] order = new Integer[rows * cols];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        if (ascending) {
            java.util.Arrays.sort(order, (a, b) -> Float.compare(elevation[a], elevation[b]));
        } else {
            java.util.Arrays.sort(order, (a, b) -> Float.compare(elevation[b], elevation[a]));
        }
        return order;
    }

    // --- Queries (ABSOLUTE coarse-cell indices: absCellX = column X = cj, absCellZ = row Z = ci) ---

    /** Flow-distance to the sea in blocks at an absolute coarse cell, or {@link #OCEAN_DIST_UNKNOWN}. */
    public float oceanDistanceBlocks(int absCellX, int absCellZ) {
        int c = absCellX - originCellX, r = absCellZ - originCellZ;
        if (!inBounds(r, c)) return OCEAN_DIST_UNKNOWN;
        return distToOcean[idx(r, c)];
    }

    /** True (continental) drainage accumulation in cells at an absolute coarse cell; 0 if out of window. */
    public float accumulation(int absCellX, int absCellZ) {
        int c = absCellX - originCellX, r = absCellZ - originCellZ;
        if (!inBounds(r, c)) return 0f;
        return accum[idx(r, c)];
    }

    /** Whether this super-tile's grid contains the given absolute coarse cell. */
    public boolean ownsCell(int absCellX, int absCellZ) {
        int c = absCellX - originCellX, r = absCellZ - originCellZ;
        return inBounds(r, c);
    }

    // --- Introspection (offline self-test only) ---
    public int rows() { return rows; }
    public int cols() { return cols; }
    public float elevationAt(int r, int c) { return elevation[idx(r, c)]; }
    public int downAt(int r, int c) { return down[idx(r, c)]; }
    public float accumAt(int r, int c) { return accum[idx(r, c)]; }
    public float distToOceanAt(int r, int c) { return distToOcean[idx(r, c)]; }
}
