package com.github.xandergos.terraindiffusionmc.world.river;

/**
 * Pure, deterministic river-routing core for Terrain Diffusion native rivers.
 *
 * <p><b>No Minecraft dependencies.</b> This class operates purely on a coarse elevation grid
 * (in metres, the same units Terrain Diffusion's heightmap pipeline produces) so it can be unit
 * tested in isolation and reused regardless of where the elevation data comes from.</p>
 *
 * <p>The region of interest is covered by a square-cell lattice. At build time we compute, once:
 * <ol>
 *   <li><b>D8 flow direction</b> — each cell drains to its steepest-downhill neighbour (of 8).</li>
 *   <li><b>Flow accumulation</b> — drainage area, by adding each cell's accumulated count to its
 *       downstream cell in order of descending elevation. Cells above a threshold are rivers.</li>
 * </ol>
 * <p>{@link #sampleColumn} then locates the nearest downhill river edge to a world column and reports
 * channel membership, a water-surface elevation that <i>monotonically descends downstream</i>
 * (so the river always flows downhill and reaches the sea), and a flow-scaled channel width.</p>
 *
 * <p>Node positions are jittered deterministically off the lattice so river polylines do not look
 * grid-aligned, while keeping the geometry piecewise-linear for cheap point-to-segment queries.</p>
 */
public final class RiverRouting {

    /** Result of a per-column river query. Elevations are in metres (pipeline units). */
    public static final class Sample {
        public final boolean inChannel;
        /** Water-surface elevation in metres (monotonically descends downstream toward the sea). */
        public final double waterSurfaceMeters;
        /** River-bed elevation in metres (waterSurface minus channel depth). */
        public final double bedMeters;
        /** Distance from the column to the nearest river centreline, in blocks. */
        public final double distanceBlocks;
        /** Channel half-width at the nearest point, in blocks. */
        public final double halfWidthBlocks;
        /** Drainage accumulation of the nearest river edge (rough flow strength). */
        public final double flowStrength;
        /** Flow-distance to the sea in blocks (drives the mouth drawdown); negative if unknown. */
        public final double oceanDistanceBlocks;

        Sample(boolean inChannel, double waterSurfaceMeters, double bedMeters,
               double distanceBlocks, double halfWidthBlocks, double flowStrength,
               double oceanDistanceBlocks) {
            this.inChannel = inChannel;
            this.waterSurfaceMeters = waterSurfaceMeters;
            this.bedMeters = bedMeters;
            this.distanceBlocks = distanceBlocks;
            this.halfWidthBlocks = halfWidthBlocks;
            this.flowStrength = flowStrength;
            this.oceanDistanceBlocks = oceanDistanceBlocks;
        }

        static final Sample NONE = new Sample(false, 0, 0, Double.MAX_VALUE, 0, 0, -1);
    }

    // 8-neighbour offsets (E, NE, N, NW, W, SW, S, SE).
    private static final int[] DX = { 1, 1, 0, -1, -1, -1, 0, 1 };
    private static final int[] DZ = { 0, -1, -1, -1, 0, 1, 1, 1 };

    /** {@link #distToOcean} sentinel: this cell's downstream path does not reach the sea in-region. */
    private static final float OCEAN_DIST_UNKNOWN = -1f;

    // --- Meander (winding centreline) ---
    /** Peak lateral swing of the centreline away from the straight node-to-node line, in blocks. */
    private static final double MEANDER_MAX_BLOCKS = 64.0;
    /**
     * Flow-distance to the sea (blocks) at/above which meander reaches FULL amplitude. It tapers
     * smoothly to straight (0) at the coast, so rivers wind most at their high headwaters and
     * straighten out as the land flattens toward the ocean mouth (user-requested gradient).
     */
    private static final double MEANDER_FULL_DIST_BLOCKS = 1200.0;
    /** Meander field wavenumbers (rad/block) at mixed orientations -> organic, non-grid-aligned winding. */
    private static final double MEANDER_K1 = 2.0 * Math.PI / 184.0;
    private static final double MEANDER_K2 = 2.0 * Math.PI / 213.0;
    private static final double MEANDER_K3 = 2.0 * Math.PI / 149.0;
    private static final double MEANDER_K4 = 2.0 * Math.PI / 167.0;

    private final int rows;
    private final int cols;
    private final int cellSize;
    private final int originX;
    private final int originZ;
    private final long seed;

    private final float[] elevation;   // metres, row-major [r*cols + c]
    private final int[] down;          // downstream cell index, or -1 (sink/ocean)
    private final float[] accum;       // drainage accumulation (cells)
    private final float[] distToOcean; // flow-distance to the sea in blocks, or OCEAN_DIST_UNKNOWN

    // Tuning.
    private final double seaLevelMeters;
    private final double riverThreshold;   // accumulation needed to count as a river
    private final double baseHalfWidth;    // blocks, smallest streams
    private final double widthPerSqrtFlow; // blocks added per sqrt(accumulation)
    private final double channelDepth;     // metres carved below the water surface
    private final double waterBelowTerrain; // metres the water sits below the node terrain

    /**
     * @param elevation     row-major elevation grid in metres ({@code rows*cols} entries)
     * @param rows          grid rows (Z), {@code cols} columns (X)
     * @param cellSize      blocks per cell
     * @param originX       world block X of node [*,0]
     * @param originZ       world block Z of node [0,*]
     * @param seaLevelMeters elevation at/below which a cell is sea (TD uses 0.0)
     * @param seed          world seed (drives deterministic node jitter)
     * @param riverThreshold drainage accumulation needed before an edge is a river
     */
    public RiverRouting(float[] elevation, int rows, int cols, int cellSize,
                        int originX, int originZ, double seaLevelMeters, long seed,
                        double riverThreshold, double baseHalfWidth, double widthPerSqrtFlow,
                        double channelDepth, double waterBelowTerrain) {
        if (elevation.length != rows * cols) {
            throw new IllegalArgumentException("elevation length " + elevation.length + " != " + (rows * cols));
        }
        this.elevation = elevation.clone(); // filled in place by fillDepressions(); don't mutate caller's array
        this.rows = rows;
        this.cols = cols;
        this.cellSize = cellSize;
        this.originX = originX;
        this.originZ = originZ;
        this.seaLevelMeters = seaLevelMeters;
        this.seed = seed;
        this.riverThreshold = riverThreshold;
        this.baseHalfWidth = baseHalfWidth;
        this.widthPerSqrtFlow = widthPerSqrtFlow;
        this.channelDepth = channelDepth;
        this.waterBelowTerrain = waterBelowTerrain;

        this.down = new int[rows * cols];
        this.accum = new float[rows * cols];
        this.distToOcean = new float[rows * cols];
        fillDepressions();
        computeFlowDirections();
        computeAccumulation();
        computeOceanDistance();
    }

    /**
     * Barnes priority-flood (+epsilon) depression filling. Raises interior pits to their lowest
     * spill level (plus a tiny outward gradient) so every land cell drains to an outlet — an ocean
     * cell or the region edge. Without this, noise-induced local minima trap rivers inland.
     */
    private void fillDepressions() {
        final double eps = 1e-3;
        boolean[] closed = new boolean[rows * cols];
        // Min-heap on spill elevation captured at push time (raw double bits in slot 0, index in 1).
        java.util.PriorityQueue<long[]> pq = new java.util.PriorityQueue<>(
                (a, b) -> Double.compare(Double.longBitsToDouble(a[0]), Double.longBitsToDouble(b[0])));
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int i = idx(r, c);
                boolean border = (r == 0 || c == 0 || r == rows - 1 || c == cols - 1);
                if (border || elevation[i] <= seaLevelMeters) {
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
                    elevation[ni] = (float) (level + eps); // gentle outward slope guarantees drainage
                }
                pq.add(new long[] { Double.doubleToRawLongBits(elevation[ni]), ni });
            }
        }
    }

    private int idx(int r, int c) {
        return r * cols + c;
    }

    private boolean inBounds(int r, int c) {
        return r >= 0 && r < rows && c >= 0 && c < cols;
    }

    /** D8: each cell points to its steepest-downhill neighbour, or -1 if it is a pit/sink. */
    private void computeFlowDirections() {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int i = idx(r, c);
                double e = elevation[i];
                int best = -1;
                double bestDrop = 0.0;
                for (int d = 0; d < 8; d++) {
                    int nr = r + DZ[d];
                    int nc = c + DX[d];
                    if (!inBounds(nr, nc)) {
                        // A downhill neighbour off the grid edge is treated as outflow toward the
                        // edge (drainage leaves the region); represented by pointing at -1 only if
                        // nothing in-bounds is lower. Edge outflow handled implicitly below.
                        continue;
                    }
                    int ni = idx(nr, nc);
                    // Diagonal steps are longer, so normalise the drop by step length.
                    double stepLen = (DX[d] != 0 && DZ[d] != 0) ? 1.4142135623730951 : 1.0;
                    double drop = (e - elevation[ni]) / stepLen;
                    if (drop > bestDrop) {
                        bestDrop = drop;
                        best = ni;
                    }
                }
                down[i] = best;
            }
        }
    }

    /** Flow accumulation: process cells high-to-low, pushing accumulated count downstream. */
    private void computeAccumulation() {
        java.util.Arrays.fill(accum, 1.0f);
        Integer[] order = new Integer[rows * cols];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        // Descending elevation so a cell is always processed before the cell it drains into.
        java.util.Arrays.sort(order, (a, b) -> Double.compare(elevation[b], elevation[a]));
        for (int k = 0; k < order.length; k++) {
            int i = order[k];
            int d = down[i];
            if (d >= 0) {
                accum[d] += accum[i];
            }
        }
    }

    /**
     * Flow-distance (in blocks) from each cell down to the sea, following the D8 network. Sea cells
     * are 0; a land cell is its downstream cell's distance plus the step length. Cells whose entire
     * downstream path leaves the region without reaching the sea stay {@link #OCEAN_DIST_UNKNOWN}
     * (no mouth drawdown there). Processed in ascending elevation so each cell's strictly-lower
     * downstream neighbour is finished first.
     */
    private void computeOceanDistance() {
        java.util.Arrays.fill(distToOcean, OCEAN_DIST_UNKNOWN);
        Integer[] order = new Integer[rows * cols];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        java.util.Arrays.sort(order, (a, b) -> Double.compare(elevation[a], elevation[b]));
        for (int k = 0; k < order.length; k++) {
            int i = order[k];
            if (elevation[i] <= seaLevelMeters) {
                distToOcean[i] = 0f; // the sea: mouth datum
                continue;
            }
            int d = down[i];
            if (d < 0) {
                continue; // drains off the grid edge above sea level: distance unknown
            }
            float dd = distToOcean[d];
            if (dd < 0f) {
                continue; // downstream never reaches the sea within this region
            }
            int ri = i / cols, rc = i % cols;
            int dr = d / cols, dc = d % cols;
            double stepLen = (ri != dr && rc != dc) ? 1.4142135623730951 : 1.0;
            distToOcean[i] = (float) (dd + stepLen * cellSize);
        }
    }

    private double nodeWorldX(int r, int c) {
        return originX + c * (double) cellSize + jitter(r, c, 0x9E37) * cellSize * 0.34;
    }

    private double nodeWorldZ(int r, int c) {
        return originZ + r * (double) cellSize + jitter(r, c, 0x85EB) * cellSize * 0.34;
    }

    /** Deterministic value in [-1, 1] from cell coords + a salt, seeded by the world seed. */
    private double jitter(int r, int c, int salt) {
        long h = seed ^ (salt * 0x9E3779B97F4A7C15L);
        h ^= (long) r * 0xC2B2AE3D27D4EB4FL;
        h = Long.rotateLeft(h, 27);
        h ^= (long) c * 0x165667B19E3779F9L;
        h ^= h >>> 33;
        h *= 0xFF51AFD7ED558CCDL;
        h ^= h >>> 29;
        return ((h >>> 40) / (double) (1L << 24)) * 2.0 - 1.0;
    }

    private boolean isRiverCell(int i) {
        return down[i] >= 0 && accum[i] >= riverThreshold && elevation[i] > seaLevelMeters;
    }

    private double halfWidthFor(double accumulation) {
        return baseHalfWidth + widthPerSqrtFlow * Math.sqrt(Math.max(0.0, accumulation));
    }

    /**
     * Query the river state at a world column.
     *
     * @return the nearest river sample; {@link Sample#inChannel} is true only if the column is
     *         within the channel half-width. Returns {@link Sample#NONE} if no river is near.
     */
    public Sample sampleColumn(double worldX, double worldZ) {
        // Approximate cell the column falls in, then search a small neighbourhood for river edges.
        int cc = (int) Math.floor((worldX - originX) / (double) cellSize);
        int cr = (int) Math.floor((worldZ - originZ) / (double) cellSize);

        Sample best = Sample.NONE;
        for (int r = cr - 2; r <= cr + 2; r++) {
            for (int c = cc - 2; c <= cc + 2; c++) {
                if (!inBounds(r, c)) {
                    continue;
                }
                int i = idx(r, c);
                if (!isRiverCell(i)) {
                    continue;
                }
                int d = down[i];
                int dr = d / cols;
                int dc = d % cols;

                double ax = nodeWorldX(r, c);
                double az = nodeWorldZ(r, c);
                double bx = nodeWorldX(dr, dc);
                double bz = nodeWorldZ(dr, dc);

                double[] proj = projectToMeanderedSegment(worldX, worldZ, ax, az, bx, bz,
                        distToOcean[i], distToOcean[d]);
                double dist = proj[0];
                double t = proj[1];

                double flow = accum[i];
                double halfWidth = halfWidthFor(flow);
                if (dist < best.distanceBlocks) {
                    double topo = lerp(elevation[i], elevation[d], t);
                    double water = topo - waterBelowTerrain;
                    double bed = water - channelDepth;
                    double di = distToOcean[i];
                    double dd = distToOcean[d];
                    double oceanDist = (di < 0f || dd < 0f) ? -1.0 : lerp(di, dd, t);
                    best = new Sample(dist <= halfWidth, water, bed, dist, halfWidth, flow, oceanDist);
                }
            }
        }
        return best;
    }

    /** @return {distance, t} where t in [0,1] is the projection parameter along segment a->b. */
    private static double[] projectToSegment(double px, double pz, double ax, double az, double bx, double bz) {
        double vx = bx - ax;
        double vz = bz - az;
        double len2 = vx * vx + vz * vz;
        double t = len2 <= 1e-9 ? 0.0 : ((px - ax) * vx + (pz - az) * vz) / len2;
        if (t < 0.0) t = 0.0;
        if (t > 1.0) t = 1.0;
        double cx = ax + t * vx;
        double cz = az + t * vz;
        double dx = px - cx;
        double dz = pz - cz;
        return new double[] { Math.sqrt(dx * dx + dz * dz), t };
    }

    private static double lerp(double a, double b, double t) {
        return a + (b - a) * t;
    }

    private static double smoothstep(double edge0, double edge1, double v) {
        if (edge1 <= edge0) {
            return v >= edge1 ? 1.0 : 0.0;
        }
        double t = (v - edge0) / (edge1 - edge0);
        if (t < 0.0) t = 0.0;
        if (t > 1.0) t = 1.0;
        return t * t * (3.0 - 2.0 * t);
    }

    /**
     * Smooth, world-continuous meander field in roughly [-1, 1]: a small sum of sines at mixed
     * orientations so the centreline snakes organically rather than grid-aligned. Because it is a
     * pure function of world position, two segments sharing a node evaluate it identically there, so
     * the meandered polyline stays continuous across nodes (no gaps between consecutive river edges).
     */
    private double meanderNoise(double x, double z) {
        double p1 = (seed & 0xFFFFL) * 0.000183;
        double p2 = ((seed >>> 16) & 0xFFFFL) * 0.000211;
        double m = 0.62 * Math.sin(x * MEANDER_K1 + z * MEANDER_K2 + p1)
                 + 0.38 * Math.sin(x * MEANDER_K3 - z * MEANDER_K4 + p2);
        if (m < -1.0) m = -1.0;
        if (m > 1.0) m = 1.0;
        return m;
    }

    /**
     * Project a column onto the MEANDERED centreline of a segment a-&gt;b. The straight node-to-node
     * line is displaced sideways by {@link #meanderNoise} (amplitude tapering to 0 near the sea via
     * the endpoints' flow-distance), subdivided into a short polyline, and the column is projected
     * onto the nearest sub-segment.
     *
     * @return {distance-in-blocks, t} where t in [0,1] is the position ALONG THE ORIGINAL straight
     *         segment, so the caller's elevation / ocean-distance lerps stay monotonic downstream
     *         (the lateral meander never changes a column's downstream elevation, only its sideways
     *         position) and the river still always flows downhill to the sea.
     */
    private double[] projectToMeanderedSegment(double px, double pz,
                                               double ax, double az, double bx, double bz,
                                               double diOcean, double ddOcean) {
        double vx = bx - ax;
        double vz = bz - az;
        double len = Math.sqrt(vx * vx + vz * vz);
        if (len <= 1e-6) {
            return projectToSegment(px, pz, ax, az, bx, bz);
        }
        double ux = vx / len, uz = vz / len; // unit along flow
        double perpx = -uz, perpz = ux;      // left-hand perpendicular
        int steps = (int) Math.round(len / 64.0);
        if (steps < 6) steps = 6;
        if (steps > 16) steps = 16;

        double bestDist = Double.MAX_VALUE;
        double bestT = 0.0;
        double prevX = 0.0, prevZ = 0.0, prevT = 0.0;
        for (int k = 0; k <= steps; k++) {
            double t = (double) k / steps;
            double cxBase = ax + vx * t;
            double czBase = az + vz * t;
            double d2s = (diOcean < 0.0 || ddOcean < 0.0)
                    ? MEANDER_FULL_DIST_BLOCKS // unknown distance-to-sea: treat as far inland -> full wind
                    : lerp(diOcean, ddOcean, t);
            double amp = MEANDER_MAX_BLOCKS * smoothstep(0.0, MEANDER_FULL_DIST_BLOCKS, d2s);
            double off = amp * meanderNoise(cxBase, czBase);
            double cx = cxBase + perpx * off;
            double cz = czBase + perpz * off;
            if (k > 0) {
                double[] sub = projectToSegment(px, pz, prevX, prevZ, cx, cz);
                if (sub[0] < bestDist) {
                    bestDist = sub[0];
                    bestT = lerp(prevT, t, sub[1]);
                }
            }
            prevX = cx;
            prevZ = cz;
            prevT = t;
        }
        return new double[] { bestDist, bestT };
    }

    // --- Introspection helpers (used by the offline self-test) ---

    public int rows() { return rows; }
    public int cols() { return cols; }
    public float accumAt(int r, int c) { return accum[idx(r, c)]; }
    public int downAt(int r, int c) { return down[idx(r, c)]; }
    public boolean riverAt(int r, int c) { return isRiverCell(idx(r, c)); }
}
