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
        /** World X of the nearest point ON the river centreline (lets the caller sample the centreline's
         *  own terrain -- e.g. to decide whether the CHANNEL, not just this column, runs under a mountain). */
        public final double nearestX;
        /** World Z of the nearest point ON the river centreline. */
        public final double nearestZ;
        /** Unit DOWNSTREAM flow direction at the nearest centreline point ({@code 0,0} if none). Lets the
         *  caller probe the channel UP/DOWNSTREAM -- e.g. to find a true cave MOUTH (where the roof opens to
         *  the sky) rather than a thin-roof stretch mid-corridor. */
        public final double tangentX;
        public final double tangentZ;
        /** Monotone fine valley-floor block Y at the nearest centreline point ({@link #UNKNOWN_FLOOR_Y} if
         *  no fine data). The provider seats the water surface on this so it follows the ground without
         *  terracing across the width or rising downstream. */
        public final int fineFloorY;
        /** True iff this is a CAVE column in the EMERGENT (open surface) final stretch of its path -- the
         *  provider carves it open like a surface river instead of boring a roof. Always false for surface
         *  samples and for buried cave columns. */
        public final boolean caveEmergent;

        Sample(boolean inChannel, double waterSurfaceMeters, double bedMeters,
               double distanceBlocks, double halfWidthBlocks, double flowStrength,
               double oceanDistanceBlocks, double nearestX, double nearestZ,
               double tangentX, double tangentZ, int fineFloorY, boolean caveEmergent) {
            this.inChannel = inChannel;
            this.waterSurfaceMeters = waterSurfaceMeters;
            this.bedMeters = bedMeters;
            this.distanceBlocks = distanceBlocks;
            this.halfWidthBlocks = halfWidthBlocks;
            this.flowStrength = flowStrength;
            this.oceanDistanceBlocks = oceanDistanceBlocks;
            this.nearestX = nearestX;
            this.nearestZ = nearestZ;
            this.tangentX = tangentX;
            this.tangentZ = tangentZ;
            this.fineFloorY = fineFloorY;
            this.caveEmergent = caveEmergent;
        }

        static final Sample NONE = new Sample(false, 0, 0, Double.MAX_VALUE, 0, 0, -1, 0, 0, 0, 0, UNKNOWN_FLOOR_Y, false);
    }

    // 8-neighbour offsets (E, NE, N, NW, W, SW, S, SE).
    private static final int[] DX = { 1, 1, 0, -1, -1, -1, 0, 1 };
    private static final int[] DZ = { 0, -1, -1, -1, 0, 1, 1, 1 };

    /** {@link #distToOcean} sentinel: this cell's downstream path does not reach the sea in-region. */
    private static final float OCEAN_DIST_UNKNOWN = -1f;

    // --- Meander (winding centreline) ---
    /**
     * Peak lateral swing of the centreline away from the straight node-to-node line, in blocks. The
     * displacement is now applied once per NODE (not per sub-step) and the curve is a smooth Hermite
     * through those displaced nodes, so this is a long, gentle swing rather than a high-frequency wiggle.
     */
    private static final double MEANDER_MAX_BLOCKS = 80.0;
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
    /**
     * Catmull-Rom tangent scale for the smooth centreline (1.0 = classic Catmull-Rom). Lower softens
     * curvature and any overshoot; higher exaggerates the snake. The centreline is a cubic Hermite
     * through the meander-displaced nodes, so a smaller node spacing already means smooth, low-frequency
     * curves rather than the old per-segment wiggle.
     */
    private static final double CURVE_TENSION = 1.0;
    /** Sub-segments one node-to-node edge's smooth centreline is tessellated into for point projection. */
    private static final int SPLINE_STEPS = 24;

    // --- Valley-seeking (route the centreline AROUND tall terrain, not through it) ---
    /**
     * Per-NODE lateral pull (along the flow normal) toward the nearby fine valley floor, applied before the
     * meander+spline so the WHOLE channel shifts as one smooth curve (the reverted 32/n proved a per-COLUMN
     * snap shears the centreline apart). Pulling nodes into valleys lowers the centreline roof, so the
     * cave-bore gate fires far less and rivers stop boring vertical-walled tunnels through hills that had a
     * valley right beside them. Gated by relief so flats are untouched. Capped below half a cell so a node
     * can never hop into the next valley (keeps seams stable). Knobs: raise the pull with
     * MAX_NODE_SHIFT_BLOCKS / SHIFT_SEARCH_K up or RELIEF_GATE_BLOCKS down; tame kinks with SHIFT_DAMP /
     * MAX_NODE_SHIFT_BLOCKS down or MEANDER_VALLEY_SUPPRESS up.
     */
    private static final double MAX_NODE_SHIFT_BLOCKS = 180.0;   // < cellSize/2 (~256 @ scale 2): never hop a valley
    private static final int    SHIFT_SEARCH_K = 6;              // lateral probes per side
    private static final double SHIFT_STEP_BLOCKS = 28.0;        // K*step = 168 <= MAX_NODE_SHIFT_BLOCKS
    private static final double SHIFT_PROBE_SPAN_BLOCKS = 110.0; // cheap relief-gate probe offset
    private static final double RELIEF_GATE_BLOCKS = 8.0;        // min side-drop below the node floor to bother searching
    private static final double RELIEF_FULL_BLOCKS = 40.0;       // side-drop at which the pull reaches full strength
    private static final double MEANDER_VALLEY_SUPPRESS = 0.7;   // how much meander fades where the valley pull dominates
    private static final double SHIFT_DAMP = 0.85;               // <1: pull toward the valley, not all the way (coherence)
    /** {@link #nodeShiftCenti} "not yet computed" sentinel. */
    private static final int SHIFT_NOT_COMPUTED = Integer.MIN_VALUE;

    // --- Edge-interior valley-seek (bend the centreline around a hill sitting BETWEEN two nodes) ---
    /**
     * The per-node shift (above) only moves the ~512-block node points; the centreline between them is a
     * blind Hermite arc that never sees mid-edge terrain, so a hill sitting BETWEEN two valley-seated nodes
     * still gets bored head-on (a vertical-walled tunnel). These interior STATIONS run the same valley-seek
     * at points along each edge and bend the curve toward the lower ground via an additive lateral bump, so
     * the channel weaves around the hill and the cave-bore gate stops firing. The bump vanishes in value AND
     * slope at the edge ends ({@link #edgeBumpWeight}), so the endpoint Hermite -- hence node C1 -- is
     * untouched: a node kink (which reverted the per-column 32/n attempt) is impossible by construction.
     * Knobs: more/finer weaving with EDGE_INTERIOR_STATIONS up or EDGE_MID_DAMP up; tame with them down.
     */
    private static final int    EDGE_INTERIOR_STATIONS    = 2;     // stations per edge (at t = j/(M+1)); M
    private static final double MAX_EDGE_MID_SHIFT_BLOCKS  = 110.0; // per-station cap; worst-case co-add 2x < cell/2
    private static final double EDGE_MID_DAMP              = 0.75;  // extra damp on interior stations vs nodes
    /** {@link #edgeMidShiftCenti} "not yet computed" sentinel. */
    private static final int EDGE_MID_NOT_COMPUTED = Integer.MIN_VALUE;

    // --- Cost-weighted routing (pick the best DOWNHILL path to the sea: low + smooth, around hills) ---
    /**
     * Routing replaces pure steepest-descent: among each cell's STRICTLY-LOWER neighbours, pick the one
     * minimizing a cost-to-ocean potential that penalizes high ground ({@link #W_ELEV}) and rough/hilly
     * ground ({@link #W_RELIEF}), with a small per-step length weight ({@link #W_LEN}) so longer, more
     * serpentine valley routes are cheap (user: "move around the hills... might make rivers longer and
     * that's okay"). {@code down[]} stays strictly downhill, so accumulation / ocean-distance / the monotone
     * water surface / the valley-seek are preserved bit-for-bit -- only WHICH downhill neighbour is chosen
     * changes. Costs are in BLOCKS (elevation/relief metres -> blocks via {@link #blocksPerMeter}), so the
     * weights are independent of the model's metres-per-block resolution. Knobs: stronger hill-avoidance /
     * bigger detours with W_RELIEF / W_ELEV up or W_LEN down; straighter rivers with W_LEN up.
     */
    private static final double W_LEN    = 0.15; // per-step base length weight (cheap: longer/serpentine OK)
    private static final double W_ELEV   = 4.0;  // cost per block of altitude above sea (prefer low ground)
    private static final double W_RELIEF = 20.0; // cost per block of local relief (prefer smooth; strongest hill signal)

    // --- Fine-floor profile (monotone, terrain-following water surface) ---
    /**
     * Provider-injected probe of the real (smoothed fine) ground block Y at a world position. Lets the
     * water surface sit ON the fine valley floor instead of the over-predicting coarse map, while
     * RiverRouting stays MC-free. Used to build a MONOTONE per-node floor (see {@link #monoFloorY(int)})
     * sampled at the centreline -- replacing the old per-column clamp that made the water terrace sideways
     * and climb back uphill out of every hollow.
     */
    public interface FineFloorSampler {
        /** Smoothed fine ground block Y at a world position, or {@link #UNKNOWN_FLOOR_Y} if unavailable. */
        int sampleFloorY(double worldX, double worldZ);
    }
    /** Sampler "no data" value: the provider keeps the coarse profile (falls back to its per-column clamp). */
    public static final int UNKNOWN_FLOOR_Y = Integer.MIN_VALUE + 1;
    /** Lazy-cache "not yet computed" sentinel (distinct from {@link #UNKNOWN_FLOOR_Y}). */
    private static final int FLOOR_NOT_COMPUTED = Integer.MIN_VALUE;
    /**
     * Provider-injected GLOBAL drainage tier (continental, world-anchored): per absolute-coarse-cell queries
     * derived from the cheap synthetic elevation field over a WIDE window. Used to supply a true distance-to-sea
     * for a river whose sea falls OUTSIDE this region's ~72-cell window, so its mouth ramps to the real coast
     * instead of perching/ending inland. Indices are ABSOLUTE coarse cells: {@code absCellX} = column (X) = cj,
     * {@code absCellZ} = row (Z) = ci. Null until {@link #setGlobalDrainageSampler} is called -> then behaviour
     * is exactly today's.
     *
     * <p><b>Detection is purely per-region (local {@code accum[]}).</b> A prior revision also maxed the local
     * accumulation with the {@code accumulation} query to keep a trunk detected across a seam, but the synthetic
     * tier's drainage TOPOLOGY does not line up with the locally-routed {@code down[]} channels: it lit scattered
     * cells along the synthetic trunks (which fragment into short stubs when drawn along the local network)
     * without continuing the real river to the coast. That coupling was reverted; only the smooth scalar
     * {@code oceanDistanceBlocks} (the mouth-ramp datum, see {@code mergedOceanDist}) is wired in.</p>
     */
    public interface GlobalDrainageSampler {
        /** Flow-distance to the sea in blocks at an absolute coarse cell, or {@code <0} if no sea found globally. */
        double oceanDistanceBlocks(int absCellX, int absCellZ);
        /**
         * True (continental) drainage accumulation in cells at an absolute coarse cell. <b>Currently unused by the
         * router</b> -- the detection coupling was reverted (see the interface note); kept for the offline
         * self-test and a possible future topology-consistent use.
         */
        double accumulation(int absCellX, int absCellZ);
    }
    /**
     * How many nodes downstream the monotone fold looks to guarantee the floor descends. Bounds the fine
     * look-ahead (each step ~one cell), so a cold query forces at most ~this many fine tiles ahead. The
     * floor is exactly monotone within the window; across a window edge it can step up by at most one
     * cell's terrain change -- i.e. only every ~WINDOW*cellSize blocks (kilometres, imperceptible in view).
     * Lower to cut the look-ahead / perf cost; raise for longer-range monotonicity.
     */
    private static final int MONO_WINDOW_NODES = 4;
    /**
     * Floor rise per node-step upstream (blocks) folded into the monotone max. 0 = a pure running-max:
     * flat reaches stay FLAT (no spurious lift -- the monotone COARSE envelope already provides global
     * descent), and the floor only rises to fill behind a genuine downstream sill (a pool). Raise above 0
     * only to force a guaranteed minimum downstream slope -- but note each block here lifts a flat reach by
     * WINDOW blocks, re-introducing a perch, so keep it 0 unless still water visibly fails to read as a river.
     */
    private static final int MONO_PER_STEP_RISE = 0;

    private final int rows;
    private final int cols;
    private final int cellSize;
    private final int originX;
    private final int originZ;
    private final long seed;

    private final float[] elevation;   // metres, row-major [r*cols + c]
    private final int[] down;          // downstream cell index, or -1 (sink/ocean)
    private final int[] up;            // primary upstream cell index (max-accum inflow), or -1
    private final float[] accum;       // drainage accumulation (cells)
    private final float[] distToOcean; // flow-distance to the sea in blocks, or OCEAN_DIST_UNKNOWN
    private final boolean[] riverPruned; // true = raw river cell dropped by the minimum-length network prune

    // Tuning.
    private final double seaLevelMeters;
    private final double riverThreshold;   // accumulation needed to count as a river
    private final int minRiverLengthCells; // drop river networks shorter than this many cells (0/1 = off)
    private final double baseHalfWidth;    // blocks, smallest streams
    private final double widthPerSqrtFlow; // blocks added per sqrt(accumulation)
    private final double channelDepth;     // metres carved below the water surface
    private final double waterBelowTerrain; // metres the water sits below the node terrain
    /** Rivers only exist at/below this coarse elevation (metres) -- the medium-altitude "start" band: a
     *  river descending from a peak turns ON once it drops below this contour, so it starts at medium
     *  altitude and slithers down (user). Set by the provider from a target block-Y. */
    private final double maxSourceElevationMeters;
    /** Blocks per coarse metre (= 1/resolution); converts elevation/relief to block units for the routing
     *  cost so the cost weights are independent of the model's metres-per-block resolution. */
    private final double blocksPerMeter;

    /** Injected fine-ground sampler (null until set by the provider); see {@link FineFloorSampler}. */
    private volatile FineFloorSampler fineFloorSampler;
    /** Injected global drainage tier (null until set); see {@link GlobalDrainageSampler}. When present it
     *  feeds ONLY {@link #mergedOceanDist} (the mouth ramp); river DETECTION/width always use the per-region
     *  {@code accum[]}. Null => the per-region distToOcean is used unchanged (exactly today's behaviour). */
    private volatile GlobalDrainageSampler globalDrainage;
    /** CAVE rivers planner (null until {@link #setupCaveRivers} is called by the provider). High-mountain
     *  springs that dive on a gentle gradient under the terrain; see {@link CaveRiverRouting} and
     *  {@link #sampleCaveColumn}. Null => no cave rivers (exactly the surface-only behaviour). */
    private volatile CaveRiverRouting caveRivers;
    /** Lazy per-node raw fine floor (block Y), {@link #FLOOR_NOT_COMPUTED} until probed. Benign data race:
     *  a recompute yields the identical deterministic value and the heightmap fetch is itself cached/deduped. */
    private final int[] rawFloorY;
    /** Lazy per-node MONOTONE fine floor (block Y) -- the windowed-descending fold of {@link #rawFloorY}. */
    private final int[] monoFloorY;
    /** Lazy per-node lateral valley shift in 1/100 block (along the left flow normal), {@link #SHIFT_NOT_COMPUTED}
     *  until computed. Benign data race: a recompute yields the identical deterministic value. */
    private final int[] nodeShiftCenti;
    /** Lazy per-edge-interior-station lateral shift in 1/100 block, {@link #EDGE_MID_NOT_COMPUTED} until computed.
     *  Sized {@code rows*cols*EDGE_INTERIOR_STATIONS}; keyed {@code i*EDGE_INTERIOR_STATIONS + (j-1)} where the
     *  edge is identified by its SOURCE node {@code i} (valid since every call site uses {@code d == down[i]}).
     *  Benign data race: a recompute yields the identical deterministic value. */
    private final int[] edgeMidShiftCenti;
    /** Lazy merged distance-to-sea (blocks): the per-region {@link #distToOcean} where it reaches the sea
     *  in-window, else (in-window flow-distance to the pour cell) + the global tier's distance there.
     *  {@code NaN} = not yet computed; otherwise {@code >=0} known or {@code <0} unknown. Benign data race. */
    private final float[] mergedOceanDist;

    /**
     * @param elevation     row-major elevation grid in metres ({@code rows*cols} entries)
     * @param rows          grid rows (Z), {@code cols} columns (X)
     * @param cellSize      blocks per cell
     * @param originX       world block X of node [*,0]
     * @param originZ       world block Z of node [0,*]
     * @param seaLevelMeters elevation at/below which a cell is sea (TD uses 0.0)
     * @param seed          world seed (drives deterministic node jitter)
     * @param riverThreshold drainage accumulation needed before an edge is a river
     * @param maxSourceElevationMeters rivers only exist at/below this coarse elevation (medium-altitude start band)
     * @param blocksPerMeter blocks per coarse metre (1/resolution); scales the routing cost into block units
     * @param minRiverLengthCells drop river networks whose longest source-&gt;mouth chain is shorter than this
     *        many cells (0 or 1 = no pruning); culls single-cell coastal stubs. MUST be &lt;= the provider's
     *        halo width to stay seam-consistent (see {@link #computeMinLengthPrune()}).
     */
    /** Back-compatible constructor (no minimum-length prune); delegates with {@code minRiverLengthCells = 0}. */
    public RiverRouting(float[] elevation, int rows, int cols, int cellSize,
                        int originX, int originZ, double seaLevelMeters, long seed,
                        double riverThreshold, double baseHalfWidth, double widthPerSqrtFlow,
                        double channelDepth, double waterBelowTerrain,
                        double maxSourceElevationMeters, double blocksPerMeter) {
        this(elevation, rows, cols, cellSize, originX, originZ, seaLevelMeters, seed,
             riverThreshold, baseHalfWidth, widthPerSqrtFlow, channelDepth, waterBelowTerrain,
             maxSourceElevationMeters, blocksPerMeter, 0);
    }

    /**
     * Canonical constructor.
     * @param minRiverLengthCells minimum river-network length in cells (see the back-compat overload's note)
     */
    public RiverRouting(float[] elevation, int rows, int cols, int cellSize,
                        int originX, int originZ, double seaLevelMeters, long seed,
                        double riverThreshold, double baseHalfWidth, double widthPerSqrtFlow,
                        double channelDepth, double waterBelowTerrain,
                        double maxSourceElevationMeters, double blocksPerMeter,
                        int minRiverLengthCells) {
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
        this.maxSourceElevationMeters = maxSourceElevationMeters;
        this.blocksPerMeter = blocksPerMeter;
        this.minRiverLengthCells = minRiverLengthCells;

        this.down = new int[rows * cols];
        this.up = new int[rows * cols];
        this.accum = new float[rows * cols];
        this.distToOcean = new float[rows * cols];
        this.riverPruned = new boolean[rows * cols];
        this.rawFloorY = new int[rows * cols];
        this.monoFloorY = new int[rows * cols];
        this.nodeShiftCenti = new int[rows * cols];
        this.edgeMidShiftCenti = new int[rows * cols * EDGE_INTERIOR_STATIONS];
        this.mergedOceanDist = new float[rows * cols];
        java.util.Arrays.fill(this.rawFloorY, FLOOR_NOT_COMPUTED);
        java.util.Arrays.fill(this.monoFloorY, FLOOR_NOT_COMPUTED);
        java.util.Arrays.fill(this.nodeShiftCenti, SHIFT_NOT_COMPUTED);
        java.util.Arrays.fill(this.edgeMidShiftCenti, EDGE_MID_NOT_COMPUTED);
        java.util.Arrays.fill(this.mergedOceanDist, Float.NaN);
        fillDepressions();
        computeCostRouting();
        computeAccumulation();
        computeUpstream();
        computeOceanDistance();
        computeMinLengthPrune(); // pure river-mask post-filter: drop networks shorter than minRiverLengthCells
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

    /**
     * Cost-weighted DOWNHILL routing: replaces pure steepest-descent so rivers take the best path to the
     * sea -- staying low and on smooth ground, bending AROUND hills rather than plunging over them (user:
     * "generate the best path to finding the ocean while avoiding hitting high altitude and hills, move
     * around the hills... might make rivers longer and that's okay").
     *
     * <p>For every cell, {@code down[i]} points to the STRICTLY-LOWER in-bounds neighbour that minimizes a
     * cost-to-ocean potential {@code cost[i] = min over lower b of (cost[b] + stepCost(i,b))}. Because cells
     * are processed in ASCENDING elevation, every strictly-lower neighbour's cost is already final when a
     * cell is handled, so one pass computes the exact min-cost downhill route (the strictly-downhill edges
     * form a DAG -- no iterative relaxation needed). Outlets (cost 0): sea cells and border "pour points" (a
     * cell with no lower in-bounds neighbour -- exactly today's {@code down=-1} edge-outflow case). The step
     * cost penalizes high + rough ground (see the W_* constants), so among the post-fill downhill options the
     * river prefers low, smooth valley corridors and skirts ridges.</p>
     *
     * <p><b>Invariant:</b> {@code down[i]} is always strictly downhill, so accumulation, ocean-distance, the
     * monotone water surface and the centreline valley-seek are all preserved exactly -- only the CHOICE of
     * downhill neighbour changes from "steepest" to "lowest-cost".</p>
     */
    private void computeCostRouting() {
        // Coarse local relief (max |delta-elevation| to the 8 neighbours), metres -- a cheap roughness proxy:
        // ~0 on plains / valley floors (depression-fill flattens basins), large on hill flanks and ridges.
        float[] relief = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int i = idx(r, c);
                double e = elevation[i];
                double mx = 0.0;
                for (int d = 0; d < 8; d++) {
                    int nr = r + DZ[d], nc = c + DX[d];
                    if (!inBounds(nr, nc)) continue;
                    double diff = Math.abs(e - elevation[idx(nr, nc)]);
                    if (diff > mx) mx = diff;
                }
                relief[i] = (float) mx;
            }
        }

        double[] cost = new double[rows * cols];
        java.util.Arrays.fill(cost, Double.POSITIVE_INFINITY);
        Integer[] order = new Integer[rows * cols];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        // Ascending elevation: a cell's strictly-lower neighbours are all finalized before it is processed.
        java.util.Arrays.sort(order, (a, b) -> Double.compare(elevation[a], elevation[b]));
        for (int k = 0; k < order.length; k++) {
            int i = order[k];
            if (elevation[i] <= seaLevelMeters) {
                cost[i] = 0.0; // the sea: a free outlet
                down[i] = -1;
                continue;
            }
            int r = i / cols, c = i % cols;
            double e = elevation[i];
            int best = -1;
            double bestCost = Double.POSITIVE_INFINITY;
            for (int d = 0; d < 8; d++) {
                int nr = r + DZ[d], nc = c + DX[d];
                if (!inBounds(nr, nc)) continue;
                int ni = idx(nr, nc);
                if (elevation[ni] >= e) continue;             // strictly downhill only -> keeps the DAG + descent invariant
                double cb = cost[ni];
                if (cb == Double.POSITIVE_INFINITY) continue; // neighbour reaches no outlet (cannot happen post-fill; guard)
                double stepLen = (DX[d] != 0 && DZ[d] != 0) ? 1.4142135623730951 : 1.0;
                double total = cb + stepCost(stepLen, ni, relief);
                if (total < bestCost) {
                    bestCost = total;
                    best = ni;
                }
            }
            if (best < 0) {
                // No strictly-lower in-bounds neighbour: a border pour point (drains off-grid). It IS an
                // outlet -- identical to today's steepest-descent down=-1 -- so give it cost 0 and let uphill
                // cells route to it, preserving cross-region rivers that exit the region edge (continue in
                // the neighbouring region via the halo overlap).
                down[i] = -1;
                cost[i] = 0.0;
            } else {
                down[i] = best;
                cost[i] = bestCost;
            }
        }
    }

    /**
     * Routing step cost into a strictly-lower neighbour {@code b}, in BLOCKS: a small base length plus
     * penalties for {@code b}'s altitude above the sea and its local relief. Converting metres -> blocks via
     * {@link #blocksPerMeter} keeps the W_* weights independent of the model's metres-per-block resolution.
     */
    private double stepCost(double stepLen, int b, float[] relief) {
        double elevBlocks   = Math.max(0.0, elevation[b] - seaLevelMeters) * blocksPerMeter;
        double reliefBlocks = relief[b] * blocksPerMeter;
        return W_LEN * stepLen * cellSize
             + W_ELEV * elevBlocks
             + W_RELIEF * reliefBlocks;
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
     * Pick, for every cell, the single inflow neighbour with the greatest drainage as its "upstream"
     * node. This gives each river node a stable up/down pair, so the smooth centreline
     * ({@link #projectToSplineEdge}) can use a CONSISTENT per-node tangent and stay C1-continuous — the
     * curve flows through each node with matching position and slope from both sides, instead of the old
     * per-segment meander that kinked (and visibly overlapped/under-shot) at every node.
     */
    private void computeUpstream() {
        java.util.Arrays.fill(up, -1);
        for (int i = 0; i < down.length; i++) {
            int d = down[i];
            if (d < 0) continue;
            if (up[d] < 0 || accum[i] > accum[up[d]]) {
                up[d] = i;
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

    /**
     * Minimum-river-length prune: drop entire river NETWORKS whose longest source-&gt;mouth chain is shorter
     * than {@link #minRiverLengthCells} cells. Lets the provider lower {@link #riverThreshold} for a denser
     * inland network WITHOUT also littering the map with 1-2 cell stubs -- a lone river cell whose only edge
     * dives into the sea renders as a ~chunk-long nub (user: "a lot of single dot river highlights ... no more
     * than a chunk in length ... make rivers have a minimum length").
     *
     * <p>Two linear passes over the RAW river cells ({@link #rawRiverCell}), keyed off the already-computed
     * strictly-downhill {@code down[]} and the monotone {@code accum[]} (accum strictly increases along every
     * flow edge -- {@code down} adds the source cell's flow plus its own count -- so it is a valid topological
     * order, with no ties on an edge):</p>
     * <ol>
     *   <li><b>Upstream chain length</b> -- ascending accum (a cell's contributors, which carry less flow, are
     *       final first): {@code chain[i]} = longest run of river cells from a source down to {@code i}.</li>
     *   <li><b>Network length broadcast</b> -- descending accum (the mouth -- the most-downstream, highest-
     *       accum river cell -- first): every cell inherits its mouth's chain length, i.e. the network's
     *       longest stem. Prune a cell iff that stem is shorter than {@code minRiverLengthCells}.</li>
     * </ol>
     *
     * <p><b>Pure mask:</b> writes only {@link #riverPruned}; {@code down}/{@code accum}/ocean-distance and the
     * centreline geometry are untouched, so routing stays bit-identical and deterministic.</p>
     *
     * <p><b>Seam safety:</b> each region prunes over its OWN padded window, but the decision for any cell a
     * region owns as an INNER cell is correct as long as {@code minRiverLengthCells} does not exceed the
     * provider's halo width: an inner cell carries at least that many cells of routing context in every
     * direction, so a network that truly reaches the minimum is always seen as long enough by the region that
     * owns it. (A larger minimum could clip a long river near a seam and make it flicker between regions.)</p>
     */
    private void computeMinLengthPrune() {
        if (minRiverLengthCells <= 1) {
            return; // 1 is the floor (every network is at least its own 1 cell): nothing to prune
        }
        int n = rows * cols;
        int[] chain = new int[n]; // longest upstream river-cell run ending at i; 0 == not a (raw) river cell
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
            if (rawRiverCell(i)) {
                chain[i] = 1; // a river cell is at minimum a 1-cell chain (itself)
            }
        }
        // Ascending accum: every flow edge i->down[i] has accum[i] < accum[down[i]], so a cell's upstream
        // contributors are always finalized before the cell they drain into.
        java.util.Arrays.sort(order, (a, b) -> Float.compare(accum[a], accum[b]));
        for (int k = 0; k < n; k++) {
            int i = order[k];
            if (chain[i] == 0) continue; // not a river
            int d = down[i];
            if (d >= 0 && chain[d] != 0 && chain[i] + 1 > chain[d]) {
                chain[d] = chain[i] + 1; // extend the chain into the downstream river cell
            }
        }
        // Descending accum: the mouth (highest accum in its network) is handled before its upstream cells, so
        // each cell inherits the whole network's stem length from the cell it drains into.
        int[] netLen = new int[n];
        for (int k = n - 1; k >= 0; k--) {
            int i = order[k];
            if (chain[i] == 0) continue; // not a river
            int d = down[i];
            netLen[i] = (d >= 0 && chain[d] != 0) ? netLen[d] : chain[i]; // inherit downstream, else be the mouth
        }
        for (int i = 0; i < n; i++) {
            if (chain[i] != 0 && netLen[i] < minRiverLengthCells) {
                riverPruned[i] = true;
            }
        }
    }

    private double nodeWorldX(int r, int c) {
        return originX + c * (double) cellSize + jitter(r, c, 0x9E37) * cellSize * 0.34;
    }

    private double nodeWorldZ(int r, int c) {
        return originZ + r * (double) cellSize + jitter(r, c, 0x85EB) * cellSize * 0.34;
    }

    /**
     * Deterministic value in [-1, 1] for the node at grid cell {@code (r, c)}, seeded by the world seed.
     *
     * <p><b>Continental routing (Phase 2b) — world-anchored.</b> The jitter is keyed on the cell's
     * ABSOLUTE world coordinates, not the grid-local {@code (r, c)}. A region's grid origin moves with
     * the region index and the halo, so the SAME world cell used to land at a DIFFERENT {@code (r, c)} in
     * two overlapping regions and therefore got a DIFFERENT jitter on each side of a seam — the river
     * centreline resumed at a sub-cell offset across region boundaries (the documented "river resumes a
     * chunk over" artefact), and any change to {@code REGION_CELLS}/{@code HALO_CELLS} reshuffled every
     * node in the world. Because {@code originX}/{@code originZ} are exact multiples of {@code cellSize}
     * (a whole number of cells), {@code origin/cellSize} recovers the cell's absolute index; keying the
     * hash off that makes node positions a pure function of (world cell, seed). Overlapping regions now
     * agree exactly, seams line up, and the region/halo tiling is free to change without moving rivers.</p>
     */
    private double jitter(int r, int c, int salt) {
        long ac = (long) (originX / cellSize) + c; // absolute cell column (X), region/halo-invariant
        long ar = (long) (originZ / cellSize) + r; // absolute cell row (Z)
        long h = seed ^ (salt * 0x9E3779B97F4A7C15L);
        h ^= ar * 0xC2B2AE3D27D4EB4FL;
        h = Long.rotateLeft(h, 27);
        h ^= ac * 0x165667B19E3779F9L;
        h ^= h >>> 33;
        h *= 0xFF51AFD7ED558CCDL;
        h ^= h >>> 29;
        return ((h >>> 40) / (double) (1L << 24)) * 2.0 - 1.0;
    }

    /**
     * RAW river predicate (drainage + altitude band), BEFORE the minimum-length prune.
     *
     * <p>Source-altitude clip: rivers only exist at/below the medium-altitude band, so one descending from a
     * peak turns ON only once it drops below maxSourceElevationMeters (it "starts" at medium altitude and
     * slithers down). Accumulation is still computed globally, so the river that appears already carries its
     * full upstream drainage -> realistic width. A pure elevation threshold -> deterministic + seam-safe.</p>
     */
    private boolean rawRiverCell(int i) {
        return down[i] >= 0 && accum[i] >= riverThreshold
                && elevation[i] > seaLevelMeters
                && elevation[i] <= maxSourceElevationMeters;
    }

    /** River predicate used everywhere: a raw river cell that survived the minimum-length network prune. */
    private boolean isRiverCell(int i) {
        return rawRiverCell(i) && !riverPruned[i];
    }

    private double halfWidthFor(double accumulation) {
        return baseHalfWidth + widthPerSqrtFlow * Math.sqrt(Math.max(0.0, accumulation));
    }

    /** Absolute coarse-cell column (X) of local cell {@code i} -- region/halo-invariant (as {@link #jitter}). */
    private int absCellCol(int i) { return originX / cellSize + (i % cols); }
    /** Absolute coarse-cell row (Z) of local cell {@code i} -- region/halo-invariant (as {@link #jitter}). */
    private int absCellRow(int i) { return originZ / cellSize + (i / cols); }

    /**
     * Distance-to-sea in blocks for cell {@code i}, MERGED with the global tier. If the per-region routing
     * already reaches the sea in-window ({@code distToOcean[i] >= 0}) that exact value is kept. Otherwise the
     * flow chain is walked down to the in-window pour cell {@code p} ({@code down<0}) and the result is
     * (flow-distance {@code i->p}) + the global tier's distance at {@code p}. This is monotone-descending
     * downstream by construction: every cell on the chain shares the same global datum at {@code p}, plus its
     * own (decreasing) in-window distance to {@code p}. Returns {@code <0} if the global tier also found no
     * sea. Lazy + cached (mirrors {@link #monoFloorY}) so it reads the sampler injected AFTER construction.
     */
    private double mergedOceanDist(int i) {
        GlobalDrainageSampler g = globalDrainage;
        if (g == null) return distToOcean[i];
        float cached = mergedOceanDist[i];
        if (!Float.isNaN(cached)) return cached;
        double result;
        if (distToOcean[i] >= 0f) {
            result = distToOcean[i]; // per-region routing already reaches the sea here
        } else {
            double acc = 0.0;
            int cur = i;
            while (true) {
                int d = down[cur];
                if (d < 0) { // in-window pour cell: hand off to the global tier here
                    double gd = g.oceanDistanceBlocks(absCellCol(cur), absCellRow(cur));
                    result = (gd < 0.0) ? -1.0 : acc + gd;
                    break;
                }
                int rc = cur / cols, cc = cur % cols, dr = d / cols, dc = d % cols;
                double stepLen = (rc != dr && cc != dc) ? 1.4142135623730951 : 1.0;
                acc += stepLen * cellSize;
                cur = d;
            }
        }
        mergedOceanDist[i] = (float) result; // benign race: identical deterministic value
        return result;
    }

    /** Inject the fine-ground sampler (provider-side). Call once after construction, before queries. */
    public void setFineFloorSampler(FineFloorSampler sampler) {
        this.fineFloorSampler = sampler;
    }

    /** Inject the global drainage tier (provider-side). Call once after construction, before queries. */
    public void setGlobalDrainageSampler(GlobalDrainageSampler sampler) {
        this.globalDrainage = sampler;
    }

    /**
     * Build the CAVE-river network (provider-side). Call once after construction: the elevation grid is
     * depression-filled and {@code down[]} is computed in the constructor, so the planner sees the final
     * routing. Params are in pipeline metres (the provider converts its block-Y knobs via the resolution).
     */
    public void setupCaveRivers(double minSourceElevationMeters, double sourceRoofMeters,
                                double gradientMetersPerBlock, double minDropMeters,
                                double flatSlopeMetersPerBlock, double endMaxElevationMeters,
                                int plainsRunCells, double emergenceFraction) {
        this.caveRivers = new CaveRiverRouting(elevation, down, rows, cols, cellSize, originX, originZ, seed,
                minSourceElevationMeters, sourceRoofMeters, gradientMetersPerBlock, minDropMeters,
                flatSlopeMetersPerBlock, endMaxElevationMeters, plainsRunCells, emergenceFraction);
    }

    /** Lazy, cached raw fine floor (block Y) at node n's base world position; UNKNOWN if no sampler/data. */
    private int rawFloorY(int n) {
        int cached = rawFloorY[n];
        if (cached != FLOOR_NOT_COMPUTED) {
            return cached;
        }
        FineFloorSampler s = fineFloorSampler;
        int v;
        if (s == null) {
            v = UNKNOWN_FLOOR_Y;
        } else {
            double[] p = new double[2];
            dispNode(n, p); // sample at the REAL (valley-shifted + meandered) centreline point so the water
            v = s.sampleFloorY(p[0], p[1]); // seats on the valley the channel now follows, not the base node
        }
        rawFloorY[n] = v; // atomic int write; benign race (identical deterministic value, fetch is deduped)
        return v;
    }

    /**
     * Lazy, cached MONOTONE fine floor (block Y) at node n: the windowed-descending fold
     * {@code max over j in [0, MONO_WINDOW_NODES] of rawFloorY(d_j) + j*MONO_PER_STEP_RISE} down the flow
     * chain (d_0 = n). Guarantees the floor never sits below a point further downstream within the window,
     * so the water surface seated on it cannot flow uphill (and pools where the floor dips behind a sill).
     * Returns UNKNOWN if any probed node lacks fine data, so the provider keeps the coarse profile there.
     */
    private int monoFloorY(int n) {
        int cached = monoFloorY[n];
        if (cached != FLOOR_NOT_COMPUTED) {
            return cached;
        }
        int best = Integer.MIN_VALUE;
        int cur = n;
        for (int j = 0; j <= MONO_WINDOW_NODES; j++) {
            int raw = rawFloorY(cur);
            if (raw == UNKNOWN_FLOOR_Y) {
                monoFloorY[n] = UNKNOWN_FLOOR_Y;
                return UNKNOWN_FLOOR_Y;
            }
            int lifted = raw + j * MONO_PER_STEP_RISE;
            if (lifted > best) {
                best = lifted;
            }
            int d = down[cur];
            if (d < 0 || !isRiverCell(d)) {
                break; // reached the sea / region edge / a non-river sink
            }
            cur = d;
        }
        monoFloorY[n] = best; // atomic int write; benign race
        return best;
    }

    /**
     * Lazy, cached LATERAL valley shift (blocks, signed along the left-hand flow normal) that pulls node
     * {@code n} off a ridge toward the nearest fine valley floor, so the splined centreline routes AROUND
     * tall terrain instead of boring through it. Returns 0 (no shift) on flats / when no sampler is set, so
     * plains rivers wind via the meander exactly as before.
     */
    private double nodeShift(int n) {
        int cached = nodeShiftCenti[n];
        if (cached != SHIFT_NOT_COMPUTED) {
            return cached / 100.0;
        }
        int v = computeNodeShiftCenti(n);
        nodeShiftCenti[n] = v; // atomic int write; benign race -> identical deterministic value
        return v / 100.0;
    }

    /**
     * Lazy/cached lateral valley shift (blocks, signed along {@code (nx,nz)}) for interior station {@code j}
     * of edge {@code i -> d}. The base point + normal are passed in (computed by {@link #edgeStation} from the
     * edge's already-resolved endpoints) so this NEVER calls {@link #dispNode}/{@link #projectToSplineEdge} ->
     * no recursion. Cached only when {@code d == down[i]} (the edge's true identity); a non-canonical {@code d}
     * computes fresh rather than aliasing another edge's slot.
     */
    private double edgeMidShift(int i, int d, int j, double bx, double bz, double nx, double nz) {
        boolean cacheable = (d == down[i]);
        int slot = i * EDGE_INTERIOR_STATIONS + (j - 1);
        if (cacheable) {
            int cached = edgeMidShiftCenti[slot];
            if (cached != EDGE_MID_NOT_COMPUTED) {
                return cached / 100.0;
            }
        }
        int v = valleySeekCenti(bx, bz, nx, nz, MAX_EDGE_MID_SHIFT_BLOCKS, EDGE_MID_DAMP);
        if (cacheable) {
            edgeMidShiftCenti[slot] = v; // atomic int write; benign race -> identical deterministic value
        }
        return v / 100.0;
    }

    /**
     * Compute node {@code n}'s lateral valley shift in 1/100 block. A pure function of (world cell, fine
     * terrain, seed) -> deterministic and seam-consistent (the same world node yields the same shift in any
     * region). MUST NOT call {@link #dispNode} (which calls back here via {@link #tangentAt} -> recursion);
     * the flow normal is taken from BASE node positions directly, keeping the dependency graph a DAG. A
     * cheap 2-probe relief gate returns 0 on flats before the full search runs.
     */
    private int computeNodeShiftCenti(int n) {
        FineFloorSampler s = fineFloorSampler;
        if (s == null) {
            return 0; // no fine data -> pure coarse path (today's behaviour)
        }
        int r = n / cols, c = n % cols;
        double bx = nodeWorldX(r, c);
        double bz = nodeWorldZ(r, c);
        // Left-hand flow normal from BASE up/down positions -- same convention as dispNode, computed here
        // WITHOUT dispNode to avoid recursion.
        int d = down[n];
        int u = up[n];
        double dnx, dnz, upx, upz;
        if (d >= 0) { dnx = nodeWorldX(d / cols, d % cols); dnz = nodeWorldZ(d / cols, d % cols); }
        else { dnx = bx; dnz = bz; }
        if (u >= 0) { upx = nodeWorldX(u / cols, u % cols); upz = nodeWorldZ(u / cols, u % cols); }
        else { upx = 2.0 * bx - dnx; upz = 2.0 * bz - dnz; }
        double tx = dnx - upx, tz = dnz - upz;
        double tl = Math.sqrt(tx * tx + tz * tz);
        if (tl <= 1e-9) {
            return 0; // isolated node: no flow direction -> no normal to shift along
        }
        double nx = -tz / tl, nz = tx / tl; // left-hand normal (matches dispNode)
        return valleySeekCenti(bx, bz, nx, nz, MAX_NODE_SHIFT_BLOCKS, 1.0);
    }

    /**
     * Core valley-seek shared by the per-node ({@link #computeNodeShiftCenti}) and per-edge-interior
     * ({@link #edgeMidShift}) paths: given a base world point and a UNIT lateral normal {@code (nx,nz)},
     * return the lateral shift in 1/100 block (signed along the normal) toward the lowest nearby fine floor.
     * A cheap 2-probe relief gate returns 0 on flats first; the raw move is clamped to {@code maxShiftBlocks}
     * then scaled by the relief ramp, {@link #SHIFT_DAMP}, and {@code extraDamp} (1.0 for nodes; &lt;1 to tame
     * interior stations). Pure: touches only the injected {@link FineFloorSampler} + {@link #smoothstep}, so it
     * never re-enters {@link #dispNode}/{@link #tangentAt}/{@link #projectToSplineEdge} -> the call graph is a DAG.
     */
    private int valleySeekCenti(double bx, double bz, double nx, double nz,
                                double maxShiftBlocks, double extraDamp) {
        FineFloorSampler s = fineFloorSampler;
        if (s == null) {
            return 0;
        }
        int f0 = s.sampleFloorY(bx, bz);
        if (f0 == UNKNOWN_FLOOR_Y) {
            return 0; // no fine ground here -> keep the coarse path
        }
        // Relief gate: only run the full search where a side is meaningfully lower than the base floor.
        int fL = s.sampleFloorY(bx + nx * SHIFT_PROBE_SPAN_BLOCKS, bz + nz * SHIFT_PROBE_SPAN_BLOCKS);
        int fR = s.sampleFloorY(bx - nx * SHIFT_PROBE_SPAN_BLOCKS, bz - nz * SHIFT_PROBE_SPAN_BLOCKS);
        int sideMin = f0;
        if (fL != UNKNOWN_FLOOR_Y && fL < sideMin) sideMin = fL;
        if (fR != UNKNOWN_FLOOR_Y && fR < sideMin) sideMin = fR;
        if (f0 - sideMin < RELIEF_GATE_BLOCKS) {
            return 0; // flat / already in the valley -> no shift (meander handles winding)
        }
        // Valley search: the lateral offset (along the normal) whose fine floor is lowest; prefer smaller moves.
        int bestK = 0;
        int bestFloor = f0;
        for (int k = -SHIFT_SEARCH_K; k <= SHIFT_SEARCH_K; k++) {
            if (k == 0) continue;
            double off = k * SHIFT_STEP_BLOCKS;
            int fk = s.sampleFloorY(bx + nx * off, bz + nz * off);
            if (fk == UNKNOWN_FLOOR_Y) continue;
            if (fk < bestFloor || (fk == bestFloor && Math.abs(k) < Math.abs(bestK))) {
                bestFloor = fk;
                bestK = k;
            }
        }
        if (bestK == 0) {
            return 0; // already sits at the local valley floor
        }
        double shift = bestK * SHIFT_STEP_BLOCKS;
        if (shift > maxShiftBlocks) shift = maxShiftBlocks;
        if (shift < -maxShiftBlocks) shift = -maxShiftBlocks;
        double relief01 = smoothstep(0.0, RELIEF_FULL_BLOCKS, f0 - bestFloor);
        shift *= relief01 * SHIFT_DAMP * extraDamp; // damp for coherence: lean toward the valley, don't snap onto it
        return (int) Math.round(shift * 100.0);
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

                double[] proj = projectToSplineEdge(worldX, worldZ, i, d);
                double dist = proj[0];
                double t = proj[1];

                double flow = accum[i];
                double halfWidth = halfWidthFor(flow);
                if (dist < best.distanceBlocks) {
                    double topo = lerp(elevation[i], elevation[d], t);
                    double water = topo - waterBelowTerrain;
                    double bed = water - channelDepth;
                    double di = mergedOceanDist(i);
                    double dd = mergedOceanDist(d);
                    double oceanDist = (di < 0.0 || dd < 0.0) ? -1.0 : lerp(di, dd, t);
                    // Monotone fine valley floor at the nearest centreline point: lerp the per-node monotone
                    // floor along this edge. UNKNOWN if either endpoint lacks fine data (provider falls back).
                    int fi = monoFloorY(i);
                    int fd = monoFloorY(d);
                    int floorY = (fi == UNKNOWN_FLOOR_Y || fd == UNKNOWN_FLOOR_Y)
                            ? UNKNOWN_FLOOR_Y
                            : (int) Math.round(lerp(fi, fd, t));
                    best = new Sample(dist <= halfWidth, water, bed, dist, halfWidth, flow, oceanDist,
                            proj[2], proj[3], proj[4], proj[5], floorY, false); // surface river: never "emergent"
                }
            }
        }
        return best;
    }

    /**
     * Per-column query for the CAVE-river network (mirrors {@link #sampleColumn} but over
     * {@link CaveRiverRouting} paths). The water surface is the cave's TAPERING profile (a depth below the
     * terrain shrinking to ~0 at the end), {@code oceanDistanceBlocks} is forced negative (a cave river is
     * inland -- no mouth ramp or flare), and {@code fineFloorY} is the MONOTONE centreline floor: the provider
     * seats the cave water just under it so it never floats, flat across the channel width (NOT the per-column
     * grade, which terraced the water sideways). Returns {@link Sample#NONE} when no cave edge is near (or cave
     * rivers are not set up).
     */
    public Sample sampleCaveColumn(double worldX, double worldZ) {
        CaveRiverRouting caves = caveRivers;
        if (caves == null) {
            return Sample.NONE;
        }
        int cc = (int) Math.floor((worldX - originX) / (double) cellSize);
        int cr = (int) Math.floor((worldZ - originZ) / (double) cellSize);
        Sample best = Sample.NONE;
        for (int r = cr - 2; r <= cr + 2; r++) {
            for (int c = cc - 2; c <= cc + 2; c++) {
                if (!inBounds(r, c)) {
                    continue;
                }
                int i = idx(r, c);
                // A drawable cave edge i->down[i]: i is a path cell that is NOT the end (the end is the lake,
                // shaped in a later round), and its downstream is also a path cell (so both water values exist).
                if (!caves.isPathCell(i) || caves.isEnd(i)) {
                    continue;
                }
                int d = down[i];
                if (d < 0 || !caves.isPathCell(d)) {
                    continue;
                }
                double[] proj = projectToSplineEdge(worldX, worldZ, i, d);
                double dist = proj[0];
                double t = proj[1];
                double flow = riverThreshold; // nominal cave-river width (spring-fed; accum is ~0 at a high source)
                double halfWidth = halfWidthFor(flow);
                if (dist < best.distanceBlocks) {
                    double water = lerp(caves.waterMeters(i), caves.waterMeters(d), t); // tapering water surface
                    double bed = water - channelDepth;
                    // Monotone centreline floor (same lerp as sampleColumn): the provider seats the cave water
                    // just UNDER it so it never floats above the ground, FLAT across the channel width -- the fix
                    // for the sideways-terraced "water against the stream". min(taper, floor) only ever lowers
                    // the water (monotone) and leaves it deep + buried wherever the floor is high (under hills).
                    int fi = monoFloorY(i);
                    int fd = monoFloorY(d);
                    int floorY = (fi == UNKNOWN_FLOOR_Y || fd == UNKNOWN_FLOOR_Y)
                            ? UNKNOWN_FLOOR_Y
                            : (int) Math.round(lerp(fi, fd, t));
                    best = new Sample(dist <= halfWidth, water, bed, dist, halfWidth, flow,
                            -1.0,                      // inland: no ocean ramp / mouth flare
                            proj[2], proj[3], proj[4], proj[5],
                            floorY,                    // seat the cave water just under the centreline floor
                            caves.isEmergent(i));      // open surface run near the end -> carve open, not bored
                }
            }
        }
        return best;
    }

    /** Result of {@link #sampleCaveSource}: the nearest cave spring's distance + its lake-surface level. */
    public static final class CaveSource {
        /** Horizontal distance (blocks) from the queried column to the lake centre (the displaced source node). */
        public final double distanceBlocks;
        /** The source lake's still-water surface, in metres (= the source cell's gradient water = surface - roof). */
        public final double lakeSurfaceMeters;
        /** Perpendicular distance (blocks) from the queried column to the source's OUTFLOW centreline -- the SAME
         *  spline edge source->down[source] the channel carve ({@link #sampleCaveColumn}) projects onto. A large
         *  value when the source has no drawable downstream edge. The cavity carve breaches the lake rim into a
         *  draining spillway within a narrow band of this centreline, so the lake connects to its channel. */
        public final double outflowPerpBlocks;
        public CaveSource(double distanceBlocks, double lakeSurfaceMeters, double outflowPerpBlocks) {
            this.distanceBlocks = distanceBlocks;
            this.lakeSurfaceMeters = lakeSurfaceMeters;
            this.outflowPerpBlocks = outflowPerpBlocks;
        }
    }

    /**
     * Nearest cave SOURCE (spring) whose centre lies within {@code maxRadiusBlocks} of this column, for the
     * domed source-cavity (starting-lake) carve -- or {@code null} if none. The centre is the DISPLACED source
     * node, i.e. the very point {@link #sampleCaveColumn}'s spline edge flows out of, so the lake and its
     * outflow channel line up. Scans the same +/-2 cell window as {@link #sampleCaveColumn}: at any world scale
     * a coarse cell spans hundreds of blocks, so a cavity (tens of blocks) always falls inside that reach.
     * Returns {@code null} when cave rivers are not set up for this region.
     */
    public CaveSource sampleCaveSource(double worldX, double worldZ, double maxRadiusBlocks) {
        CaveRiverRouting caves = caveRivers;
        if (caves == null) {
            return null;
        }
        int cc = (int) Math.floor((worldX - originX) / (double) cellSize);
        int cr = (int) Math.floor((worldZ - originZ) / (double) cellSize);
        double bestDist = maxRadiusBlocks;
        int bestSrc = -1;
        double[] out = new double[2];
        for (int r = cr - 2; r <= cr + 2; r++) {
            for (int c = cc - 2; c <= cc + 2; c++) {
                if (!inBounds(r, c)) {
                    continue;
                }
                int i = idx(r, c);
                if (!caves.isSource(i)) {
                    continue;
                }
                dispNode(i, out); // displaced (meandered) source-node world position -- matches the channel start
                double dx = worldX - out[0];
                double dz = worldZ - out[1];
                double dist = Math.sqrt(dx * dx + dz * dz);
                if (dist < bestDist) {
                    bestDist = dist;
                    bestSrc = i;
                }
            }
        }
        if (bestSrc < 0) {
            return null;
        }
        double bestWater = caves.waterMeters(bestSrc);
        if (Double.isNaN(bestWater)) {
            return null;
        }
        // Perpendicular distance to the source's OUTFLOW centreline -- the SAME spline edge source->down[source]
        // the channel carve projects onto -- so the rim breach lands exactly on the channel it drains into. A
        // large value when the source has no drawable downstream edge (no breach => the bowl stays sealed).
        double outflowPerp = Double.MAX_VALUE;
        int dn = down[bestSrc];
        if (dn >= 0 && caves.isPathCell(dn)) {
            outflowPerp = projectToSplineEdge(worldX, worldZ, bestSrc, dn)[0];
        }
        return new CaveSource(bestDist, bestWater, outflowPerp);
    }

    /** Result of {@link #sampleCaveEnd}: the nearest cave END-LAKE centre's distance + its still-water level. */
    public static final class CaveEnd {
        /** Horizontal distance (blocks) from the queried column to the end-lake centre (the displaced end node). */
        public final double distanceBlocks;
        /** The end lake's still-water surface, in metres (the path's gradient water at the end cell). */
        public final double lakeSurfaceMeters;
        public CaveEnd(double distanceBlocks, double lakeSurfaceMeters) {
            this.distanceBlocks = distanceBlocks;
            this.lakeSurfaceMeters = lakeSurfaceMeters;
        }
    }

    /**
     * Nearest cave END-LAKE (the open plains lake a cave river spills into) whose centre lies within
     * {@code maxRadiusBlocks} of this column, for the {@code carveEndLake} pass -- or {@code null} if none. The
     * centre is the DISPLACED end node, matching the channel that flows into it. Scans the same +/-2 cell window
     * as {@link #sampleCaveColumn}. Returns {@code null} when cave rivers are not set up for this region.
     */
    public CaveEnd sampleCaveEnd(double worldX, double worldZ, double maxRadiusBlocks) {
        CaveRiverRouting caves = caveRivers;
        if (caves == null) {
            return null;
        }
        int cc = (int) Math.floor((worldX - originX) / (double) cellSize);
        int cr = (int) Math.floor((worldZ - originZ) / (double) cellSize);
        double bestDist = maxRadiusBlocks;
        int bestEnd = -1;
        double[] out = new double[2];
        for (int r = cr - 2; r <= cr + 2; r++) {
            for (int c = cc - 2; c <= cc + 2; c++) {
                if (!inBounds(r, c)) {
                    continue;
                }
                int i = idx(r, c);
                if (!caves.isEndLake(i)) {
                    continue;
                }
                dispNode(i, out); // displaced (meandered) end-node world position -- matches the channel terminus
                double dx = worldX - out[0];
                double dz = worldZ - out[1];
                double dist = Math.sqrt(dx * dx + dz * dz);
                if (dist < bestDist) {
                    bestDist = dist;
                    bestEnd = i;
                }
            }
        }
        if (bestEnd < 0) {
            return null;
        }
        double water = caves.waterMeters(bestEnd);
        if (Double.isNaN(water)) {
            return null;
        }
        return new CaveEnd(bestDist, water);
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
     * World position of node {@code n}, displaced sideways by the meander field. The displacement is
     * perpendicular to the node's flow direction (from its up-node to its down-node) and tapers to 0
     * near the sea (via the node's flow-distance), so rivers wind most at their high headwaters and
     * straighten toward the coast. Because the result is a pure function of the grid + seed, two edges
     * sharing this node evaluate it identically — the centreline never splits or overlaps at a node.
     */
    private void dispNode(int n, double[] out) {
        int r = n / cols, c = n % cols;
        double bx = nodeWorldX(r, c);
        double bz = nodeWorldZ(r, c);
        int d = down[n];
        int u = up[n];
        double dnx, dnz, upx, upz;
        if (d >= 0) { dnx = nodeWorldX(d / cols, d % cols); dnz = nodeWorldZ(d / cols, d % cols); }
        else { dnx = bx; dnz = bz; }
        if (u >= 0) { upx = nodeWorldX(u / cols, u % cols); upz = nodeWorldZ(u / cols, u % cols); }
        else { upx = 2.0 * bx - dnx; upz = 2.0 * bz - dnz; } // reflect a missing source so the end still has a direction
        double tx = dnx - upx, tz = dnz - upz;
        double tl = Math.sqrt(tx * tx + tz * tz);
        if (tl > 1e-9) {
            double nx = -tz / tl, nz = tx / tl; // left-hand normal to the flow direction
            double d2s = (distToOcean[n] < 0f) ? MEANDER_FULL_DIST_BLOCKS : distToOcean[n];
            double amp = MEANDER_MAX_BLOCKS * smoothstep(0.0, MEANDER_FULL_DIST_BLOCKS, d2s);
            // Valley-seek: pull the node toward the nearby valley floor, and fade the meander where that
            // pull dominates so winding doesn't shove the channel back into the hillside. Both act along the
            // SAME normal -> one lateral DOF per node, so the spline can't gain a second axis to kink on.
            double valley = nodeShift(n);
            double meanderFrac = 1.0 - MEANDER_VALLEY_SUPPRESS
                    * Math.min(1.0, Math.abs(valley) / MAX_NODE_SHIFT_BLOCKS);
            double off = valley + amp * meanderFrac * meanderNoise(bx, bz);
            out[0] = bx + nx * off;
            out[1] = bz + nz * off;
        } else {
            out[0] = bx;
            out[1] = bz;
        }
    }

    /**
     * Per-node Catmull-Rom tangent over the DISPLACED nodes: {@code 0.5 * tension * (disp(down) -
     * disp(up))}. Computed from the node's fixed up/down pair, so a node shared by two edges yields the
     * SAME tangent in both — the cubic Hermite segments meet with matching slope (C1), which is what
     * turns the old jagged node-to-node bends into a single smooth curve.
     */
    private void tangentAt(int n, double[] out) {
        double[] dn = new double[2];
        double[] upn = new double[2];
        int d = down[n];
        int u = up[n];
        if (d >= 0) dispNode(d, dn); else dispNode(n, dn);
        if (u >= 0) {
            dispNode(u, upn);
        } else {
            double[] self = new double[2];
            dispNode(n, self);
            upn[0] = 2.0 * self[0] - dn[0]; // reflect missing source -> natural end tangent
            upn[1] = 2.0 * self[1] - dn[1];
        }
        out[0] = 0.5 * CURVE_TENSION * (dn[0] - upn[0]);
        out[1] = 0.5 * CURVE_TENSION * (dn[1] - upn[1]);
    }

    /**
     * Smoothstep-tent weight for interior station {@code j} (1..{@link #EDGE_INTERIOR_STATIONS}) at edge
     * parameter {@code t} in [0,1]: 1 at the station knot {@code t=j/(M+1)}, ramping to 0 (with ZERO slope)
     * at the two neighbouring knots and beyond. Only two stations are ever nonzero on a sub-interval and each
     * has zero slope at every knot, so the summed lateral field is C1 across knots; and because the weight is
     * 0 with 0 slope at {@code t=0} and {@code t=1}, the endpoint Hermite (and thus node C1) stays untouched.
     */
    private static double edgeBumpWeight(int j, double t) {
        double inv = 1.0 / (EDGE_INTERIOR_STATIONS + 1);
        double tjm = (j - 1) * inv; // knot below
        double tj  = j       * inv; // this station's knot
        double tjp = (j + 1) * inv; // knot above
        if (t <= tjm || t >= tjp) {
            return 0.0;
        }
        return (t <= tj) ? smoothstep(tjm, tj, t) : 1.0 - smoothstep(tj, tjp, t);
    }

    /**
     * Resolve interior station {@code j} of edge {@code i -> d}: the base point on the endpoint Hermite at
     * {@code t=j/(M+1)}, its UNIT left normal (from the analytic Hermite derivative -- same left-hand
     * convention as {@link #dispNode}), and the cached valley shift there. {@code p1,p2,m1,m2} are the edge's
     * already-resolved displaced endpoints + tangents. Writes {@code out = {baseX, baseZ, nx, nz, shiftBlocks}}.
     */
    private void edgeStation(int i, int d, int j, double[] p1, double[] p2, double[] m1, double[] m2, double[] out) {
        double t = j / (double) (EDGE_INTERIOR_STATIONS + 1);
        double t2 = t * t, t3 = t2 * t;
        double h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + t, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2;
        double bx = h00 * p1[0] + h10 * m1[0] + h01 * p2[0] + h11 * m2[0];
        double bz = h00 * p1[1] + h10 * m1[1] + h01 * p2[1] + h11 * m2[1];
        // Analytic Hermite derivative -> downstream tangent -> left-hand normal.
        double d00 = 6 * t2 - 6 * t, d10 = 3 * t2 - 4 * t + 1, d01 = -6 * t2 + 6 * t, d11 = 3 * t2 - 2 * t;
        double dx = d00 * p1[0] + d10 * m1[0] + d01 * p2[0] + d11 * m2[0];
        double dz = d00 * p1[1] + d10 * m1[1] + d01 * p2[1] + d11 * m2[1];
        double dl = Math.sqrt(dx * dx + dz * dz);
        double nx = 0.0, nz = 0.0, sj = 0.0;
        if (dl > 1e-9) {
            nx = -dz / dl;
            nz = dx / dl; // left-hand normal to the downstream tangent (matches dispNode L698)
            sj = edgeMidShift(i, d, j, bx, bz, nx, nz);
        }
        out[0] = bx;
        out[1] = bz;
        out[2] = nx;
        out[3] = nz;
        out[4] = sj;
    }

    /**
     * Project a world column onto the SMOOTH centreline of node edge {@code i -> d}: a cubic Hermite
     * (Catmull-Rom) through the meander-displaced nodes, using the consistent per-node tangents from
     * {@link #tangentAt}, PLUS additive interior valley-seek bumps ({@link #edgeStation}/{@link #edgeBumpWeight})
     * that bend the curve toward lower ground BETWEEN the nodes without disturbing the endpoints or their
     * tangents. The curve flows through both endpoints with matching slope, so consecutive edges join
     * seamlessly — no kinks, no overlapping/under-shooting "line-tool" artefacts, just a curve. It is
     * tessellated into {@link #SPLINE_STEPS} sub-segments and the column projected onto the nearest one.
     *
     * @return {distance-in-blocks, t, nearestX, nearestZ, tangentX, tangentZ} with t in [0,1] the position
     *         ALONG edge i-&gt;d (so the caller's elevation / ocean-distance lerps stay monotonic downstream
     *         -- lateral curving never changes a column's downstream elevation, only its sideways position
     *         -- and the river always reaches the sea downhill), {nearestX,nearestZ} the nearest centreline
     *         point, and {tangentX,tangentZ} the unit DOWNSTREAM flow direction there.
     */
    private double[] projectToSplineEdge(double px, double pz, int i, int d) {
        double[] p1 = new double[2], p2 = new double[2], m1 = new double[2], m2 = new double[2];
        dispNode(i, p1);
        dispNode(d, p2);
        tangentAt(i, m1);
        tangentAt(d, m2);

        // Resolve the interior valley-seek stations ONCE (each cached per edge). They bend the centreline
        // around a hill BETWEEN the nodes via the additive lateral bump field L(t) added in the loop below.
        double[][] st = new double[EDGE_INTERIOR_STATIONS][5];
        boolean anyShift = false;
        for (int j = 1; j <= EDGE_INTERIOR_STATIONS; j++) {
            edgeStation(i, d, j, p1, p2, m1, m2, st[j - 1]);
            if (st[j - 1][4] != 0.0) {
                anyShift = true;
            }
        }

        double bestDist = Double.MAX_VALUE;
        double bestT = 0.0;
        double bestX = p1[0], bestZ = p1[1];
        double bestDirX = p2[0] - p1[0], bestDirZ = p2[1] - p1[1]; // fallback: whole-edge direction
        double prevX = p1[0], prevZ = p1[1];
        for (int k = 1; k <= SPLINE_STEPS; k++) {
            double t = (double) k / SPLINE_STEPS;
            double t2 = t * t, t3 = t2 * t;
            double h00 = 2 * t3 - 3 * t2 + 1;
            double h10 = t3 - 2 * t2 + t;
            double h01 = -2 * t3 + 3 * t2;
            double h11 = t3 - t2;
            double cx = h00 * p1[0] + h10 * m1[0] + h01 * p2[0] + h11 * m2[0];
            double cz = h00 * p1[1] + h10 * m1[1] + h01 * p2[1] + h11 * m2[1];
            if (anyShift) {
                // L(t) = sum_j bumpWeight_j(t) * shift_j * normal_j -- purely lateral; never touches t, so the
                // downstream elevation / ocean-distance lerps (keyed on bestT) stay byte-identical & monotone.
                for (int j = 1; j <= EDGE_INTERIOR_STATIONS; j++) {
                    double w = edgeBumpWeight(j, t);
                    if (w == 0.0) {
                        continue;
                    }
                    double[] sj = st[j - 1];
                    double off = w * sj[4];
                    cx += off * sj[2];
                    cz += off * sj[3];
                }
            }
            double[] sub = projectToSegment(px, pz, prevX, prevZ, cx, cz);
            if (sub[0] < bestDist) {
                bestDist = sub[0];
                double tPrev = (double) (k - 1) / SPLINE_STEPS;
                bestT = lerp(tPrev, t, sub[1]);
                bestX = prevX + sub[1] * (cx - prevX);
                bestZ = prevZ + sub[1] * (cz - prevZ);
                bestDirX = cx - prevX; // DOWNSTREAM tangent = direction of the nearest sub-segment (i -> d)
                bestDirZ = cz - prevZ;
            }
            prevX = cx;
            prevZ = cz;
        }
        double dl = Math.sqrt(bestDirX * bestDirX + bestDirZ * bestDirZ);
        double tnx = dl > 1e-9 ? bestDirX / dl : 0.0;
        double tnz = dl > 1e-9 ? bestDirZ / dl : 0.0;
        return new double[] { bestDist, bestT, bestX, bestZ, tnx, tnz };
    }

    // --- Introspection helpers (used by the offline self-test) ---

    public int rows() { return rows; }
    public int cols() { return cols; }
    public float accumAt(int r, int c) { return accum[idx(r, c)]; }
    /** Filled elevation (metres) at a cell -- the values the routing actually used. Test-only introspection. */
    public float elevationAt(int r, int c) { return elevation[idx(r, c)]; }
    public int downAt(int r, int c) { return down[idx(r, c)]; }
    public boolean riverAt(int r, int c) { return isRiverCell(idx(r, c)); }
    /** True iff this cell carries a CAVE-river channel (the high-mountain gradient-dive network). Mirrors
     *  {@link #riverAt} for the surface network so the explorer can preview the cave overlay; false when
     *  caves are disabled (no {@link CaveRiverRouting} built for this region). */
    public boolean caveRiverAt(int r, int c) {
        CaveRiverRouting caves = caveRivers;
        return caves != null && caves.isPathCell(idx(r, c));
    }
    public int rawFloorYAt(int r, int c) { return rawFloorY(idx(r, c)); }
    public int monoFloorYAt(int r, int c) { return monoFloorY(idx(r, c)); }
    public double nodeShiftAt(int r, int c) { return nodeShift(idx(r, c)); }
    public double[] baseNodeAt(int r, int c) { return new double[] { nodeWorldX(r, c), nodeWorldZ(r, c) }; }
    public double[] dispNodeAt(int r, int c) { double[] o = new double[2]; dispNode(idx(r, c), o); return o; }
    /** Signed valley shift (blocks) of interior station {@code j} (1..{@link #EDGE_INTERIOR_STATIONS}) of the
     *  edge leaving node (r,c); 0 if the node has no downstream. Test-only introspection. */
    public double edgeMidShiftAt(int r, int c, int j) {
        int i = idx(r, c), d = down[i];
        if (d < 0) return 0.0;
        double[] p1 = new double[2], p2 = new double[2], m1 = new double[2], m2 = new double[2], out = new double[5];
        dispNode(i, p1); dispNode(d, p2); tangentAt(i, m1); tangentAt(d, m2);
        edgeStation(i, d, j, p1, p2, m1, m2, out);
        return out[4];
    }
    /** World position of interior station {@code j} AFTER its valley shift (base Hermite point + shift*normal),
     *  i.e. the centreline control point at the station knot. Test-only introspection. */
    public double[] dispEdgeMidAt(int r, int c, int j) {
        int i = idx(r, c), d = down[i];
        double[] p1 = new double[2];
        if (d < 0) { dispNode(i, p1); return new double[] { p1[0], p1[1] }; }
        double[] p2 = new double[2], m1 = new double[2], m2 = new double[2], out = new double[5];
        dispNode(i, p1); dispNode(d, p2); tangentAt(i, m1); tangentAt(d, m2);
        edgeStation(i, d, j, p1, p2, m1, m2, out);
        return new double[] { out[0] + out[4] * out[2], out[1] + out[4] * out[3] };
    }
    /** Test-only: the centreline curve point C(t) of the edge leaving (r,c) at {@code t} in [0,1] -- a faithful
     *  mirror of {@link #projectToSplineEdge}'s curve (endpoint Hermite + interior bumps). Used by the offline
     *  self-test to verify endpoint-exactness and C1 continuity across nodes. Keep in sync with that loop. */
    public double[] centrelinePointAt(int r, int c, double t) {
        int i = idx(r, c), d = down[i];
        double[] p1 = new double[2];
        if (d < 0) { dispNode(i, p1); return new double[] { p1[0], p1[1] }; }
        double[] p2 = new double[2], m1 = new double[2], m2 = new double[2];
        dispNode(i, p1); dispNode(d, p2); tangentAt(i, m1); tangentAt(d, m2);
        double[][] st = new double[EDGE_INTERIOR_STATIONS][5];
        for (int j = 1; j <= EDGE_INTERIOR_STATIONS; j++) edgeStation(i, d, j, p1, p2, m1, m2, st[j - 1]);
        double t2 = t * t, t3 = t2 * t;
        double h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + t, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2;
        double cx = h00 * p1[0] + h10 * m1[0] + h01 * p2[0] + h11 * m2[0];
        double cz = h00 * p1[1] + h10 * m1[1] + h01 * p2[1] + h11 * m2[1];
        for (int j = 1; j <= EDGE_INTERIOR_STATIONS; j++) {
            double w = edgeBumpWeight(j, t);
            double[] s = st[j - 1];
            cx += w * s[4] * s[2];
            cz += w * s[4] * s[3];
        }
        return new double[] { cx, cz };
    }
}
