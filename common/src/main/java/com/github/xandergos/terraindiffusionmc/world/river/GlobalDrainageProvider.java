package com.github.xandergos.terraindiffusionmc.world.river;

import com.github.xandergos.terraindiffusionmc.pipeline.SyntheticMapFactory;
import com.github.xandergos.terraindiffusionmc.pipeline.WorldPipelineModelConfig;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.FutureTask;

/**
 * Cache + dedup facade for the {@link GlobalDrainage} continental tier, and the
 * {@link RiverRouting.GlobalDrainageSampler} the per-region routing queries.
 *
 * <p>The world is tiled into large <b>super-tiles</b> ({@link #SUPER_CELLS} inner coarse cells + a
 * {@link #SUPER_HALO} halo). Each is built lazily and cached, deduplicated with the SAME
 * {@code ConcurrentHashMap<Long, FutureTask<…>>} + {@code putIfAbsent} + {@code task.run()} pattern as
 * {@link CachedCoarseRiverProvider#regionFor}, so concurrent chunk-gen / explorer threads share one build.</p>
 *
 * <p><b>Cheap + deterministic.</b> A super-tile is solved over the synthetic {@code elev_sqrt} field
 * ({@link SyntheticMapFactory}, channel 0) -- pure FastNoiseLite + quantile transform, microseconds per
 * cell, NO ML inference. So a build is pure CPU and NEVER touches {@code LocalTerrainProvider}'s single
 * inference executor: no deadlock against it, no multi-second look-ahead stall. The synthetic field is the
 * conditioning the coarse diffusion model refines, so it tracks the real coarse elevation at continental
 * scale (where reaching-the-ocean routing matters); the river still physically STOPS at the real ML ocean
 * biome / fine-water gates in {@code CachedCoarseRiverProvider}, so this tier only shapes the mouth ramp
 * and keeps a trunk detected across seams -- it can never push a river into a coast the ML rendered as land.</p>
 *
 * <p><b>Coordinate mapping (verified against {@code WorldPipeline.coarseTile}):</b> the synthetic sample
 * coordinate EQUALS the coarse-cell index (one synthetic sample per coarse cell), with the documented x/y
 * swap {@code sample(col, row)}. So a super-tile spanning coarse cells {@code [fc0,fc1) x [fr0,fr1)} is
 * sampled as {@code sampleElevSqrt(fc0, fr0, fc1, fr1)}. Absolute cell indices: {@code absCellX} = column
 * (X) = {@code cj = floorDiv(blockX, cellSize)}, {@code absCellZ} = row (Z) = {@code ci}.</p>
 */
public final class GlobalDrainageProvider implements RiverRouting.GlobalDrainageSampler {

    /** Inner coarse cells per super-tile edge (~131k blocks @ scale 2). Tuning knob (Phase B). */
    static final int SUPER_CELLS = 256;
    /** Halo cells of look-ahead around the inner super-tile (~32k blocks @ scale 2). Tuning knob. */
    static final int SUPER_HALO = 64;
    /** The synthetic field encodes sea as elev_sqrt <= 0. */
    private static final double SEA_LEVEL_ELEV_SQRT = 0.0;

    private final int cellSizeBlocks;
    private final SyntheticMapFactory synthetic;
    private final ConcurrentHashMap<Long, FutureTask<GlobalDrainage>> tiles = new ConcurrentHashMap<>();

    public GlobalDrainageProvider(long seed, int scale) {
        int coarseToNative = 32 * WorldPipelineModelConfig.latentCompression();
        this.cellSizeBlocks = coarseToNative * Math.max(1, scale); // matches CachedCoarseRiverProvider
        this.synthetic = new SyntheticMapFactory(seed);            // pure per-seed noise; the same ctor the pipeline uses
    }

    /** Low-edge (inner-region-low minus halo) coarse-cell index of super-tile {@code idx}'s fetched grid. */
    private static int tileOrigin(int idx) {
        return idx * SUPER_CELLS - SUPER_CELLS / 2 - SUPER_HALO;
    }

    /** Owning super-tile index for an absolute coarse cell (centered floorDiv -> the cell is always inner). */
    private static int tileIndex(int cell) {
        return Math.floorDiv(cell + SUPER_CELLS / 2, SUPER_CELLS);
    }

    @Override
    public double oceanDistanceBlocks(int absCellX, int absCellZ) {
        GlobalDrainage g = tileFor(absCellX, absCellZ);
        return (g == null) ? -1.0 : g.oceanDistanceBlocks(absCellX, absCellZ);
    }

    @Override
    public double accumulation(int absCellX, int absCellZ) {
        GlobalDrainage g = tileFor(absCellX, absCellZ);
        return (g == null) ? 0.0 : g.accumulation(absCellX, absCellZ);
    }

    private GlobalDrainage tileFor(int absCellX, int absCellZ) {
        int tr = tileIndex(absCellZ), tc = tileIndex(absCellX);
        long key = (((long) tr) << 32) | (tc & 0xffffffffL);
        FutureTask<GlobalDrainage> task = tiles.get(key);
        if (task == null) {
            FutureTask<GlobalDrainage> created = new FutureTask<>(() -> buildTile(tr, tc));
            FutureTask<GlobalDrainage> existing = tiles.putIfAbsent(key, created);
            if (existing == null) {
                task = created;
                task.run(); // pure CPU on this thread; no inference-executor hop, so no deadlock
            } else {
                task = existing;
            }
        }
        try {
            return task.get();
        } catch (Exception e) {
            tiles.remove(key); // let a later query retry rather than caching the failure forever
            return null;       // null => the routing keeps its per-region value (today's behaviour)
        }
    }

    private GlobalDrainage buildTile(int tr, int tc) {
        int fr0 = tileOrigin(tr), fc0 = tileOrigin(tc);
        int side = SUPER_CELLS + 2 * SUPER_HALO;
        int fr1 = fr0 + side, fc1 = fc0 + side;
        // Synthetic coordinate == coarse-cell index; x = column (X) = fc, y = row (Z) = fr (x/y swap matches
        // WorldPipeline.coarseTile's sample(j1, i1, ...)). Returns [H = rows (Z)][W = cols (X)].
        float[][] elevSqrt = synthetic.sampleElevSqrt(fc0, fr0, fc1, fr1);
        int rows = side, cols = side;
        float[] flat = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            float[] row = elevSqrt[r];
            for (int c = 0; c < cols; c++) {
                flat[r * cols + c] = row[c];
            }
        }
        return new GlobalDrainage(flat, rows, cols, cellSizeBlocks, fc0, fr0, SEA_LEVEL_ELEV_SQRT);
    }
}
