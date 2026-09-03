package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeCatalog;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig.HydrologyTuning;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceStage;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceTelemetry;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * Deterministic fluvial post-process driven directly by the generated pipeline DEM and climate channels.
 *
 * <p>The implementation uses a priority-flood pass to create a hydrological surface. Depressions are not
 * discarded: they become filled basins/lakes whose outflow is routed through the lowest spillway. Flow
 * accumulation is then propagated along that drainage tree, making narrow headwaters grow into larger rivers
 * downstream and across confluences.</p>
 */
public final class FluvialRiverNetwork {
    public static final byte HYDROLOGY_CLASS_OTHER = 0;
    public static final byte HYDROLOGY_CLASS_ARID = 1;
    public static final byte HYDROLOGY_CLASS_WETLAND = 2;
    public static final byte HYDROLOGY_CLASS_DESERT = 3;

    // Model shape now lives in HydrologyTuning and is passed into the builder. What remains here is
    // structural: values the tile format or the numerics depend on, which must not vary per world.
    private static final float SEA_LEVEL_METERS = 0.0f;
    private static final int FLATLAND_MIN_UPSTREAM_LENGTH_PX = 30;
    private static final int FLAT_HEADWATER_SPACING_MIN_PX = 8;
    private static final int FLAT_HEADWATER_SPACING_MAX_PX = 18;

    /**
     * Lake/river discriminator for the packed water field. This is part of the on-disk tile format, not a
     * tuning knob: {@link #encodeWaterField} classifies a column by it and the decoder only reads the
     * resulting high bit. {@code HydrologyTuning.lakeMinDepthMeters} is floored at this value so generation
     * can be stricter than the format but never looser.
     */
    private static final float LAKE_MIN_DEPTH_M = 0.75f;
    private static final float LAKE_LEVEL_EPSILON_M = 0.10f;
    private static final int MIN_LAKE_CELLS = 2;

    private static final float CHANNEL_SAMPLE_STEP_PX = 0.20f;
    private static final float EPS = 1e-5f;

    /**
     * Growth passes for meander migration. Migration is proportional to curvature, so a bend grows
     * geometrically and needs enough passes to develop from the near-straight smoothed flow path; the
     * displacement clamp is what stops it, not this count.
     */
    private static final int MEANDER_MIGRATION_PASSES = 18;
    /** Per-pass ceiling, so one sharp corner cannot bolt outward and kink the centre-line. */
    private static final float MEANDER_MAX_STEP_PX = 0.50f;
    /** Relaxation blended in after each migration pass, keeping grown bends smooth instead of sawtoothed. */
    private static final float MEANDER_RELAXATION = 0.05f;
    /**
     * Per-pass nucleation nudge. Migration is proportional to curvature, so a mathematically straight
     * reach stays straight forever; real channels are knocked off line by bank heterogeneity. This supplies
     * that perturbation deterministically, and the curvature term grows it into a bend.
     */
    private static final float MEANDER_SEED_PX = 0.05f;
    /** Chain half-length the curvature stencil spans, in cells. Sets the meander wavelength. */
    private static final int MEANDER_SPAN = 7;
    /** Lake depth above which a cell counts as standing water and stops meandering. */
    private static final float LAKE_QUIESCENT_DEPTH_M = 0.01f;

    private static final int[] DR = {-1,-1,-1, 0,0, 1,1,1};
    private static final int[] DC = {-1, 0, 1,-1,1,-1,0,1};
    private static final float[] DIST = {
            1.41421356f, 1.0f, 1.41421356f, 1.0f, 1.0f, 1.41421356f, 1.0f, 1.41421356f
    };

    private FluvialRiverNetwork() {}

    /**
     * Padding used by callers that want a central crop without obvious drainage cut-offs at tile borders.
     */
    public static int analysisPaddingPixels(float pixelSizeM) {
        float meters = Math.max(768.0f, pixelSizeM * 10.0f);
        int pad = (int) Math.ceil(meters / Math.max(1.0f, pixelSizeM));
        return Math.max(48, Math.min(192, pad));
    }

    public static RiverResult build(
            int i0,
            int j0,
            float[] elevation,
            float[] climate,
            int height,
            int width,
            float pixelSizeM) {
        return build(i0, j0, elevation, climate, null, height, width, pixelSizeM);
    }

    public static RiverResult build(
            int i0,
            int j0,
            float[] elevation,
            float[] climate,
            short[] sourceBiomes,
            int height,
            int width,
            float pixelSizeM) {
        byte[] hydrologyClasses = null;
        if (sourceBiomes != null) {
            hydrologyClasses = new byte[sourceBiomes.length];
            for (int index = 0; index < sourceBiomes.length; index++) {
                hydrologyClasses[index] = hydrologyClassForBiome(sourceBiomes[index]);
            }
        }
        return buildWithClasses(i0, j0, elevation, climate, hydrologyClasses,
                null, height, width, pixelSizeM);
    }

    public static RiverResult buildWithClasses(
            int i0,
            int j0,
            float[] elevation,
            float[] climate,
            byte[] hydrologyClasses,
            int height,
            int width,
            float pixelSizeM) {
        return buildWithClasses(i0, j0, elevation, climate, hydrologyClasses,
                null, height, width, pixelSizeM);
    }

    public static RiverResult buildWithClasses(
            int i0,
            int j0,
            float[] elevation,
            float[] climate,
            byte[] hydrologyClasses,
            float[] externalRunoff,
            int height,
            int width,
            float pixelSizeM) {
        return buildWithClasses(i0, j0, elevation, climate, hydrologyClasses, externalRunoff,
                height, width, pixelSizeM, HydrologyTuning.DEFAULTS);
    }

    /**
     * Terminal entry point. The tuning is passed explicitly rather than read from global configuration so
     * that a given set of inputs always produces the same network, regardless of the ambient config.
     */
    public static RiverResult buildWithClasses(
            int i0,
            int j0,
            float[] elevation,
            float[] climate,
            byte[] hydrologyClasses,
            float[] externalRunoff,
            int height,
            int width,
            float pixelSizeM,
            HydrologyTuning tuning) {
        int n = height * width;
        if (elevation.length != n) {
            throw new IllegalArgumentException("elevation length does not match grid shape");
        }
        if (hydrologyClasses != null && hydrologyClasses.length != n) {
            throw new IllegalArgumentException("source biome length does not match grid shape");
        }
        if (externalRunoff != null && externalRunoff.length != n) {
            throw new IllegalArgumentException("external runoff length does not match grid shape");
        }
        if (height <= 2 || width <= 2) {
            return RiverResult.empty(elevation, height, width);
        }

        PriorityFlood flood;
        int[] basinDownstream;
        try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.PRIORITY_FLOOD)) {
            flood = runPriorityFlood(i0, j0, elevation, height, width);
            // Keep the flood tree for basin membership. Replacing it with the D8 graph can split one flat
            // depression into several local outlets and give a single lake multiple water planes.
            basinDownstream = flood.downstream;
            flood = new PriorityFlood(
                    flood.filledSurface,
                    resolveD8Flow(flood.filledSurface, flood.downstream, flood.order, flood.orderSize, height, width),
                    flood.order,
                    flood.orderSize);
        }
        RunoffFields runoff;
        try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.CHANNELS)) {
            runoff = accumulateRunoff(
                    elevation, climate, hydrologyClasses, externalRunoff,
                    flood.downstream, flood.order, flood.orderSize,
                    height, width, pixelSizeM);
        }
        LakeBasinAnalysis basins;
        try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.BASINS)) {
            basins = analyzeLakeBasins(
                    elevation, flood.filledSurface, basinDownstream, flood.order, flood.orderSize,
                    runoff.total(), runoff.sourceEligible(), climate, hydrologyClasses, height, width, tuning);
            retainEndorheicRunoff(runoff, basins, flood.downstream);
        }
        long[] visibleChannels;
        try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.CHANNELS)) {
            visibleChannels = selectVisibleChannels(
                    elevation, flood.downstream, flood.order, flood.orderSize,
                    runoff.total(), runoff.sourceEligible(), hydrologyClasses, externalRunoff,
                    height, width, tuning);
        }

        byte[] strahlerOrder = computeStrahlerOrder(
                flood.downstream, flood.order, flood.orderSize, visibleChannels);

        float[] adjustedElevation = elevation.clone();
        float[] river = new float[n];
        float[] lake = new float[n];
        float[] waterSurface = new float[n];
        float[] waterSurfacePriority = new float[n];
        Arrays.fill(waterSurface, Float.NaN);

        try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.BASINS)) {
            carveLakes(elevation, runoff.total(), basins,
                    adjustedElevation, lake, waterSurface, waterSurfacePriority, height, width, pixelSizeM, tuning);
        }
        try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.CHANNELS)) {
            carveChannels(
                    i0, j0, elevation, flood.filledSurface, flood.downstream, runoff.total(), visibleChannels,
                    strahlerOrder, adjustedElevation, river, waterSurface, waterSurfacePriority,
                    lake, height, width, pixelSizeM, tuning);
            softenChannelBanks(adjustedElevation, river, height, width);
        }

        return new RiverResult(adjustedElevation, river, lake, waterSurface, height, width);
    }

    public static void applyRiverBiomes(short[] biomes, float[] climate, RiverResult rivers, int height, int width) {
        applyRiverBiomesFromWindow(biomes, climate, rivers, 0, 0, height, width);
    }

    /** Apply river/lake biomes to a crop without materialising cropped river/lake arrays. */
    public static void applyRiverBiomesFromWindow(short[] biomes, float[] climate, RiverResult rivers,
                                                   int row0, int col0, int height, int width) {
        int n = Math.multiplyExact(height, width);
        if (biomes == null || biomes.length != n || rivers == null) return;
        if (row0 < 0 || col0 < 0 || row0 + height > rivers.height() || col0 + width > rivers.width()) {
            throw new IllegalArgumentException("River biome crop is outside the source window");
        }
        float[] river = rivers.riverStrength();
        float[] lake = rivers.lakeDepth();
        int sourceWidth = rivers.width();
        for (int r = 0; r < height; r++) {
            int sourceOffset = (row0 + r) * sourceWidth + col0;
            int targetOffset = r * width;
            for (int c = 0; c < width; c++) {
                int targetIndex = targetOffset + c;
                int sourceIndex = sourceOffset + c;
                if (river[sourceIndex] < 0.07f && lake[sourceIndex] < LAKE_MIN_DEPTH_M) continue;
                short current = biomes[targetIndex];
                if (isOceanOrShore(current)) continue;
                float temp = climate != null && climate.length >= n ? climate[targetIndex] : 8.0f;
                biomes[targetIndex] = temp < -1.0f ? TerrainBiomeCatalog.FROZEN_RIVER : TerrainBiomeCatalog.RIVER;
            }
        }
    }

    /**
     * Compact typed water field used by canonical native hydrology tiles.
     *
     * <p>Zero means dry. Values 1..127 encode river strength. Values 129..255 encode lake depth with the high bit
     * set. A lake wins over a river in overlapping cells because lake water level and shoreline semantics are the
     * stronger constraint during detailed-terrain projection.</p>
     */
    public static byte encodeWaterField(float riverStrength, float lakeDepth) {
        if (lakeDepth >= LAKE_MIN_DEPTH_M) {
            int intensity = Math.max(1, Math.min(127,
                    Math.round(clamp01(lakeDepth / 24.0f) * 127.0f)));
            return (byte) (0x80 | intensity);
        }
        if (riverStrength > 0.0f) {
            int intensity = Math.max(1, Math.min(127,
                    Math.round(clamp01(riverStrength) * 127.0f)));
            return (byte) intensity;
        }
        return 0;
    }

    /** Backward-compatible method name; the returned byte now contains typed river/lake data. */
    public static byte encodeWaterMask(float riverStrength, float lakeDepth) {
        return encodeWaterField(riverStrength, lakeDepth);
    }

    public static float decodeRiverStrength(byte waterField) {
        int unsigned = waterField & 0xFF;
        if (unsigned == 0 || (unsigned & 0x80) != 0) return 0.0f;
        return (unsigned & 0x7F) / 127.0f;
    }

    public static float decodeLakeDepth(byte waterField) {
        int unsigned = waterField & 0xFF;
        if ((unsigned & 0x80) == 0) return 0.0f;
        return (unsigned & 0x7F) * (24.0f / 127.0f);
    }

    /** Apply projected canonical water to biomes classified on detailed terrain. */
    public static void applyProjectedWaterBiomes(short[] biomes, float[] climate,
                                                  float[] riverStrength, float[] lakeDepth,
                                                  int height, int width) {
        int n = height * width;
        if (biomes.length != n || riverStrength.length != n || lakeDepth.length != n) {
            throw new IllegalArgumentException("Projected water/biome arrays do not match grid shape");
        }
        for (int index = 0; index < n; index++) {
            if (riverStrength[index] < 0.018f && lakeDepth[index] < 0.08f) continue;
            short current = biomes[index];
            if (isOceanOrShore(current)) continue;
            float temp = climate != null && climate.length >= n ? climate[index] : 8.0f;
            biomes[index] = temp < -1.0f ? TerrainBiomeCatalog.FROZEN_RIVER : TerrainBiomeCatalog.RIVER;
        }
    }

    private static boolean isOceanOrShore(short biome) {
        return biome == TerrainBiomeCatalog.WARM_OCEAN
                || biome == TerrainBiomeCatalog.LUKEWARM_OCEAN
                || biome == TerrainBiomeCatalog.DEEP_LUKEWARM_OCEAN
                || biome == TerrainBiomeCatalog.OCEAN
                || biome == TerrainBiomeCatalog.DEEP_OCEAN
                || biome == TerrainBiomeCatalog.COLD_OCEAN
                || biome == TerrainBiomeCatalog.DEEP_COLD_OCEAN
                || biome == TerrainBiomeCatalog.FROZEN_OCEAN
                || biome == TerrainBiomeCatalog.DEEP_FROZEN_OCEAN
                || biome == TerrainBiomeCatalog.BEACH
                || biome == TerrainBiomeCatalog.SNOWY_BEACH
                || biome == TerrainBiomeCatalog.STONY_SHORE;
    }

    private static PriorityFlood runPriorityFlood(int i0, int j0, float[] elevation, int height, int width) {
        int n = height * width;
        long[] visited = newBitSet(n);
        float[] filled = new float[n];
        int[] downstream = new int[n];
        int[] order = new int[n];
        Arrays.fill(downstream, -1);
        IntMinHeap queue = new IntMinHeap(filled, n, height, width);

        for (int r = 0; r < height; r++) {
            for (int c = 0; c < width; c++) {
                int idx = r * width + c;
                boolean edge = r == 0 || c == 0 || r == height - 1 || c == width - 1;
                boolean ocean = elevation[idx] <= SEA_LEVEL_METERS;
                if (!edge && !ocean) continue;
                if (bitIsSet(visited, idx)) continue;
                bitSet(visited, idx);
                filled[idx] = elevation[idx];
                queue.add(idx);
            }
        }

        int orderSize = 0;
        while (!queue.isEmpty()) {
            int idx = queue.poll();
            order[orderSize++] = idx;
            int r = idx / width;
            int c = idx - r * width;
            for (int k = 0; k < 8; k++) {
                int nr = r + DR[k];
                int nc = c + DC[k];
                if (nr < 0 || nr >= height || nc < 0 || nc >= width) continue;
                int ni = nr * width + nc;
                if (bitIsSet(visited, ni)) continue;
                bitSet(visited, ni);
                downstream[ni] = idx;
                filled[ni] = Math.max(elevation[ni], filled[idx]);
                queue.add(ni);
            }
        }

        return new PriorityFlood(filled, downstream, order, orderSize);
    }

    /**
     * Resolve deterministic D8 flow on the filled surface. Equal-height flats drain toward an earlier
     * priority-flood cell, which guarantees an acyclic graph while avoiding the arbitrary flood-tree parent
     * whenever a steeper local neighbour exists.
     */
    private static int[] resolveD8Flow(
            float[] filledSurface,
            int[] floodParent,
            int[] order,
            int orderSize,
            int height,
            int width) {
        int n = height * width;
        int[] rank = new int[n];
        Arrays.fill(rank, Integer.MAX_VALUE);
        for (int oi = 0; oi < orderSize; oi++) rank[order[oi]] = oi;

        int[] downstream = new int[n];
        Arrays.fill(downstream, -1);
        for (int idx = 0; idx < n; idx++) {
            int row = idx / width;
            int col = idx - row * width;
            if (row == 0 || col == 0 || row == height - 1 || col == width - 1) continue;

            int best = -1;
            float bestSlope = 0.0f;
            int bestRank = Integer.MAX_VALUE;
            for (int direction = 0; direction < 8; direction++) {
                int sampleRow = row + DR[direction];
                int sampleCol = col + DC[direction];
                int candidate = sampleRow * width + sampleCol;
                float drop = filledSurface[idx] - filledSurface[candidate];
                if (drop > LAKE_LEVEL_EPSILON_M) {
                    float slope = drop / DIST[direction];
                    if (slope > bestSlope + EPS
                            || (Math.abs(slope - bestSlope) <= EPS && candidate < best)) {
                        best = candidate;
                        bestSlope = slope;
                        bestRank = rank[candidate];
                    }
                } else if (Math.abs(drop) <= LAKE_LEVEL_EPSILON_M
                        && rank[candidate] < rank[idx]
                        && bestSlope <= EPS
                        && (rank[candidate] < bestRank
                        || (rank[candidate] == bestRank && candidate < best))) {
                    best = candidate;
                    bestRank = rank[candidate];
                }
            }
            if (best < 0) best = floodParent[idx];
            downstream[idx] = best;
        }
        return downstream;
    }

    private static RunoffFields accumulateRunoff(
            float[] elevation,
            float[] climate,
            byte[] hydrologyClasses,
            float[] externalRunoff,
            int[] downstream,
            int[] order,
            int orderSize,
            int height,
            int width,
            float pixelSizeM) {
        int n = height * width;
        float[] total = new float[n];
        float[] sourceEligible = new float[n];
        float cellAreaKm2 = (pixelSizeM * pixelSizeM) / 1_000_000.0f;
        for (int idx = 0; idx < n; idx++) {
            if (elevation[idx] <= SEA_LEVEL_METERS) {
                continue;
            }
            float local = localRunoff(idx, elevation[idx], climate, n) * cellAreaKm2;
            float imported = externalRunoff == null ? 0.0f : Math.max(0.0f, externalRunoff[idx]);
            total[idx] = local + imported;
            if (hydrologyClasses == null || hydrologyClassCanSourceRiver(hydrologyClasses[idx])) {
                sourceEligible[idx] = local;
            }
            // Imported flow is already an established catchment and may cross arid terrain.
            sourceEligible[idx] += imported;
        }

        for (int oi = orderSize - 1; oi >= 0; oi--) {
            int idx = order[oi];
            int down = downstream[idx];
            if (down >= 0) {
                total[down] += total[idx];
                sourceEligible[down] += sourceEligible[idx];
            }
        }
        return new RunoffFields(total, sourceEligible);
    }

    /**
     * Identify depression basins and their spill points without a second flood-fill. Priority-flood downstream
     * pointers always lead to an already-processed cell, so every lake cell can inherit its basin outlet in one pass.
     */
    private static LakeBasinAnalysis analyzeLakeBasins(
            float[] elevation,
            float[] filledSurface,
            int[] downstream,
            int[] order,
            int orderSize,
            float[] accumulation,
            float[] sourceEligibleAccumulation,
            float[] climate,
            byte[] hydrologyClasses,
            int height,
            int width,
            HydrologyTuning tuning) {
        int n = height * width;
        int[] outletByCell = new int[n];
        Arrays.fill(outletByCell, Integer.MIN_VALUE);
        Map<Integer, BasinStats> basinStats = new HashMap<>();

        for (int oi = 0; oi < orderSize; oi++) {
            int idx = order[oi];
            float depth = filledSurface[idx] - elevation[idx];
            if (elevation[idx] <= SEA_LEVEL_METERS || depth < tuning.lakeMinDepthMeters()) continue;

            int down = downstream[idx];
            int outlet;
            if (down >= 0
                    && outletByCell[down] != Integer.MIN_VALUE
                    && Math.abs(filledSurface[idx] - filledSurface[down]) <= LAKE_LEVEL_EPSILON_M) {
                outlet = outletByCell[down];
            } else if (down >= 0) {
                outlet = down;
            } else {
                // A negative, cell-specific key keeps independent border-closed basins separate.
                outlet = -idx - 2;
            }
            outletByCell[idx] = outlet;

            BasinStats stats = basinStats.computeIfAbsent(outlet, ignored -> new BasinStats(outlet));
            byte hydrologyClass = hydrologyClassAt(hydrologyClasses, idx);
            stats.observe(
                    filledSurface[idx],
                    depth,
                    accumulation[idx],
                    sourceEligibleAccumulation[idx],
                    climateValue(climate, 0, idx, n, 8.0f),
                    climateValue(climate, 2, idx, n, 900.0f),
                    climateValue(climate, 3, idx, n, 35.0f),
                    hydrologyClass);
        }

        for (BasinStats stats : basinStats.values()) {
            stats.finish(tuning);
        }
        return new LakeBasinAnalysis(outletByCell, basinStats);
    }

    /**
     * Remove the runoff retained by closed basins from every downstream cell. Without this correction the
     * priority-flood graph would still export a dry-basin contribution and could create a phantom river below an
     * endorheic lake even though no water reaches its spillway.
     */
    private static void retainEndorheicRunoff(
            RunoffFields runoff,
            LakeBasinAnalysis basinAnalysis,
            int[] downstream) {
        int n = downstream.length;
        for (BasinStats stats : basinAnalysis.basins().values()) {
            if (stats.reachesSpillway() || !stats.hasOutlet()) continue;
            int cursor = stats.outlet;
            int guard = 0;
            while (cursor >= 0 && cursor < n && guard++ < n) {
                runoff.total()[cursor] = Math.max(0.0f,
                        runoff.total()[cursor] - stats.retainedRunoff);
                runoff.sourceEligible()[cursor] = Math.max(0.0f,
                        runoff.sourceEligible()[cursor] - stats.retainedEligibleRunoff);
                int next = downstream[cursor];
                if (next < 0 || next == cursor) break;
                cursor = next;
            }
        }
    }

    private static float climateValue(
            float[] climate,
            int channel,
            int index,
            int cells,
            float fallback) {
        int offset = channel * cells + index;
        return climate != null && offset >= 0 && offset < climate.length && Float.isFinite(climate[offset])
                ? climate[offset]
                : fallback;
    }

    /**
     * Start channels late on flat terrain, then preserve them downstream once established. Candidate headwaters on
     * plains are spatially de-duplicated by hydraulic score, so short parallel rills collapse into the dominant local
     * drainage line. Jungle, swamp and mangrove biomes deliberately bypass this clamping.
     */
    private static long[] selectVisibleChannels(
            float[] elevation,
            int[] downstream,
            int[] order,
            int orderSize,
            float[] totalAccumulation,
            float[] sourceEligibleAccumulation,
            byte[] hydrologyClasses,
            float[] externalRunoff,
            int height,
            int width,
            HydrologyTuning tuning) {
        int n = elevation.length;
        long[] selectedStarts = newBitSet(n);
        long[] visible = newBitSet(n);
        int[] longestUpstream = longestUpstreamLengths(downstream, order, orderSize);
        byte[] relief = new byte[n];

        long[] flatCandidates = new long[Math.max(256, n / 256)];
        int flatCandidateCount = 0;
        for (int idx = 0; idx < n; idx++) {
            if (elevation[idx] <= SEA_LEVEL_METERS) continue;
            byte hydrologyClass = hydrologyClassAt(hydrologyClasses, idx);
            float reliefFactor = localReliefFactor(idx, elevation, height, width, tuning);
            relief[idx] = quantizeUnit(reliefFactor);

            if (externalRunoff != null
                    && externalRunoff[idx] >= tuning.minVisibleFlow()
                    && isLocalMaximum(idx, externalRunoff, height, width)) {
                bitSet(selectedStarts, idx);
                continue;
            }

            boolean unclamped = hydrologyClassSkipsFlatlandClamping(hydrologyClass);
            float startFlow = unclamped
                    ? tuning.rillFlow() * 0.72f
                    : tuning.rillFlow() + (tuning.flatlandStartFlow() - tuning.rillFlow()) * (1.0f - reliefFactor);
            int minimumLength = unclamped ? 0 : Math.round(
                    FLATLAND_MIN_UPSTREAM_LENGTH_PX * (1.0f - reliefFactor));
            boolean candidate = sourceEligibleAccumulation[idx] >= startFlow
                    && longestUpstream[idx] >= minimumLength;
            if (!candidate) continue;

            if (unclamped || reliefFactor >= 0.58f) {
                bitSet(selectedStarts, idx);
                continue;
            }

            float score = sourceEligibleAccumulation[idx]
                    * (1.0f + Math.min(4.0f, longestUpstream[idx] / 18.0f))
                    * (0.82f + 0.18f * reliefFactor);
            if (flatCandidateCount == flatCandidates.length) {
                flatCandidates = Arrays.copyOf(flatCandidates, flatCandidates.length + Math.max(256, flatCandidates.length));
            }
            flatCandidates[flatCandidateCount++] = packPositiveFloatAndIndex(score, idx);
        }

        byte[] blocked = new byte[n];
        Arrays.sort(flatCandidates, 0, flatCandidateCount);
        for (int candidateIndex = flatCandidateCount - 1; candidateIndex >= 0; candidateIndex--) {
            int idx = (int) flatCandidates[candidateIndex];
            if (blocked[idx] != 0) continue;
            bitSet(selectedStarts, idx);
            int radius = Math.round(FLAT_HEADWATER_SPACING_MAX_PX
                    - decodeUnit(relief[idx]) * (FLAT_HEADWATER_SPACING_MAX_PX - FLAT_HEADWATER_SPACING_MIN_PX));
            suppressNearbyHeadwaters(blocked, idx, radius, height, width);
        }

        long[] established = selectedStarts.clone();
        for (int oi = orderSize - 1; oi >= 0; oi--) {
            int idx = order[oi];
            if (elevation[idx] <= SEA_LEVEL_METERS || !bitIsSet(established, idx)) continue;
            bitSet(visible, idx);
            int down = downstream[idx];
            if (down >= 0 && down < n) {
                // Desert and badlands cannot start a river, but never interrupt one that already exists.
                bitSet(established, down);
            }
        }
        return visible;
    }

    private static byte[] computeStrahlerOrder(
            int[] downstream,
            int[] order,
            int orderSize,
            long[] visibleChannels) {
        int n = downstream.length;
        byte[] streamOrder = new byte[n];
        byte[] maximumUpstream = new byte[n];
        byte[] maximumCount = new byte[n];
        for (int oi = orderSize - 1; oi >= 0; oi--) {
            int index = order[oi];
            if (!bitIsSet(visibleChannels, index)) continue;
            int upstreamOrder = maximumUpstream[index] & 0xFF;
            int ownOrder = upstreamOrder == 0
                    ? 1
                    : upstreamOrder + ((maximumCount[index] & 0xFF) >= 2 ? 1 : 0);
            ownOrder = Math.min(15, ownOrder);
            streamOrder[index] = (byte) ownOrder;

            int down = downstream[index];
            if (down < 0 || down >= n || !bitIsSet(visibleChannels, down)) continue;
            int currentMaximum = maximumUpstream[down] & 0xFF;
            if (ownOrder > currentMaximum) {
                maximumUpstream[down] = (byte) ownOrder;
                maximumCount[down] = 1;
            } else if (ownOrder == currentMaximum && (maximumCount[down] & 0xFF) < 2) {
                maximumCount[down]++;
            }
        }
        return streamOrder;
    }

    private static long packPositiveFloatAndIndex(float score, int index) {
        long scoreBits = Float.floatToRawIntBits(Math.max(0.0f, score)) & 0xFFFFFFFFL;
        return (scoreBits << 32) | (index & 0xFFFFFFFFL);
    }

    private static boolean isLocalMaximum(int index, float[] values, int height, int width) {
        int row = index / width;
        int col = index - row * width;
        float value = values[index];
        for (int dr = -1; dr <= 1; dr++) {
            int sampleRow = row + dr;
            if (sampleRow < 0 || sampleRow >= height) continue;
            for (int dc = -1; dc <= 1; dc++) {
                int sampleCol = col + dc;
                if (sampleCol < 0 || sampleCol >= width || (dr == 0 && dc == 0)) continue;
                int sample = sampleRow * width + sampleCol;
                if (values[sample] > value + EPS
                        || (Math.abs(values[sample] - value) <= EPS && sample < index)) {
                    return false;
                }
            }
        }
        return true;
    }

    private static void suppressNearbyHeadwaters(byte[] blocked, int index, int radius, int height, int width) {
        int row = index / width;
        int col = index - row * width;
        int radiusSquared = radius * radius;
        for (int dr = -radius; dr <= radius; dr++) {
            int r = row + dr;
            if (r < 0 || r >= height) continue;
            int maxDc = (int) Math.floor(Math.sqrt(Math.max(0, radiusSquared - dr * dr)));
            int start = Math.max(0, col - maxDc);
            int end = Math.min(width - 1, col + maxDc);
            Arrays.fill(blocked, r * width + start, r * width + end + 1, (byte) 1);
        }
    }

    private static int[] longestUpstreamLengths(int[] downstream, int[] order, int orderSize) {
        int[] longest = new int[downstream.length];
        for (int oi = orderSize - 1; oi >= 0; oi--) {
            int idx = order[oi];
            int down = downstream[idx];
            if (down >= 0 && down < downstream.length) {
                longest[down] = Math.max(longest[down], longest[idx] + 1);
            }
        }
        return longest;
    }

    private static float localReliefFactor(
            int idx,
            float[] elevation,
            int height,
            int width,
            HydrologyTuning tuning) {
        int row = idx / width;
        int col = idx - row * width;
        float minimum = elevation[idx];
        float maximum = elevation[idx];
        for (int dr = -2; dr <= 2; dr++) {
            int sampleRow = Math.max(0, Math.min(height - 1, row + dr));
            for (int dc = -2; dc <= 2; dc++) {
                int sampleCol = Math.max(0, Math.min(width - 1, col + dc));
                float sample = elevation[sampleRow * width + sampleCol];
                minimum = Math.min(minimum, sample);
                maximum = Math.max(maximum, sample);
            }
        }
        return smoothstep(tuning.flatReliefMeters(), tuning.highReliefMeters(), maximum - minimum);
    }

    public static byte hydrologyClassForBiome(short biome) {
        if (biome == TerrainBiomeCatalog.DESERT) return HYDROLOGY_CLASS_DESERT;
        if (biome == TerrainBiomeCatalog.BADLANDS
                || biome == TerrainBiomeCatalog.ERODED_BADLANDS
                || biome == TerrainBiomeCatalog.WOODED_BADLANDS) {
            return HYDROLOGY_CLASS_ARID;
        }
        if (biome == TerrainBiomeCatalog.JUNGLE
                || biome == TerrainBiomeCatalog.SPARSE_JUNGLE
                || biome == TerrainBiomeCatalog.BAMBOO_JUNGLE
                || biome == TerrainBiomeCatalog.SWAMP
                || biome == TerrainBiomeCatalog.MANGROVE_SWAMP) {
            return HYDROLOGY_CLASS_WETLAND;
        }
        return HYDROLOGY_CLASS_OTHER;
    }

    private static byte hydrologyClassAt(byte[] hydrologyClasses, int index) {
        return hydrologyClasses == null ? HYDROLOGY_CLASS_OTHER : hydrologyClasses[index];
    }

    private static boolean hydrologyClassCanSourceRiver(byte hydrologyClass) {
        return hydrologyClass != HYDROLOGY_CLASS_ARID
                && hydrologyClass != HYDROLOGY_CLASS_DESERT;
    }

    private static boolean hydrologyClassSkipsFlatlandClamping(byte hydrologyClass) {
        return hydrologyClass == HYDROLOGY_CLASS_WETLAND;
    }

    private static float localRunoff(int idx, float elevationM, float[] climate, int n) {
        if (climate == null || climate.length < 4 * n) {
            float altitude = Math.max(0.0f, elevationM);
            return 0.30f + 0.42f * clamp01(altitude / 2500.0f);
        }
        float temp = climate[idx];
        float precipMm = Math.max(0.0f, climate[2 * n + idx]);
        float precipCv = Math.max(0.0f, climate[3 * n + idx]);
        float altitude = Math.max(0.0f, elevationM);

        float wetness = precipMm / 1000.0f;
        float runoffCoefficient = 0.12f + 0.34f * clamp01((precipMm - 250.0f) / 1550.0f);
        runoffCoefficient += 0.10f * clamp01(altitude / 3000.0f);
        runoffCoefficient += temp < 2.0f ? 0.10f : 0.0f;

        float retention = warmClimateRunoffRetention(temp, precipMm, precipCv);
        runoffCoefficient *= retention;

        return Math.max(0.0025f * retention, wetness * Math.max(0.015f, runoffCoefficient));
    }

    /** Reduces runoff only when heat can drive evaporation, with stronger loss in dry seasonal climates. */
    static float warmClimateRunoffRetention(
            float temperatureC,
            float precipitationMm,
            float precipitationCv) {
        float heat = smoothstep(18.0f, 36.0f, temperatureC);
        float dryness = 1.0f - clamp01((precipitationMm - 250.0f) / 1750.0f);
        float seasonality = clamp01((precipitationCv - 35.0f) / 100.0f);
        float loss = 0.72f * heat * (0.45f + 0.40f * dryness + 0.15f * seasonality);
        return Math.max(0.24f, 1.0f - loss);
    }

    /** Open lake surfaces lose more water than soil runoff, but cold dry basins are not treated as deserts. */
    static float warmClimateLakeEvaporationLoss(
            float temperatureC,
            float precipitationMm,
            float precipitationCv) {
        float heat = smoothstep(16.0f, 36.0f, temperatureC);
        float dryness = 1.0f - clamp01((precipitationMm - 250.0f) / 1750.0f);
        float seasonality = clamp01((precipitationCv - 35.0f) / 100.0f);
        return clamp01(heat * (0.58f + 0.28f * dryness + 0.14f * seasonality));
    }

    private static void carveLakes(
            float[] elevation,
            float[] accumulation,
            LakeBasinAnalysis basinAnalysis,
            float[] adjusted,
            float[] lake,
            float[] waterSurface,
            float[] waterSurfacePriority,
            int height,
            int width,
            float pixelSizeM,
            HydrologyTuning tuning) {
        int n = height * width;
        for (int idx = 0; idx < n; idx++) {
            if (elevation[idx] <= SEA_LEVEL_METERS) continue;
            int outlet = basinAnalysis.outletByCell()[idx];
            if (outlet == Integer.MIN_VALUE) continue;
            BasinStats stats = basinAnalysis.basins().get(outlet);
            if (stats == null || !stats.visible) continue;

            float basinWater = stats.waterLevel - elevation[idx];
            if (basinWater < tuning.lakeMinDepthMeters()) continue;

            float flowGate = clamp01(accumulation[idx] / tuning.minVisibleFlow());
            if (!stats.hasOutlet() && flowGate <= 0.05f && basinWater < 3.0f) continue;
            float visibleDepth = basinWater * (0.35f + 0.65f * flowGate);
            visibleDepth = Math.max(tuning.lakeMinDepthMeters(), visibleDepth);
            lake[idx] = Math.max(lake[idx], visibleDepth);
            waterSurface[idx] = stats.waterLevel;
            // River stamps may connect to a real spillway, but must not replace the stable basin level inside a lake.
            waterSurfacePriority[idx] = 2.0f;

            float visibleDepthBlocks = 1.35f + Math.min(tuning.lakeMaxDepthBlocks() - 1.35f,
                    (float) Math.sqrt(Math.max(0.0f, visibleDepth / Math.max(1.0f, pixelSizeM))) * 2.2f);
            float bedDepth = visibleDepthBlocks * Math.max(1.0f, pixelSizeM);
            adjusted[idx] = Math.min(adjusted[idx], stats.waterLevel - bedDepth);
        }
    }

    private static void carveChannels(
            int i0,
            int j0,
            float[] elevation,
            float[] filledSurface,
            int[] downstream,
            float[] accumulation,
            long[] visibleChannels,
            byte[] strahlerOrder,
            float[] adjusted,
            float[] river,
            float[] waterSurface,
            float[] waterSurfacePriority,
            float[] lake,
            int height,
            int width,
            float pixelSizeM,
            HydrologyTuning tuning) {
        int n = height * width;
        int activeCount = 0;
        for (int index = 0; index < n; index++) {
            if (elevation[index] > SEA_LEVEL_METERS && bitIsSet(visibleChannels, index)) {
                activeCount++;
            }
        }
        if (activeCount == 0) return;

        int[] activeCells = new int[activeCount];
        int[] slotByCell = new int[n];
        int slot = 0;
        for (int index = 0; index < n; index++) {
            if (elevation[index] <= SEA_LEVEL_METERS || !bitIsSet(visibleChannels, index)) continue;
            activeCells[slot] = index;
            slotByCell[index] = slot + 1;
            slot++;
        }

        float[] radius = new float[activeCount];
        float[] depth = new float[activeCount];
        float[] normalizedFlow = new float[activeCount];
        float[] centerRow = new float[activeCount];
        float[] centerCol = new float[activeCount];

        for (slot = 0; slot < activeCount; slot++) {
            int index = activeCells[slot];
            centerRow[slot] = index / width;
            centerCol[slot] = index % width;

            float flow = accumulation[index];
            int down = downstream[index];
            float slope = slopeToDownstream(index, down, filledSurface, width, pixelSizeM);
            float normalized = smoothstep(tuning.rillFlow(), tuning.minVisibleFlow() * 18.0f, flow);
            float highAltitude = smoothstep(650.0f, 2600.0f, elevation[index]);
            float headwater = 1.0f - normalized;

            float hydraulicRadius = tuning.channelMinRadiusPx()
                    + 0.34f * (float) Math.pow(Math.max(1.0f, flow / tuning.rillFlow()), 0.34)
                    + 0.90f * (float) Math.pow(Math.max(0.0f, flow), 0.28);
            hydraulicRadius *= 1.0f - 0.48f * highAltitude * headwater;
            int streamRank = Math.max(1, strahlerOrder[index] & 0xFF);
            hydraulicRadius *= 1.0f + Math.min(0.55f, (streamRank - 1) * 0.11f);
            // Local tiles carry less in-window catchment area than the former large analysis window. Restore the
            // broad, navigable river profile while keeping the same discharge ordering and bounded maximum width.
            hydraulicRadius *= tuning.channelRadiusBoost();
            float minimumRadius = tuning.channelMinRadiusPx() + 0.38f * (float) Math.sqrt(normalized);
            radius[slot] = Math.min(tuning.channelMaxRadiusPx(), Math.max(minimumRadius, hydraulicRadius));

            float depthBlocks = 1.10f + 4.15f * normalized
                    + 0.55f * clamp01(slope * 240.0f);
            depth[slot] = Math.min(tuning.channelMaxDepthBlocks(), depthBlocks) * Math.max(1.0f, pixelSizeM);
            normalizedFlow[slot] = normalized;
        }

        CenterlineGeometry geometry = smoothCenterlineGeometry(
                i0, j0, downstream, accumulation, radius, filledSurface, lake,
                activeCells, slotByCell, centerRow, centerCol, height, width, pixelSizeM, tuning);

        ChannelRasterizer rasterizer = new ChannelRasterizer(height, width);
        for (slot = 0; slot < activeCount; slot++) {
            int index = activeCells[slot];
            int down = downstream[index];
            int downSlot = down >= 0 && down < n ? slotByCell[down] - 1 : -1;
            boolean connectedDownstream = downSlot >= 0;
            float endRow = connectedDownstream ? geometry.row()[downSlot] : geometry.row()[slot];
            float endCol = connectedDownstream ? geometry.col()[downSlot] : geometry.col()[slot];
            float endSurface = connectedDownstream ? filledSurface[down] : filledSurface[index];
            float endRadius = connectedDownstream ? radius[downSlot] : radius[slot];
            float endDepth = connectedDownstream ? depth[downSlot] : depth[slot];
            float endFlow = connectedDownstream ? normalizedFlow[downSlot] : normalizedFlow[slot];
            rasterizer.addSegment(
                    geometry.row()[slot], geometry.col()[slot], endRow, endCol,
                    geometry.tangentRow()[slot], geometry.tangentCol()[slot],
                    connectedDownstream ? geometry.tangentRow()[downSlot] : 0.0f,
                    connectedDownstream ? geometry.tangentCol()[downSlot] : 0.0f,
                    filledSurface[index], endSurface,
                    depth[slot], endDepth, radius[slot], endRadius,
                    normalizedFlow[slot], endFlow);
        }
        rasterizer.apply(adjusted, river, waterSurface, waterSurfacePriority);
    }

    /**
     * Smooth shared drainage nodes, grow low-gradient meanders, then derive Hermite tangents.
     * Geometry arrays are indexed by active channel slot rather than by every DEM cell.
     */
    private static CenterlineGeometry smoothCenterlineGeometry(
            int i0,
            int j0,
            int[] downstream,
            float[] accumulation,
            float[] radius,
            float[] filledSurface,
            float[] lake,
            int[] activeCells,
            int[] slotByCell,
            float[] centerRow,
            float[] centerCol,
            int height,
            int width,
            float pixelSizeM,
            HydrologyTuning tuning) {
        int activeCount = activeCells.length;
        int[] dominantUpstream = new int[activeCount];
        Arrays.fill(dominantUpstream, -1);
        for (int slot = 0; slot < activeCount; slot++) {
            int index = activeCells[slot];
            int down = downstream[index];
            int downSlot = down >= 0 && down < slotByCell.length ? slotByCell[down] - 1 : -1;
            if (downSlot < 0) continue;
            int currentSlot = dominantUpstream[downSlot];
            if (currentSlot < 0 || accumulation[index] > accumulation[activeCells[currentSlot]]) {
                dominantUpstream[downSlot] = slot;
            }
        }

        float[] originalRow = centerRow.clone();
        float[] originalCol = centerCol.clone();
        for (int iteration = 0; iteration < 3; iteration++) {
            float[] sourceRow = centerRow.clone();
            float[] sourceCol = centerCol.clone();
            for (int slot = 0; slot < activeCount; slot++) {
                int index = activeCells[slot];
                int upSlot = dominantUpstream[slot];
                int down = downstream[index];
                int downSlot = down >= 0 && down < slotByCell.length ? slotByCell[down] - 1 : -1;
                if (upSlot < 0 || downSlot < 0) continue;

                float row = sourceRow[slot] * 0.38f
                        + sourceRow[upSlot] * 0.31f + sourceRow[downSlot] * 0.31f;
                float col = sourceCol[slot] * 0.38f
                        + sourceCol[upSlot] * 0.31f + sourceCol[downSlot] * 0.31f;
                setClampedCenter(
                        centerRow, centerCol, slot,
                        originalRow[slot], originalCol[slot], row, col,
                        tuning.channelMaxDisplacementPx(), height, width);
            }
        }

        for (int slot = 0; slot < activeCount; slot++) {
            int index = activeCells[slot];
            int down = downstream[index];
            int downSlot = down >= 0 && down < slotByCell.length ? slotByCell[down] - 1 : -1;
            if (downSlot < 0) continue;
            float dr = centerRow[downSlot] - centerRow[slot];
            float dc = centerCol[downSlot] - centerCol[slot];
            float length = (float) Math.sqrt(dr * dr + dc * dc);
            if (length < EPS) continue;

            float slope = Math.max(0.0f,
                    (filledSurface[index] - filledSurface[down])
                            / (length * Math.max(1.0f, pixelSizeM)));
            float meanderAmplitude = 0.34f * (1.0f - smoothstep(0.0008f, 0.018f, slope));
            meanderAmplitude *= 0.45f + 0.55f * (1.0f - clamp01(accumulation[index] / 8.0f));
            float noise = smoothValueNoise(i0 + centerRow[slot], j0 + centerCol[slot], 10.0f);
            float perpendicularRow = -dc / length;
            float perpendicularCol = dr / length;
            float row = centerRow[slot] + perpendicularRow * noise * meanderAmplitude;
            float col = centerCol[slot] + perpendicularCol * noise * meanderAmplitude;
            setClampedCenter(
                    centerRow, centerCol, slot,
                    originalRow[slot], originalCol[slot], row, col,
                    tuning.channelMaxDisplacementPx(), height, width);
        }

        // Curvature-driven meander migration. The noise pass above only jitters the line, which cannot
        // produce sustained bends; a meander grows because the current drives into the outer bank and the
        // apex migrates along its own curvature. Amplifying the existing offset does that, and the
        // displacement clamp bounds the result, so bends widen without ever leaving their valley.
        float meanderRate = tuning.channelMeanderRate();
        if (meanderRate > 0.0f) {
            // Curvature has to be measured over a meander-length baseline, not between touching cells.
            // Adjacent samples on a long, smooth bend are very nearly collinear, so a one-cell stencil
            // reads almost no curvature and only ever grows single-cell wiggles, which the relaxation
            // then flattens. Walking MEANDER_SPAN cells up and down the chain measures the bend itself.
            // Chain topology is fixed, so this is computed once and reused by every pass.
            int[] upFar = new int[activeCount];
            int[] downFar = new int[activeCount];
            for (int slot = 0; slot < activeCount; slot++) {
                int cursor = slot;
                for (int step = 0; step < MEANDER_SPAN; step++) {
                    int next = dominantUpstream[cursor];
                    if (next < 0) break;
                    cursor = next;
                }
                upFar[slot] = cursor == slot ? -1 : cursor;

                cursor = slot;
                for (int step = 0; step < MEANDER_SPAN; step++) {
                    int down = downstream[activeCells[cursor]];
                    int nextSlot = down >= 0 && down < slotByCell.length ? slotByCell[down] - 1 : -1;
                    if (nextSlot < 0) break;
                    cursor = nextSlot;
                }
                downFar[slot] = cursor == slot ? -1 : cursor;
            }

            for (int iteration = 0; iteration < MEANDER_MIGRATION_PASSES; iteration++) {
                float[] sourceRow = centerRow.clone();
                float[] sourceCol = centerCol.clone();
                for (int slot = 0; slot < activeCount; slot++) {
                    int index = activeCells[slot];

                    // A river does not meander across standing water. Inside a lake the filled surface is
                    // perfectly flat, so the low-gradient gate below reads maximum drive there -- exactly
                    // backwards. Migrating here would drag the channel stamp around the lake bed and cut a
                    // spurious trench across it.
                    if (lake[index] > LAKE_QUIESCENT_DEPTH_M) continue;

                    int down = downstream[index];
                    int downSlot = down >= 0 && down < slotByCell.length ? slotByCell[down] - 1 : -1;
                    int upSpan = upFar[slot];
                    int downSpan = downFar[slot];
                    if (downSlot < 0 || upSpan < 0 || downSpan < 0) continue;

                    float runRow = sourceRow[downSlot] - sourceRow[slot];
                    float runCol = sourceCol[downSlot] - sourceCol[slot];
                    float run = (float) Math.sqrt(runRow * runRow + runCol * runCol);
                    if (run < EPS) continue;

                    // Steep reaches stay incised in bedrock; meandering belongs to low-gradient floors.
                    float slope = Math.max(0.0f,
                            (filledSurface[index] - filledSurface[down])
                                    / (run * Math.max(1.0f, pixelSizeM)));
                    float lowland = 1.0f - smoothstep(0.0008f, 0.018f, slope);
                    if (lowland <= 0.0f) continue;

                    // Bend amplitude scales with the channel, so a trunk river swings wider than a creek.
                    float sizeFactor = 0.55f + 0.45f * clamp01(radius[slot] / 3.0f);
                    float drive = meanderRate * lowland * sizeFactor;

                    // Nucleation: knock the line off centre so there is something to amplify. Without it a
                    // straight valley floor stays straight, because migration scales with curvature.
                    float seed = smoothValueNoise(
                            i0 + sourceRow[slot] * 0.5f, j0 + sourceCol[slot] * 0.5f, 7.0f);
                    float targetRow = sourceRow[slot] - runCol / run * seed * MEANDER_SEED_PX * drive;
                    float targetCol = sourceCol[slot] + runRow / run * seed * MEANDER_SEED_PX * drive;

                    // Discrete curvature over the span stencil: how far this apex sits off the chord joining
                    // its far neighbours. Migrating along it amplifies a real bend instead of inventing one.
                    float curveRow = sourceRow[slot] - (sourceRow[upSpan] + sourceRow[downSpan]) * 0.5f;
                    float curveCol = sourceCol[slot] - (sourceCol[upSpan] + sourceCol[downSpan]) * 0.5f;
                    float curvature = (float) Math.sqrt(curveRow * curveRow + curveCol * curveCol);
                    if (curvature >= EPS) {
                        float step = drive * Math.min(curvature, MEANDER_MAX_STEP_PX);
                        targetRow += curveRow / curvature * step;
                        targetCol += curveCol / curvature * step;
                    }

                    // Then relax back toward the neighbours' chord. Migration alone drives every apex into
                    // the clamp and leaves a sawtooth; relaxation keeps the grown line a smooth curve, and
                    // the balance between the two sets the meander wavelength.
                    float chordRow = (sourceRow[upSpan] + sourceRow[downSpan]) * 0.5f;
                    float chordCol = (sourceCol[upSpan] + sourceCol[downSpan]) * 0.5f;
                    setClampedCenter(
                            centerRow, centerCol, slot,
                            originalRow[slot], originalCol[slot],
                            targetRow + (chordRow - targetRow) * MEANDER_RELAXATION,
                            targetCol + (chordCol - targetCol) * MEANDER_RELAXATION,
                            tuning.channelMaxDisplacementPx(), height, width);
                }
            }
        }

        float[] tangentRow = new float[activeCount];
        float[] tangentCol = new float[activeCount];
        for (int slot = 0; slot < activeCount; slot++) {
            int index = activeCells[slot];
            int upSlot = dominantUpstream[slot];
            int down = downstream[index];
            int downSlot = down >= 0 && down < slotByCell.length ? slotByCell[down] - 1 : -1;
            boolean hasUp = upSlot >= 0;
            boolean hasDown = downSlot >= 0;
            if (hasUp && hasDown) {
                tangentRow[slot] = (centerRow[downSlot] - centerRow[upSlot]) * 0.50f;
                tangentCol[slot] = (centerCol[downSlot] - centerCol[upSlot]) * 0.50f;
            } else if (hasDown) {
                tangentRow[slot] = centerRow[downSlot] - centerRow[slot];
                tangentCol[slot] = centerCol[downSlot] - centerCol[slot];
            } else if (hasUp) {
                tangentRow[slot] = centerRow[slot] - centerRow[upSlot];
                tangentCol[slot] = centerCol[slot] - centerCol[upSlot];
            }
            clampVectorLength(tangentRow, tangentCol, slot, 1.35f);
        }
        return new CenterlineGeometry(centerRow, centerCol, tangentRow, tangentCol);
    }

    private static void setClampedCenter(
            float[] rows,
            float[] cols,
            int index,
            float originRow,
            float originCol,
            float row,
            float col,
            float maximumDistance,
            int height,
            int width) {
        float dr = row - originRow;
        float dc = col - originCol;
        float length = (float) Math.sqrt(dr * dr + dc * dc);
        if (length > maximumDistance && length >= EPS) {
            float scale = maximumDistance / length;
            row = originRow + dr * scale;
            col = originCol + dc * scale;
        }
        rows[index] = Math.max(0.0f, Math.min(height - 1.0f, row));
        cols[index] = Math.max(0.0f, Math.min(width - 1.0f, col));
    }

    private static void clampVectorLength(float[] rows, float[] cols, int index, float maximumLength) {
        float row = rows[index];
        float col = cols[index];
        float length = (float) Math.sqrt(row * row + col * col);
        if (length <= maximumLength || length < EPS) return;
        float scale = maximumLength / length;
        rows[index] = row * scale;
        cols[index] = col * scale;
    }

    private static float smoothValueNoise(float row, float col, float spacing) {
        float y = row / spacing;
        float x = col / spacing;
        int y0 = (int) Math.floor(y);
        int x0 = (int) Math.floor(x);
        float fy = smoothUnit(y - y0);
        float fx = smoothUnit(x - x0);
        float n00 = hashNoise(y0, x0);
        float n01 = hashNoise(y0, x0 + 1);
        float n10 = hashNoise(y0 + 1, x0);
        float n11 = hashNoise(y0 + 1, x0 + 1);
        float top = n00 + (n01 - n00) * fx;
        float bottom = n10 + (n11 - n10) * fx;
        return top + (bottom - top) * fy;
    }

    private static float hashNoise(int row, int col) {
        long value = (long) row * 0x9E3779B97F4A7C15L ^ (long) col * 0xC2B2AE3D27D4EB4FL;
        value ^= value >>> 30;
        value *= 0xBF58476D1CE4E5B9L;
        value ^= value >>> 27;
        value *= 0x94D049BB133111EBL;
        value ^= value >>> 31;
        return ((value >>> 40) / (float) (1 << 24)) * 2.0f - 1.0f;
    }

    private static float smoothUnit(float value) {
        return value * value * (3.0f - 2.0f * value);
    }

    private static float slopeToDownstream(int idx, int down, float[] filledSurface, int width, float pixelSizeM) {
        if (down < 0) return 0.001f;
        int r = idx / width, c = idx - r * width;
        int dr = Math.abs(down / width - r);
        int dc = Math.abs(down % width - c);
        float dist = (dr + dc == 2 ? 1.41421356f : 1.0f) * Math.max(1.0f, pixelSizeM);
        return Math.max(0.00005f, (filledSurface[idx] - filledSurface[down]) / dist);
    }

    private static final class ChannelRasterizer {
        private final int height;
        private final int width;
        private final int cells;
        private final int[] sourceByCell;
        private float[] seedRow = new float[1024];
        private float[] seedCol = new float[1024];
        private float[] seedSurface = new float[1024];
        private float[] seedDepth = new float[1024];
        private float[] seedRadius = new float[1024];
        private float[] seedFlow = new float[1024];
        private int seedCount;

        ChannelRasterizer(int height, int width) {
            this.height = height;
            this.width = width;
            this.cells = Math.multiplyExact(height, width);
            this.sourceByCell = new int[cells];
            Arrays.fill(sourceByCell, -1);
        }

        void addSegment(
                float startRow,
                float startCol,
                float endRow,
                float endCol,
                float startTangentRow,
                float startTangentCol,
                float endTangentRow,
                float endTangentCol,
                float startSurface,
                float endSurface,
                float startDepthM,
                float endDepthM,
                float startRadiusPx,
                float endRadiusPx,
                float startNormalizedFlow,
                float endNormalizedFlow) {
            float dr = endRow - startRow;
            float dc = endCol - startCol;
            float distance = (float) Math.sqrt(dr * dr + dc * dc);
            int samples = Math.max(1, (int) Math.ceil(distance / CHANNEL_SAMPLE_STEP_PX));
            for (int sample = 0; sample <= samples; sample++) {
                float t = sample / (float) samples;
                float t2 = t * t;
                float t3 = t2 * t;
                float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
                float h10 = t3 - 2.0f * t2 + t;
                float h01 = -2.0f * t3 + 3.0f * t2;
                float h11 = t3 - t2;
                float row = h00 * startRow + h10 * startTangentRow + h01 * endRow + h11 * endTangentRow;
                float col = h00 * startCol + h10 * startTangentCol + h01 * endCol + h11 * endTangentCol;
                addSeed(
                        row, col,
                        startSurface + (endSurface - startSurface) * t,
                        startDepthM + (endDepthM - startDepthM) * t,
                        startRadiusPx + (endRadiusPx - startRadiusPx) * t,
                        startNormalizedFlow + (endNormalizedFlow - startNormalizedFlow) * t);
            }
        }

        private void addSeed(
                float row,
                float col,
                float surface,
                float depth,
                float radius,
                float flow) {
            int cellRow = Math.max(0, Math.min(height - 1, Math.round(row)));
            int cellCol = Math.max(0, Math.min(width - 1, Math.round(col)));
            int cell = cellRow * width + cellCol;
            int existing = sourceByCell[cell];
            float score = radius * (0.25f + flow);
            if (existing >= 0) {
                float existingScore = seedRadius[existing] * (0.25f + seedFlow[existing]);
                if (score <= existingScore) return;
                seedRow[existing] = row;
                seedCol[existing] = col;
                seedSurface[existing] = surface;
                seedDepth[existing] = depth;
                seedRadius[existing] = radius;
                seedFlow[existing] = flow;
                return;
            }
            ensureSeedCapacity(seedCount + 1);
            int slot = seedCount++;
            sourceByCell[cell] = slot;
            seedRow[slot] = row;
            seedCol[slot] = col;
            seedSurface[slot] = surface;
            seedDepth[slot] = depth;
            seedRadius[slot] = radius;
            seedFlow[slot] = flow;
        }

        void apply(
                float[] adjusted,
                float[] river,
                float[] waterSurface,
                float[] waterSurfacePriority) {
            if (seedCount == 0) return;
            float[] cost = new float[cells];
            Arrays.fill(cost, Float.POSITIVE_INFINITY);
            VariableRadiusQueue queue = new VariableRadiusQueue(cells, cost);
            for (int cell = 0; cell < cells; cell++) {
                int source = sourceByCell[cell];
                if (source < 0) continue;
                int row = cell / width;
                int col = cell - row * width;
                float dr = row - seedRow[source];
                float dc = col - seedCol[source];
                cost[cell] = (float) Math.sqrt(dr * dr + dc * dc)
                        / Math.max(0.5f, seedRadius[source]);
                queue.offerOrDecrease(cell);
            }

            while (!queue.isEmpty()) {
                int cell = queue.removeMin();
                int source = sourceByCell[cell];
                float radius = Math.max(0.5f, seedRadius[source]);
                float maximumCost = 1.0f + 0.5f / radius;
                if (cost[cell] > maximumCost + EPS) continue;
                int row = cell / width;
                int col = cell - row * width;
                for (int direction = 0; direction < DR.length; direction++) {
                    int nr = row + DR[direction];
                    int nc = col + DC[direction];
                    if (nr < 0 || nr >= height || nc < 0 || nc >= width) continue;
                    int neighbour = nr * width + nc;
                    float candidate = cost[cell] + DIST[direction] / radius;
                    int currentSource = sourceByCell[neighbour];
                    if (candidate + EPS < cost[neighbour]
                            || (Math.abs(candidate - cost[neighbour]) <= EPS
                            && (currentSource < 0 || source < currentSource))) {
                        cost[neighbour] = candidate;
                        sourceByCell[neighbour] = source;
                        queue.offerOrDecrease(neighbour);
                    }
                }
            }

            for (int cell = 0; cell < cells; cell++) {
                int source = sourceByCell[cell];
                if (source < 0) continue;
                float radius = Math.max(0.5f, seedRadius[source]);
                float normalizedDistance = cost[cell];
                if (normalizedDistance > 1.0f + 0.5f / radius) continue;
                float x = clamp01(1.0f - normalizedDistance * radius / (radius + 0.35f));
                float crossSection = smoothUnit(x);
                if (crossSection <= EPS) continue;
                float targetBed = seedSurface[source] - seedDepth[source];
                float bedBlend = smoothUnit(crossSection);
                float localBed = adjusted[cell] + (targetBed - adjusted[cell]) * bedBlend;
                adjusted[cell] = Math.min(adjusted[cell], localBed);
                float centreWaterLoad = 0.08f + 0.92f * seedFlow[source];
                river[cell] = Math.max(river[cell], centreWaterLoad * crossSection);
                if (crossSection > waterSurfacePriority[cell]) {
                    waterSurface[cell] = seedSurface[source];
                    waterSurfacePriority[cell] = crossSection;
                }
            }
        }

        private void ensureSeedCapacity(int required) {
            if (required <= seedRadius.length) return;
            int size = Math.max(required, seedRadius.length + (seedRadius.length >>> 1));
            seedRow = Arrays.copyOf(seedRow, size);
            seedCol = Arrays.copyOf(seedCol, size);
            seedSurface = Arrays.copyOf(seedSurface, size);
            seedDepth = Arrays.copyOf(seedDepth, size);
            seedRadius = Arrays.copyOf(seedRadius, size);
            seedFlow = Arrays.copyOf(seedFlow, size);
        }
    }

    private static final class VariableRadiusQueue {
        private final int[] heap;
        private final int[] position;
        private final float[] priorities;
        private int size;

        VariableRadiusQueue(int cells, float[] priorities) {
            this.heap = new int[cells];
            this.position = new int[cells];
            Arrays.fill(position, -1);
            this.priorities = priorities;
        }

        boolean isEmpty() {
            return size == 0;
        }

        void offerOrDecrease(int value) {
            int current = position[value];
            if (current == -2) return;
            if (current < 0) {
                current = size++;
                heap[current] = value;
                position[value] = current;
            }
            bubbleUp(current);
        }

        int removeMin() {
            int result = heap[0];
            position[result] = -2;
            int replacement = heap[--size];
            if (size > 0) {
                heap[0] = replacement;
                position[replacement] = 0;
                bubbleDown(0);
            }
            return result;
        }

        private void bubbleUp(int start) {
            int positionIndex = start;
            int value = heap[positionIndex];
            while (positionIndex > 0) {
                int parent = (positionIndex - 1) >>> 1;
                if (compare(heap[parent], value) <= 0) break;
                heap[positionIndex] = heap[parent];
                position[heap[positionIndex]] = positionIndex;
                positionIndex = parent;
            }
            heap[positionIndex] = value;
            position[value] = positionIndex;
        }

        private void bubbleDown(int start) {
            int positionIndex = start;
            int value = heap[positionIndex];
            while (true) {
                int left = positionIndex * 2 + 1;
                if (left >= size) break;
                int right = left + 1;
                int child = right < size && compare(heap[right], heap[left]) < 0 ? right : left;
                if (compare(value, heap[child]) <= 0) break;
                heap[positionIndex] = heap[child];
                position[heap[positionIndex]] = positionIndex;
                positionIndex = child;
            }
            heap[positionIndex] = value;
            position[value] = positionIndex;
        }

        private int compare(int first, int second) {
            int byPriority = Float.compare(priorities[first], priorities[second]);
            return byPriority != 0 ? byPriority : Integer.compare(first, second);
        }
    }

    /**
     * Soften over-cut cells near a river without ever pulling a bank farther downward. Detailed terrain later restores
     * the navigable centre depth using the projected water field, while this pass removes native-grid stair steps.
     */
    private static void softenChannelBanks(float[] adjusted, float[] river, int height, int width) {
        for (int pass = 0; pass < 2; pass++) {
            float[] src = adjusted.clone();
            for (int r = 1; r < height - 1; r++) {
                for (int c = 1; c < width - 1; c++) {
                    int idx = r * width + c;
                    if (river[idx] < 0.012f) continue;
                    float sum = 0.0f;
                    float weight = 0.0f;
                    for (int k = 0; k < 8; k++) {
                        int ni = (r + DR[k]) * width + (c + DC[k]);
                        float w = 1.0f / DIST[k];
                        sum += src[ni] * w;
                        weight += w;
                    }
                    float avg = sum / Math.max(EPS, weight);
                    if (avg <= src[idx]) continue;
                    float bankPosition = clamp01(river[idx] / 0.34f);
                    float bankBand = 4.0f * bankPosition * (1.0f - bankPosition);
                    adjusted[idx] = src[idx] + (avg - src[idx]) * (0.13f * bankBand);
                }
            }
        }
    }

    private static byte quantizeUnit(float value) {
        return (byte) Math.round(clamp01(value) * 255.0f);
    }

    private static float decodeUnit(byte value) {
        return (value & 0xFF) / 255.0f;
    }

    private static long[] newBitSet(int size) {
        return new long[(size + Long.SIZE - 1) >>> 6];
    }

    private static boolean bitIsSet(long[] bits, int index) {
        return (bits[index >>> 6] & (1L << (index & 63))) != 0L;
    }

    private static void bitSet(long[] bits, int index) {
        bits[index >>> 6] |= 1L << (index & 63);
    }

    private static float clamp(float minimum, float maximum, float value) {
        if (value < minimum) return minimum;
        if (value > maximum) return maximum;
        return value;
    }

    private static float clamp01(float v) {
        if (v < 0.0f) return 0.0f;
        if (v > 1.0f) return 1.0f;
        return v;
    }

    private static float smoothstep(float edge0, float edge1, float value) {
        if (value <= edge0) return 0.0f;
        if (value >= edge1) return 1.0f;
        float t = (value - edge0) / (edge1 - edge0);
        return t * t * (3.0f - 2.0f * t);
    }

    /** Primitive min-heap: avoids allocating one Node object per hydrology cell. */
    private static final class IntMinHeap {
        private final float[] priorities;
        private final int maximumSize;
        private int[] heap;
        private int size;

        IntMinHeap(float[] priorities, int maximumSize, int height, int width) {
            this.priorities = priorities;
            this.maximumSize = maximumSize;
            int perimeterEstimate = Math.max(1024, 4 * (height + width));
            this.heap = new int[Math.min(maximumSize, perimeterEstimate)];
        }

        boolean isEmpty() {
            return size == 0;
        }

        void add(int index) {
            ensureCapacity(size + 1);
            int position = size++;
            while (position > 0) {
                int parent = (position - 1) >>> 1;
                int parentIndex = heap[parent];
                if (compare(parentIndex, index) <= 0) break;
                heap[position] = parentIndex;
                position = parent;
            }
            heap[position] = index;
        }

        int poll() {
            if (size == 0) throw new IllegalStateException("Cannot poll an empty heap");
            int result = heap[0];
            int replacement = heap[--size];
            if (size == 0) return result;

            int position = 0;
            int half = size >>> 1;
            while (position < half) {
                int left = (position << 1) + 1;
                int right = left + 1;
                int child = left;
                if (right < size && compare(heap[right], heap[left]) < 0) child = right;
                if (compare(replacement, heap[child]) <= 0) break;
                heap[position] = heap[child];
                position = child;
            }
            heap[position] = replacement;
            return result;
        }

        private int compare(int first, int second) {
            int byPriority = Float.compare(priorities[first], priorities[second]);
            if (byPriority != 0) return byPriority;
            // Row-major index ordering is identical to global-I/global-J ordering inside one fixed window.
            return Integer.compare(first, second);
        }

        private void ensureCapacity(int required) {
            if (required <= heap.length) return;
            if (required > maximumSize) throw new IllegalStateException("Hydrology heap exceeded grid size");
            int grown = heap.length + Math.max(1024, heap.length >>> 1);
            int newLength = Math.min(maximumSize, Math.max(required, grown));
            heap = Arrays.copyOf(heap, newLength);
        }
    }

    private static final class BasinStats {
        private final int outlet;
        private int cellCount;
        private int wetlandCells;
        private float maxDepth;
        private float maxAccumulation;
        private float spillLevel = Float.NEGATIVE_INFINITY;
        private float temperatureSum;
        private float precipitationSum;
        private float precipitationCvSum;
        private float retainedRunoff;
        private float retainedEligibleRunoff;
        private float waterLevel;
        private boolean visible;
        private boolean reachesSpillway;

        BasinStats(int outlet) {
            this.outlet = outlet;
        }

        void observe(
                float filledSurface,
                float depth,
                float accumulation,
                float sourceEligibleAccumulation,
                float temperature,
                float precipitation,
                float precipitationCv,
                byte hydrologyClass) {
            cellCount++;
            if (hydrologyClass == HYDROLOGY_CLASS_WETLAND) wetlandCells++;
            maxDepth = Math.max(maxDepth, depth);
            maxAccumulation = Math.max(maxAccumulation, accumulation);
            spillLevel = Math.max(spillLevel, filledSurface);
            temperatureSum += temperature;
            precipitationSum += Math.max(0.0f, precipitation);
            precipitationCvSum += Math.max(0.0f, precipitationCv);
            retainedRunoff = Math.max(retainedRunoff, Math.max(0.0f, accumulation));
            retainedEligibleRunoff = Math.max(
                    retainedEligibleRunoff,
                    Math.max(0.0f, sourceEligibleAccumulation));
        }

        void finish(HydrologyTuning tuning) {
            if (cellCount <= 0 || !Float.isFinite(spillLevel)) return;
            float inverseCount = 1.0f / cellCount;
            float meanTemperature = temperatureSum * inverseCount;
            float meanPrecipitation = precipitationSum * inverseCount;
            float meanPrecipitationCv = precipitationCvSum * inverseCount;
            float wetlandFraction = wetlandCells * inverseCount;

            float precipitationSupply = clamp01((meanPrecipitation - 250.0f) / 1150.0f);
            float catchmentScale = tuning.minVisibleFlow() * Math.max(1.0f, (float) Math.sqrt(cellCount));
            float inflowSupply = clamp01(maxAccumulation / Math.max(0.02f, catchmentScale));
            float supply = 0.55f * precipitationSupply + 0.45f * inflowSupply
                    + 0.12f * wetlandFraction;

            float loss = warmClimateLakeEvaporationLoss(
                    meanTemperature, meanPrecipitation, meanPrecipitationCv);
            float balance = supply - loss;

            reachesSpillway = hasOutlet() && balance >= tuning.lakeMinSpillingBalance();
            if (reachesSpillway) {
                waterLevel = spillLevel;
            } else {
                float retainedFraction = clamp(
                        tuning.lakeMinRetainedFraction(),
                        0.94f,
                        0.52f + balance * 0.72f);
                float dropFraction = Math.min(
                        tuning.lakeMaxEndorheicDropFraction(),
                        1.0f - retainedFraction);
                waterLevel = spillLevel - maxDepth * dropFraction;
            }

            float remainingDepth = maxDepth - Math.max(0.0f, spillLevel - waterLevel);
            visible = remainingDepth >= tuning.lakeMinDepthMeters()
                    && (cellCount >= MIN_LAKE_CELLS
                    || remainingDepth >= 1.25f
                    || maxAccumulation >= tuning.minVisibleFlow());
        }

        boolean hasOutlet() {
            return outlet >= 0;
        }

        boolean reachesSpillway() {
            return reachesSpillway && hasOutlet();
        }
    }

    private record PriorityFlood(float[] filledSurface, int[] downstream, int[] order, int orderSize) {}

    private record RunoffFields(float[] total, float[] sourceEligible) {}

    private record LakeBasinAnalysis(
            int[] outletByCell,
            Map<Integer, BasinStats> basins) {}

    private record CenterlineGeometry(
            float[] row,
            float[] col,
            float[] tangentRow,
            float[] tangentCol) {}

    public record RiverResult(float[] adjustedElevation, float[] riverStrength, float[] lakeDepth,
                              float[] waterSurface, int height, int width) {
        static RiverResult empty(float[] elevation, int height, int width) {
            int n = height * width;
            float[] water = new float[n];
            Arrays.fill(water, Float.NaN);
            return new RiverResult(elevation.clone(), new float[n], new float[n], water, height, width);
        }

        /** Crop only final elevation. River/lake/water arrays remain in the analysis window. */
        public float[] cropAdjustedElevation(int row0, int col0, int cropHeight, int cropWidth) {
            return cropArray(adjustedElevation, width, row0, col0, cropHeight, cropWidth);
        }

        private static float[] cropArray(float[] src, int srcWidth, int row0, int col0, int cropHeight, int cropWidth) {
            float[] out = new float[cropHeight * cropWidth];
            int srcHeight = src.length / srcWidth;
            for (int r = 0; r < cropHeight; r++) {
                int sr = Math.max(0, Math.min(srcHeight - 1, row0 + r));
                for (int c = 0; c < cropWidth; c++) {
                    int sc = Math.max(0, Math.min(srcWidth - 1, col0 + c));
                    out[r * cropWidth + c] = src[sr * srcWidth + sc];
                }
            }
            return out;
        }
    }
}
