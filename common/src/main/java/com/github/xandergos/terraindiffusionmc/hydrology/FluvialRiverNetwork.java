package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeCatalog;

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
    private static final float SEA_LEVEL_METERS = 0.0f;
    private static final float MIN_VISIBLE_FLOW = 0.18f;
    private static final float RILL_FLOW = 0.08f;
    private static final float FLATLAND_START_FLOW = 1.65f;
    private static final float FLAT_RELIEF_METERS = 10.0f;
    private static final float HIGH_RELIEF_METERS = 72.0f;
    private static final int FLATLAND_MIN_UPSTREAM_LENGTH_PX = 30;
    private static final int FLAT_HEADWATER_SPACING_MIN_PX = 8;
    private static final int FLAT_HEADWATER_SPACING_MAX_PX = 18;

    private static final float LAKE_MIN_DEPTH_M = 0.75f;
    private static final float LAKE_LEVEL_EPSILON_M = 0.10f;
    private static final int DESERT_LARGE_LAKE_MIN_CELLS = 24;
    private static final float DESERT_LARGE_LAKE_MIN_DEPTH_M = 4.5f;
    private static final float DESERT_LARGE_LAKE_MIN_FLOW = 1.8f;
    private static final float DESERT_LAKE_SHORE_FRACTION = 0.28f;
    private static final float MAX_LAKE_DEPTH_BLOCKS = 8.0f;

    private static final float MIN_CHANNEL_RADIUS_PX = 0.26f;
    private static final float MAX_CHANNEL_RADIUS_PX = 8.0f;
    private static final float MAX_CHANNEL_DEPTH_BLOCKS = 6.0f;
    private static final float CHANNEL_SAMPLE_STEP_PX = 0.20f;
    private static final float MAX_CENTERLINE_DISPLACEMENT_PX = 0.48f;
    private static final float EPS = 1e-5f;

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
        int n = height * width;
        if (elevation.length != n) {
            throw new IllegalArgumentException("elevation length does not match grid shape");
        }
        if (sourceBiomes != null && sourceBiomes.length != n) {
            throw new IllegalArgumentException("source biome length does not match grid shape");
        }
        if (height <= 2 || width <= 2) {
            return RiverResult.empty(elevation, height, width);
        }

        PriorityFlood flood = runPriorityFlood(i0, j0, elevation, height, width);
        RunoffFields runoff = accumulateRunoff(
                elevation, climate, sourceBiomes,
                flood.downstream, flood.order, flood.orderSize,
                height, width, pixelSizeM);
        LakeBasinAnalysis basins = analyzeLakeBasins(
                elevation, flood.filledSurface, flood.downstream, flood.order, flood.orderSize,
                runoff.total(), sourceBiomes, height, width);
        boolean[] visibleChannels = selectVisibleChannels(
                elevation, flood.downstream, flood.order, flood.orderSize,
                runoff.total(), runoff.sourceEligible(), sourceBiomes,
                basins.forcedOutletStarts(), height, width);

        float[] adjustedElevation = elevation.clone();
        float[] river = new float[n];
        float[] lake = new float[n];
        float[] waterSurface = new float[n];
        float[] waterSurfacePriority = new float[n];
        Arrays.fill(waterSurface, Float.NaN);

        carveLakes(elevation, flood.filledSurface, runoff.total(), sourceBiomes, basins,
                adjustedElevation, lake, waterSurface, waterSurfacePriority, height, width, pixelSizeM);
        carveChannels(
                i0, j0, elevation, flood.filledSurface, flood.downstream, runoff.total(), visibleChannels,
                adjustedElevation, river, waterSurface, waterSurfacePriority,
                height, width, pixelSizeM);
        softenChannelBanks(adjustedElevation, river, height, width);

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
        boolean[] visited = new boolean[n];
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
                if (visited[idx]) continue;
                visited[idx] = true;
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
                if (visited[ni]) continue;
                visited[ni] = true;
                downstream[ni] = idx;
                filled[ni] = Math.max(elevation[ni], filled[idx]);
                queue.add(ni);
            }
        }

        return new PriorityFlood(filled, downstream, order, orderSize);
    }

    private static RunoffFields accumulateRunoff(
            float[] elevation,
            float[] climate,
            short[] sourceBiomes,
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
            total[idx] = local;
            if (sourceBiomes == null || biomeCanSourceRiver(sourceBiomes[idx])) {
                sourceEligible[idx] = local;
            }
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
            short[] sourceBiomes,
            int height,
            int width) {
        int n = height * width;
        int[] outletByCell = new int[n];
        Arrays.fill(outletByCell, Integer.MIN_VALUE);
        Map<Integer, BasinStats> basinStats = new HashMap<>();

        for (int oi = 0; oi < orderSize; oi++) {
            int idx = order[oi];
            float depth = filledSurface[idx] - elevation[idx];
            if (elevation[idx] <= SEA_LEVEL_METERS || depth < LAKE_MIN_DEPTH_M) continue;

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
            short biome = sourceBiomes != null ? sourceBiomes[idx] : TerrainBiomeCatalog.PLAINS;
            stats.observe(idx, depth, accumulation[idx], biome);
        }

        boolean[] forcedOutletStarts = new boolean[n];
        boolean[] outletCorridor = new boolean[n];
        for (BasinStats stats : basinStats.values()) {
            stats.finish();
            if (!stats.visible || stats.outlet < 0 || stats.outlet >= n) continue;

            // Every visible lake with an outlet creates a channel. Desert lakes only reach this point when large.
            forcedOutletStarts[stats.outlet] = true;
            int down = downstream[stats.outlet];
            if (down >= 0 && down < n) forcedOutletStarts[down] = true;

            // Retain a one-cell hydraulic connection through heavily reduced desert lake shorelines.
            int cursor = stats.dominantCell;
            int guard = 0;
            while (cursor >= 0 && cursor < n && guard++ < n) {
                if (outletByCell[cursor] != stats.outlet) break;
                outletCorridor[cursor] = true;
                int next = downstream[cursor];
                if (next < 0 || next == cursor) break;
                cursor = next;
            }
        }
        return new LakeBasinAnalysis(outletByCell, basinStats, forcedOutletStarts, outletCorridor);
    }

    /**
     * Start channels late on flat terrain, then preserve them downstream once established. Candidate headwaters on
     * plains are spatially de-duplicated by hydraulic score, so short parallel rills collapse into the dominant local
     * drainage line. Jungle, swamp and mangrove biomes deliberately bypass this clamping.
     */
    private static boolean[] selectVisibleChannels(
            float[] elevation,
            int[] downstream,
            int[] order,
            int orderSize,
            float[] totalAccumulation,
            float[] sourceEligibleAccumulation,
            short[] sourceBiomes,
            boolean[] forcedOutletStarts,
            int height,
            int width) {
        int n = elevation.length;
        boolean[] selectedStarts = new boolean[n];
        boolean[] visible = new boolean[n];
        int[] longestUpstream = longestUpstreamLengths(downstream, order, orderSize);
        float[] relief = new float[n];

        long[] flatCandidates = new long[Math.max(256, n / 256)];
        int flatCandidateCount = 0;
        for (int idx = 0; idx < n; idx++) {
            if (elevation[idx] <= SEA_LEVEL_METERS) continue;
            short biome = sourceBiomes != null ? sourceBiomes[idx] : TerrainBiomeCatalog.PLAINS;
            float reliefFactor = localReliefFactor(idx, elevation, height, width);
            relief[idx] = reliefFactor;

            if (forcedOutletStarts != null && forcedOutletStarts[idx]) {
                selectedStarts[idx] = true;
                continue;
            }

            boolean unclamped = biomeSkipsFlatlandClamping(biome);
            float startFlow = unclamped
                    ? RILL_FLOW * 0.72f
                    : RILL_FLOW + (FLATLAND_START_FLOW - RILL_FLOW) * (1.0f - reliefFactor);
            int minimumLength = unclamped ? 0 : Math.round(
                    FLATLAND_MIN_UPSTREAM_LENGTH_PX * (1.0f - reliefFactor));
            boolean candidate = biomeCanSourceRiver(biome)
                    && sourceEligibleAccumulation[idx] >= startFlow
                    && longestUpstream[idx] >= minimumLength;
            if (!candidate) continue;

            if (unclamped || reliefFactor >= 0.58f) {
                selectedStarts[idx] = true;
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
        if (forcedOutletStarts != null) {
            for (int idx = 0; idx < n; idx++) {
                if (forcedOutletStarts[idx]) {
                    suppressNearbyHeadwaters(blocked, idx, 7, height, width);
                }
            }
        }
        Arrays.sort(flatCandidates, 0, flatCandidateCount);
        for (int candidateIndex = flatCandidateCount - 1; candidateIndex >= 0; candidateIndex--) {
            int idx = (int) flatCandidates[candidateIndex];
            if (blocked[idx] != 0) continue;
            selectedStarts[idx] = true;
            int radius = Math.round(FLAT_HEADWATER_SPACING_MAX_PX
                    - relief[idx] * (FLAT_HEADWATER_SPACING_MAX_PX - FLAT_HEADWATER_SPACING_MIN_PX));
            suppressNearbyHeadwaters(blocked, idx, radius, height, width);
        }

        boolean[] established = selectedStarts.clone();
        for (int oi = orderSize - 1; oi >= 0; oi--) {
            int idx = order[oi];
            if (elevation[idx] <= SEA_LEVEL_METERS || !established[idx]) continue;
            visible[idx] = true;
            int down = downstream[idx];
            if (down >= 0 && down < n) {
                // Desert and badlands cannot start a river, but never interrupt one that already exists.
                established[down] = true;
            }
        }
        return visible;
    }

    private static long packPositiveFloatAndIndex(float score, int index) {
        long scoreBits = Float.floatToRawIntBits(Math.max(0.0f, score)) & 0xFFFFFFFFL;
        return (scoreBits << 32) | (index & 0xFFFFFFFFL);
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
            int width) {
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
        return smoothstep(FLAT_RELIEF_METERS, HIGH_RELIEF_METERS, maximum - minimum);
    }

    private static boolean biomeCanSourceRiver(short biome) {
        return biome != TerrainBiomeCatalog.BADLANDS
                && biome != TerrainBiomeCatalog.ERODED_BADLANDS
                && biome != TerrainBiomeCatalog.WOODED_BADLANDS
                && biome != TerrainBiomeCatalog.DESERT;
    }

    private static boolean biomeSkipsFlatlandClamping(short biome) {
        return biome == TerrainBiomeCatalog.JUNGLE
                || biome == TerrainBiomeCatalog.SPARSE_JUNGLE
                || biome == TerrainBiomeCatalog.BAMBOO_JUNGLE
                || biome == TerrainBiomeCatalog.SWAMP
                || biome == TerrainBiomeCatalog.MANGROVE_SWAMP;
    }

    private static boolean isDesert(short biome) {
        return biome == TerrainBiomeCatalog.DESERT;
    }

    private static float localRunoff(int idx, float elevationM, float[] climate, int n) {
        if (climate == null || climate.length < 4 * n) {
            float altitude = Math.max(0.0f, elevationM);
            return 0.35f + 0.45f * clamp01(altitude / 2500.0f);
        }
        float temp = climate[idx];
        float precipMm = Math.max(0.0f, climate[2 * n + idx]);
        float precipCv = Math.max(0.0f, climate[3 * n + idx]);
        float altitude = Math.max(0.0f, elevationM);

        float wetness = precipMm / 1000.0f;
        float runoffCoefficient = 0.18f + 0.28f * clamp01((precipMm - 350.0f) / 1650.0f);
        runoffCoefficient += 0.10f * clamp01(altitude / 3000.0f);
        runoffCoefficient += temp < 2.0f ? 0.08f : 0.0f;
        runoffCoefficient *= 1.0f + 0.18f * clamp01(precipCv / 120.0f);
        return Math.max(0.035f, wetness * runoffCoefficient);
    }

    private static void carveLakes(
            float[] elevation,
            float[] filledSurface,
            float[] accumulation,
            short[] sourceBiomes,
            LakeBasinAnalysis basinAnalysis,
            float[] adjusted,
            float[] lake,
            float[] waterSurface,
            float[] waterSurfacePriority,
            int height,
            int width,
            float pixelSizeM) {
        int n = height * width;
        for (int idx = 0; idx < n; idx++) {
            if (elevation[idx] <= SEA_LEVEL_METERS) continue;
            int outlet = basinAnalysis.outletByCell()[idx];
            if (outlet == Integer.MIN_VALUE) continue;
            BasinStats stats = basinAnalysis.basins().get(outlet);
            if (stats == null || !stats.visible) continue;

            float basinWater = filledSurface[idx] - elevation[idx];
            if (basinWater < LAKE_MIN_DEPTH_M) continue;
            short biome = sourceBiomes != null ? sourceBiomes[idx] : TerrainBiomeCatalog.PLAINS;
            boolean desertCell = isDesert(biome);
            if (desertCell) {
                float innerShoreThreshold = Math.max(2.25f, stats.maxDepth * DESERT_LAKE_SHORE_FRACTION);
                if (basinWater < innerShoreThreshold && !basinAnalysis.outletCorridor()[idx]) continue;
            }

            float flowGate = clamp01(accumulation[idx] / MIN_VISIBLE_FLOW);
            if (!stats.hasOutlet() && flowGate <= 0.05f && basinWater < 3.0f) continue;
            float visibleDepth = basinWater * (0.35f + 0.65f * flowGate);
            if (desertCell) {
                visibleDepth *= basinAnalysis.outletCorridor()[idx] ? 0.55f : 0.42f;
                visibleDepth = Math.max(LAKE_MIN_DEPTH_M, visibleDepth);
            }
            lake[idx] = Math.max(lake[idx], visibleDepth);
            waterSurface[idx] = filledSurface[idx];
            // River stamps may connect to the outlet, but must not replace the stable basin level inside a lake.
            waterSurfacePriority[idx] = 2.0f;

            float visibleDepthBlocks = 1.35f + Math.min(MAX_LAKE_DEPTH_BLOCKS - 1.35f,
                    (float) Math.sqrt(Math.max(0.0f, visibleDepth / Math.max(1.0f, pixelSizeM))) * 2.2f);
            float bedDepth = visibleDepthBlocks * Math.max(1.0f, pixelSizeM);
            adjusted[idx] = Math.min(adjusted[idx], filledSurface[idx] - bedDepth);
        }
    }

    private static void carveChannels(
            int i0,
            int j0,
            float[] elevation,
            float[] filledSurface,
            int[] downstream,
            float[] accumulation,
            boolean[] visibleChannels,
            float[] adjusted,
            float[] river,
            float[] waterSurface,
            float[] waterSurfacePriority,
            int height,
            int width,
            float pixelSizeM) {
        int n = height * width;
        float[] radius = new float[n];
        float[] depth = new float[n];
        float[] normalizedFlow = new float[n];
        float[] centerRow = new float[n];
        float[] centerCol = new float[n];

        for (int idx = 0; idx < n; idx++) {
            centerRow[idx] = idx / width;
            centerCol[idx] = idx % width;
            if (elevation[idx] <= SEA_LEVEL_METERS || !visibleChannels[idx]) continue;

            float flow = accumulation[idx];
            int down = downstream[idx];
            float slope = slopeToDownstream(idx, down, filledSurface, width, pixelSizeM);
            float normalized = smoothstep(RILL_FLOW, MIN_VISIBLE_FLOW * 18.0f, flow);
            float highAltitude = smoothstep(650.0f, 2600.0f, elevation[idx]);
            float headwater = 1.0f - normalized;

            float hydraulicRadius = MIN_CHANNEL_RADIUS_PX
                    + 0.34f * (float) Math.pow(Math.max(1.0f, flow / RILL_FLOW), 0.34)
                    + 0.90f * (float) Math.pow(Math.max(0.0f, flow), 0.28);
            hydraulicRadius *= 1.0f - 0.48f * highAltitude * headwater;
            float minimumRadius = MIN_CHANNEL_RADIUS_PX + 0.38f * (float) Math.sqrt(normalized);
            radius[idx] = Math.min(MAX_CHANNEL_RADIUS_PX, Math.max(minimumRadius, hydraulicRadius));

            float depthBlocks = 1.10f + 4.15f * normalized
                    + 0.55f * clamp01(slope * 240.0f);
            depth[idx] = Math.min(MAX_CHANNEL_DEPTH_BLOCKS, depthBlocks) * Math.max(1.0f, pixelSizeM);
            normalizedFlow[idx] = normalized;
        }

        CenterlineGeometry geometry = smoothCenterlineGeometry(
                i0, j0, downstream, accumulation, radius, filledSurface, centerRow, centerCol, height, width, pixelSizeM);

        for (int idx = 0; idx < n; idx++) {
            if (radius[idx] <= 0.0f) continue;
            int down = downstream[idx];
            boolean connectedDownstream = down >= 0 && down < n && radius[down] > 0.0f;
            float endRow = connectedDownstream ? geometry.row()[down] : geometry.row()[idx];
            float endCol = connectedDownstream ? geometry.col()[down] : geometry.col()[idx];
            float endSurface = connectedDownstream ? filledSurface[down] : filledSurface[idx];
            float endRadius = connectedDownstream ? radius[down] : radius[idx];
            float endDepth = connectedDownstream ? depth[down] : depth[idx];
            float endFlow = connectedDownstream ? normalizedFlow[down] : normalizedFlow[idx];
            stampChannelSegment(
                    geometry.row()[idx], geometry.col()[idx], endRow, endCol,
                    geometry.tangentRow()[idx], geometry.tangentCol()[idx],
                    connectedDownstream ? geometry.tangentRow()[down] : 0.0f,
                    connectedDownstream ? geometry.tangentCol()[down] : 0.0f,
                    filledSurface[idx], endSurface,
                    depth[idx], endDepth, radius[idx], endRadius,
                    normalizedFlow[idx], endFlow,
                    adjusted, river, waterSurface, waterSurfacePriority, height, width);
        }
    }

    /**
     * Smooth shared drainage nodes, add a small deterministic low-slope meander, then derive Hermite tangents. Every
     * tributary still joins the same node, so curves remain continuous through confluences and across tile crops.
     */
    private static CenterlineGeometry smoothCenterlineGeometry(
            int i0,
            int j0,
            int[] downstream,
            float[] accumulation,
            float[] radius,
            float[] filledSurface,
            float[] centerRow,
            float[] centerCol,
            int height,
            int width,
            float pixelSizeM) {
        int n = height * width;
        int[] dominantUpstream = new int[n];
        Arrays.fill(dominantUpstream, -1);
        for (int idx = 0; idx < n; idx++) {
            if (radius[idx] <= 0.0f) continue;
            int down = downstream[idx];
            if (down < 0 || down >= n || radius[down] <= 0.0f) continue;
            int current = dominantUpstream[down];
            if (current < 0 || accumulation[idx] > accumulation[current]) {
                dominantUpstream[down] = idx;
            }
        }

        float[] originalRow = centerRow.clone();
        float[] originalCol = centerCol.clone();
        for (int iteration = 0; iteration < 3; iteration++) {
            float[] sourceRow = centerRow.clone();
            float[] sourceCol = centerCol.clone();
            for (int idx = 0; idx < n; idx++) {
                if (radius[idx] <= 0.0f) continue;
                int up = dominantUpstream[idx];
                int down = downstream[idx];
                if (up < 0 || down < 0 || down >= n || radius[down] <= 0.0f) continue;

                float row = sourceRow[idx] * 0.38f + sourceRow[up] * 0.31f + sourceRow[down] * 0.31f;
                float col = sourceCol[idx] * 0.38f + sourceCol[up] * 0.31f + sourceCol[down] * 0.31f;
                setClampedCenter(
                        centerRow, centerCol, idx,
                        originalRow[idx], originalCol[idx], row, col,
                        MAX_CENTERLINE_DISPLACEMENT_PX, height, width);
            }
        }

        for (int idx = 0; idx < n; idx++) {
            if (radius[idx] <= 0.0f) continue;
            int down = downstream[idx];
            if (down < 0 || down >= n || radius[down] <= 0.0f) continue;
            float dr = centerRow[down] - centerRow[idx];
            float dc = centerCol[down] - centerCol[idx];
            float length = (float) Math.sqrt(dr * dr + dc * dc);
            if (length < EPS) continue;

            float slope = Math.max(0.0f,
                    (filledSurface[idx] - filledSurface[down]) / (length * Math.max(1.0f, pixelSizeM)));
            float meanderAmplitude = 0.34f * (1.0f - smoothstep(0.0008f, 0.018f, slope));
            meanderAmplitude *= 0.45f + 0.55f * (1.0f - clamp01(accumulation[idx] / 8.0f));
            float noise = smoothValueNoise(i0 + centerRow[idx], j0 + centerCol[idx], 10.0f);
            float perpendicularRow = -dc / length;
            float perpendicularCol = dr / length;
            float row = centerRow[idx] + perpendicularRow * noise * meanderAmplitude;
            float col = centerCol[idx] + perpendicularCol * noise * meanderAmplitude;
            setClampedCenter(
                    centerRow, centerCol, idx,
                    originalRow[idx], originalCol[idx], row, col,
                    MAX_CENTERLINE_DISPLACEMENT_PX, height, width);
        }

        float[] tangentRow = new float[n];
        float[] tangentCol = new float[n];
        for (int idx = 0; idx < n; idx++) {
            if (radius[idx] <= 0.0f) continue;
            int up = dominantUpstream[idx];
            int down = downstream[idx];
            boolean hasUp = up >= 0 && radius[up] > 0.0f;
            boolean hasDown = down >= 0 && down < n && radius[down] > 0.0f;
            if (hasUp && hasDown) {
                tangentRow[idx] = (centerRow[down] - centerRow[up]) * 0.50f;
                tangentCol[idx] = (centerCol[down] - centerCol[up]) * 0.50f;
            } else if (hasDown) {
                tangentRow[idx] = centerRow[down] - centerRow[idx];
                tangentCol[idx] = centerCol[down] - centerCol[idx];
            } else if (hasUp) {
                tangentRow[idx] = centerRow[idx] - centerRow[up];
                tangentCol[idx] = centerCol[idx] - centerCol[up];
            }
            clampVectorLength(tangentRow, tangentCol, idx, 1.35f);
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

    private static void stampChannelSegment(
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
            float endNormalizedFlow,
            float[] adjusted,
            float[] river,
            float[] waterSurface,
            float[] waterSurfacePriority,
            int height,
            int width) {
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
            stampChannel(
                    row,
                    col,
                    startSurface + (endSurface - startSurface) * t,
                    startDepthM + (endDepthM - startDepthM) * t,
                    startRadiusPx + (endRadiusPx - startRadiusPx) * t,
                    startNormalizedFlow + (endNormalizedFlow - startNormalizedFlow) * t,
                    adjusted, river, waterSurface, waterSurfacePriority, height, width);
        }
    }

    private static void stampChannel(
            float centerRow,
            float centerCol,
            float surface,
            float depthM,
            float radiusPx,
            float normalizedFlow,
            float[] adjusted,
            float[] river,
            float[] waterSurface,
            float[] waterSurfacePriority,
            int height,
            int width) {
        int cr = Math.round(centerRow);
        int cc = Math.round(centerCol);
        int rRadius = Math.max(1, (int) Math.ceil(radiusPx));
        float targetBed = surface - depthM;
        for (int r = Math.max(0, cr - rRadius); r <= Math.min(height - 1, cr + rRadius); r++) {
            for (int c = Math.max(0, cc - rRadius); c <= Math.min(width - 1, cc + rRadius); c++) {
                float rowDistance = r - centerRow;
                float colDistance = c - centerCol;
                float d = (float) Math.sqrt(rowDistance * rowDistance + colDistance * colDistance);
                if (d > radiusPx + 0.5f) continue;
                int idx = r * width + c;
                float x = clamp01(1.0f - d / Math.max(0.5f, radiusPx + 0.35f));
                float crossSection = smoothUnit(x);
                if (crossSection <= EPS) continue;
                float bedBlend = smoothUnit(crossSection);
                float localBed = adjusted[idx] + (targetBed - adjusted[idx]) * bedBlend;
                adjusted[idx] = Math.min(adjusted[idx], localBed);
                float centreWaterLoad = 0.08f + 0.92f * normalizedFlow;
                river[idx] = Math.max(river[idx], centreWaterLoad * crossSection);
                // The closest centre-line owns the local surface. Lake cells retain priority 2.
                if (crossSection > waterSurfacePriority[idx]) {
                    waterSurface[idx] = surface;
                    waterSurfacePriority[idx] = crossSection;
                }
            }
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
        private int desertCells;
        private float maxDepth;
        private float maxAccumulation;
        private int dominantCell = -1;
        private boolean visible;

        BasinStats(int outlet) {
            this.outlet = outlet;
        }

        void observe(int index, float depth, float accumulation, short biome) {
            cellCount++;
            if (isDesert(biome)) desertCells++;
            maxDepth = Math.max(maxDepth, depth);
            if (dominantCell < 0 || accumulation > maxAccumulation) {
                maxAccumulation = accumulation;
                dominantCell = index;
            }
        }

        void finish() {
            float desertFraction = cellCount > 0 ? desertCells / (float) cellCount : 0.0f;
            boolean desertDominated = desertFraction >= 0.50f;
            if (desertDominated) {
                visible = cellCount >= DESERT_LARGE_LAKE_MIN_CELLS
                        && maxDepth >= DESERT_LARGE_LAKE_MIN_DEPTH_M
                        && maxAccumulation >= DESERT_LARGE_LAKE_MIN_FLOW;
            } else {
                visible = cellCount >= 2 || maxDepth >= 1.25f || maxAccumulation >= MIN_VISIBLE_FLOW;
            }
        }

        boolean hasOutlet() {
            return outlet >= 0;
        }
    }

    private record PriorityFlood(float[] filledSurface, int[] downstream, int[] order, int orderSize) {}

    private record RunoffFields(float[] total, float[] sourceEligible) {}

    private record LakeBasinAnalysis(
            int[] outletByCell,
            Map<Integer, BasinStats> basins,
            boolean[] forcedOutletStarts,
            boolean[] outletCorridor) {}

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
