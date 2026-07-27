package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeCatalog;

import java.util.Arrays;

/**
 * Deterministic fluvial post-process driven directly by the generated pipeline DEM and climate channels.
 *
 * <p>The implementation uses a priority-flood pass to create a hydrological surface. Depressions are not
 * discarded: they become filled basins/lakes whose outflow is routed through the lowest spillway. Flow
 * accumulation is then propagated along that drainage tree, making headwater rills grow into larger rivers
 * downstream and across confluences.</p>
 */
public final class FluvialRiverNetwork {
    private static final float SEA_LEVEL_METERS = 0.0f;
    private static final float MIN_VISIBLE_FLOW = 0.18f;
    private static final float RILL_FLOW = 0.08f;
    private static final float LAKE_MIN_DEPTH_M = 0.75f;
    private static final float MAX_LAKE_CARVE_DEPTH_M = 22.0f;
    private static final float MIN_CHANNEL_RADIUS_PX = 0.78f;
    private static final float MAX_CHANNEL_RADIUS_PX = 8.0f;
    private static final float MAX_CHANNEL_DEPTH_M = 18.0f;
    private static final float CHANNEL_SAMPLE_STEP_PX = 0.28f;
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

    public static RiverResult build(int i0, int j0, float[] elevation, float[] climate, int height, int width, float pixelSizeM) {
        int n = height * width;
        if (elevation.length != n) {
            throw new IllegalArgumentException("elevation length does not match grid shape");
        }
        if (height <= 2 || width <= 2) {
            return RiverResult.empty(elevation, height, width);
        }

        PriorityFlood flood = runPriorityFlood(i0, j0, elevation, height, width);
        float[] accumulation = accumulateRunoff(elevation, climate, flood.downstream, flood.order, flood.orderSize,
                height, width, pixelSizeM);

        float[] adjustedElevation = elevation.clone();
        float[] river = new float[n];
        float[] lake = new float[n];
        float[] waterSurface = new float[n];
        float[] waterSurfacePriority = new float[n];
        Arrays.fill(waterSurface, Float.NaN);

        carveLakes(elevation, flood.filledSurface, accumulation, adjustedElevation, lake,
                waterSurface, waterSurfacePriority, height, width);
        carveChannels(elevation, flood.filledSurface, flood.downstream, accumulation, adjustedElevation, river,
                waterSurface, waterSurfacePriority, height, width, pixelSizeM);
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
                if (river[sourceIndex] < 0.22f && lake[sourceIndex] < LAKE_MIN_DEPTH_M) continue;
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
            if (riverStrength[index] < 0.10f && lakeDepth[index] < 0.16f) continue;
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

    private static float[] accumulateRunoff(float[] elevation, float[] climate, int[] downstream, int[] order, int orderSize,
                                             int height, int width, float pixelSizeM) {
        int n = height * width;
        float[] accumulation = new float[n];
        float cellAreaKm2 = (pixelSizeM * pixelSizeM) / 1_000_000.0f;
        for (int idx = 0; idx < n; idx++) {
            if (elevation[idx] <= SEA_LEVEL_METERS) {
                accumulation[idx] = 0.0f;
                continue;
            }
            accumulation[idx] = localRunoff(idx, elevation[idx], climate, n) * cellAreaKm2;
        }

        for (int oi = orderSize - 1; oi >= 0; oi--) {
            int idx = order[oi];
            int down = downstream[idx];
            if (down >= 0) {
                accumulation[down] += accumulation[idx];
            }
        }
        return accumulation;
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

    private static void carveLakes(float[] elevation, float[] filledSurface, float[] accumulation,
                                   float[] adjusted, float[] lake, float[] waterSurface,
                                   float[] waterSurfacePriority, int height, int width) {
        int n = height * width;
        for (int idx = 0; idx < n; idx++) {
            if (elevation[idx] <= SEA_LEVEL_METERS) continue;
            float lakeDepth = filledSurface[idx] - elevation[idx];
            if (lakeDepth < LAKE_MIN_DEPTH_M) continue;
            float basinWater = Math.max(lakeDepth, 0.0f);
            float flowGate = clamp01(accumulation[idx] / MIN_VISIBLE_FLOW);
            if (flowGate <= 0.05f && basinWater < 3.0f) continue;
            float visibleDepth = basinWater * (0.35f + 0.65f * flowGate);
            lake[idx] = Math.max(lake[idx], visibleDepth);
            waterSurface[idx] = filledSurface[idx];
            // River stamps may connect to the outlet, but must not replace the stable
            // basin level inside an actual lake cell.
            waterSurfacePriority[idx] = 2.0f;
            float bedDepth = Math.min(MAX_LAKE_CARVE_DEPTH_M, 1.5f + visibleDepth * 0.65f);
            adjusted[idx] = Math.min(adjusted[idx], filledSurface[idx] - bedDepth);
        }
    }

    private static void carveChannels(float[] elevation, float[] filledSurface, int[] downstream, float[] accumulation,
                                      float[] adjusted, float[] river, float[] waterSurface,
                                      float[] waterSurfacePriority, int height, int width, float pixelSizeM) {
        int n = height * width;
        float[] radius = new float[n];
        float[] depth = new float[n];
        float[] normalizedFlow = new float[n];
        float[] centerRow = new float[n];
        float[] centerCol = new float[n];

        for (int idx = 0; idx < n; idx++) {
            centerRow[idx] = idx / width;
            centerCol[idx] = idx % width;
            if (elevation[idx] <= SEA_LEVEL_METERS) continue;
            float flow = accumulation[idx];
            if (flow < RILL_FLOW) continue;
            int down = downstream[idx];
            float slope = slopeToDownstream(idx, down, filledSurface, width, pixelSizeM);
            float power = flow * (float) Math.sqrt(Math.max(0.0002f, slope));
            float normalized = clamp01((flow - RILL_FLOW) / (MIN_VISIBLE_FLOW * 18.0f));
            float channelWidthM = 3.5f + 7.0f * (float) Math.pow(Math.max(0.0f, flow), 0.38)
                    + 18.0f * (float) Math.pow(Math.max(0.0f, power), 0.30);
            radius[idx] = Math.min(MAX_CHANNEL_RADIUS_PX,
                    Math.max(MIN_CHANNEL_RADIUS_PX,
                            channelWidthM / Math.max(1.0f, pixelSizeM) * 0.5f));
            depth[idx] = Math.min(MAX_CHANNEL_DEPTH_M,
                    0.45f + 2.2f * (float) Math.pow(Math.max(0.0f, flow), 0.30)
                            + 1.25f * clamp01(slope * 280.0f));
            normalizedFlow[idx] = normalized;
        }

        smoothCenterlinePositions(downstream, accumulation, radius, centerRow, centerCol, height, width);

        for (int idx = 0; idx < n; idx++) {
            if (radius[idx] <= 0.0f) continue;
            int down = downstream[idx];
            boolean connectedDownstream = down >= 0 && down < n;
            float endRow = connectedDownstream ? centerRow[down] : centerRow[idx];
            float endCol = connectedDownstream ? centerCol[down] : centerCol[idx];
            float endSurface = connectedDownstream ? filledSurface[down] : filledSurface[idx];
            float endRadius = connectedDownstream && radius[down] > 0.0f ? radius[down] : radius[idx];
            float endDepth = connectedDownstream && depth[down] > 0.0f ? depth[down] : depth[idx];
            float endFlow = connectedDownstream && radius[down] > 0.0f
                    ? normalizedFlow[down]
                    : normalizedFlow[idx];
            stampChannelSegment(
                    centerRow[idx], centerCol[idx], endRow, endCol,
                    filledSurface[idx], endSurface,
                    depth[idx], endDepth, radius[idx], endRadius,
                    normalizedFlow[idx], endFlow,
                    adjusted, river, waterSurface, waterSurfacePriority, height, width);
        }
    }

    /**
     * Move drainage nodes slightly toward their dominant upstream/downstream tangent.
     * Every tributary still joins the same shared node, but right-angle grid turns become rounded polylines.
     */
    private static void smoothCenterlinePositions(
            int[] downstream,
            float[] accumulation,
            float[] radius,
            float[] centerRow,
            float[] centerCol,
            int height,
            int width) {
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

        float[] sourceRow = centerRow.clone();
        float[] sourceCol = centerCol.clone();
        for (int idx = 0; idx < n; idx++) {
            if (radius[idx] <= 0.0f) continue;
            int up = dominantUpstream[idx];
            int down = downstream[idx];
            if (up < 0 || down < 0 || down >= n || radius[down] <= 0.0f) continue;

            float row = sourceRow[idx] * 0.50f + sourceRow[up] * 0.25f + sourceRow[down] * 0.25f;
            float col = sourceCol[idx] * 0.50f + sourceCol[up] * 0.25f + sourceCol[down] * 0.25f;
            centerRow[idx] = Math.max(0.0f, Math.min(height - 1.0f, row));
            centerCol[idx] = Math.max(0.0f, Math.min(width - 1.0f, col));
        }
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
            stampChannel(
                    startRow + dr * t,
                    startCol + dc * t,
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
                float crossSection = x * x * (3.0f - 2.0f * x);
                if (crossSection <= EPS) continue;
                float bedBlend = crossSection * crossSection * (3.0f - 2.0f * crossSection);
                float localBed = adjusted[idx] + (targetBed - adjusted[idx]) * bedBlend;
                adjusted[idx] = Math.min(adjusted[idx], localBed);
                river[idx] = Math.max(river[idx], (0.24f + 0.76f * normalizedFlow) * crossSection);
                // The closest centre-line owns the local surface. Taking the highest
                // overlapping stamp projected lake levels into outlet streams.
                if (crossSection > waterSurfacePriority[idx]) {
                    waterSurface[idx] = surface;
                    waterSurfacePriority[idx] = crossSection;
                }
            }
        }
    }

    /**
     * Soften over-cut cells near a river without ever pulling a bank farther downward.
     * Detailed terrain later restores the navigable centre depth.
     */
    private static void softenChannelBanks(float[] adjusted, float[] river, int height, int width) {
        float[] src = adjusted.clone();
        for (int r = 1; r < height - 1; r++) {
            for (int c = 1; c < width - 1; c++) {
                int idx = r * width + c;
                if (river[idx] < 0.025f) continue;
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
                float bankPosition = clamp01(river[idx] / 0.42f);
                float bankBand = 4.0f * bankPosition * (1.0f - bankPosition);
                adjusted[idx] = src[idx] + (avg - src[idx]) * (0.16f * bankBand);
            }
        }
    }

    private static float clamp01(float v) {
        if (v < 0.0f) return 0.0f;
        if (v > 1.0f) return 1.0f;
        return v;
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

    private record PriorityFlood(float[] filledSurface, int[] downstream, int[] order, int orderSize) {}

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
