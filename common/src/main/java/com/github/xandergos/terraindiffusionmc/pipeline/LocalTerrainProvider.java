package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.hydrology.FluvialRiverNetwork;
import com.github.xandergos.terraindiffusionmc.hydrology.HydrologyProvider;
import com.github.xandergos.terraindiffusionmc.infinitetensor.FloatTensor;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceStage;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceTelemetry;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Map;
import java.util.Random;
import java.util.Comparator;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Provides terrain heightmap and biome data from the local WorldPipeline.
 *
 * <p>When scale=1 the pipeline is sampled at native model resolution directly.
 * When scale>1 the pipeline is sampled at native resolution and the result is
 * bilinearly upsampled, giving 1 block = nativeResolution/scale.
 */
public final class LocalTerrainProvider {
    private static final Logger LOG = LoggerFactory.getLogger(LocalTerrainProvider.class);

    /** Extra block-space border retained while smoothing projected banks and outlet transitions. */
    private static final int DETAILED_HYDROLOGY_BORDER = 4;

    private static final FastNoiseLite ELEV_NOISE_COARSE = makeFnl(99999, 1f/24f, 3, 2f, 0.5f);
    private static final FastNoiseLite ELEV_NOISE_FINE   = makeFnl(88888, 1f/6f,  2, 2f, 0.6f);

    private static FastNoiseLite makeFnl(int seed, float freq, int oct, float lac, float gain) {
        FastNoiseLite fnl = new FastNoiseLite(seed);
        fnl.SetNoiseType(FastNoiseLite.NoiseType.Perlin);
        fnl.SetFrequency(freq);
        fnl.SetFractalType(FastNoiseLite.FractalType.FBm);
        fnl.SetFractalOctaves(oct);
        fnl.SetFractalLacunarity(lac);
        fnl.SetFractalGain(gain);
        return fnl;
    }

    public static final class HeightmapData {
        /** Sentinel used in riverWaterSurface when no fluvial water is present. */
        public static final short NO_FLUVIAL_WATER = Short.MIN_VALUE;
        public static final int NO_FLUVIAL_WATER_Y = Integer.MIN_VALUE;

        /** Flat row-major arrays. Index = localZ * width + localX. */
        public final short[] heightmap;
        public final short[] biomeIndexes;
        public final byte[] riverWater;
        /** Water surface in model elevation metres. */
        public final short[] riverWaterSurface;
        /** Pre-converted Minecraft Y values for hot world-generation lookups. */
        public final int[] terrainY;
        public final int[] waterY;
        public final int width;
        public final int height;

        public HeightmapData(short[] heightmap, short[] biomeIndexes, byte[] riverWater,
                             short[] riverWaterSurface, int width, int height) {
            int cells = Math.multiplyExact(width, height);
            if (heightmap == null || heightmap.length != cells) {
                throw new IllegalArgumentException("Heightmap array does not match region shape");
            }
            if (biomeIndexes != null && biomeIndexes.length != cells) {
                throw new IllegalArgumentException("Biome array does not match region shape");
            }
            if (riverWater != null && riverWater.length != cells) {
                throw new IllegalArgumentException("Water field does not match region shape");
            }
            if (riverWaterSurface != null && riverWaterSurface.length != cells) {
                throw new IllegalArgumentException("Water surface does not match region shape");
            }
            this.heightmap = heightmap;
            this.biomeIndexes = biomeIndexes;
            this.riverWater = riverWater;
            this.riverWaterSurface = riverWaterSurface;
            this.width = width;
            this.height = height;
            this.terrainY = new int[cells];
            this.waterY = new int[cells];
            for (int index = 0; index < cells; index++) {
                terrainY[index] = com.github.xandergos.terraindiffusionmc.world.HeightConverter
                        .convertToMinecraftHeight(heightmap[index]);
                short waterMetres = riverWaterSurface == null ? NO_FLUVIAL_WATER : riverWaterSurface[index];
                waterY[index] = waterMetres == NO_FLUVIAL_WATER
                        ? NO_FLUVIAL_WATER_Y
                        : com.github.xandergos.terraindiffusionmc.world.HeightConverter
                                .convertToMinecraftHeight(waterMetres);
            }
        }

        public int index(int localZ, int localX) {
            return localZ * width + localX;
        }

        public short heightMetresAt(int localZ, int localX) {
            return heightmap[index(localZ, localX)];
        }

        public short biomeIndexAt(int localZ, int localX) {
            return biomeIndexes == null ? 0 : biomeIndexes[index(localZ, localX)];
        }

        public int waterFieldAt(int localZ, int localX) {
            return riverWater == null ? 0 : riverWater[index(localZ, localX)] & 0xFF;
        }

        public short waterSurfaceMetresAt(int localZ, int localX) {
            return riverWaterSurface == null ? NO_FLUVIAL_WATER : riverWaterSurface[index(localZ, localX)];
        }

        public int terrainYAt(int localZ, int localX) {
            return terrainY[index(localZ, localX)];
        }

        public int waterYAt(int localZ, int localX) {
            return waterY[index(localZ, localX)];
        }
    }

    public static final class RiverTerrainData {
        public final float[] elevation;
        public final float[] climate;
        public final short[] biomeIndexes;
        public final byte[] waterMask;
        /** Stable fluvial water surface in model elevation metres; NaN means no river/lake water. */
        public final float[] waterSurface;
        public final int width;
        public final int height;

        public RiverTerrainData(float[] elevation, float[] climate, short[] biomeIndexes, byte[] waterMask,
                                int width, int height) {
            this(elevation, climate, biomeIndexes, waterMask, null, width, height);
        }

        public RiverTerrainData(float[] elevation, float[] climate, short[] biomeIndexes, byte[] waterMask,
                                float[] waterSurface, int width, int height) {
            this.elevation = elevation;
            this.climate = climate;
            this.biomeIndexes = biomeIndexes;
            this.waterMask = waterMask;
            this.waterSurface = waterSurface;
            this.width = width;
            this.height = height;
        }
    }

    /** Compact data sent by the explorer detail endpoint. Temperature is encoded in centi-degrees Celsius. */
    public static final class ExplorerDetailData {
        public final short[] elevation;
        public final short[] temperatureCentiC;
        public final short[] biomeIndexes;
        /** Typed hydrology field: 0=dry, 1..127=river, 129..255=lake. */
        public final byte[] waterField;
        public final int width;
        public final int height;

        public ExplorerDetailData(short[] elevation, short[] temperatureCentiC, short[] biomeIndexes,
                                  byte[] waterField, int width, int height) {
            this.elevation = elevation;
            this.temperatureCentiC = temperatureCentiC;
            this.biomeIndexes = biomeIndexes;
            this.waterField = waterField;
            this.width = width;
            this.height = height;
        }
    }

    private static record CacheKey(long seed, int scale, int i1, int j1, int i2, int j2) {}
    private static record CacheEntry(HeightmapData data, AtomicLong lastAccessed, long bytes) {}

    private static final Map<CacheKey, CacheEntry> CACHE = new ConcurrentHashMap<>();
    private static final AtomicLong CACHE_CLOCK = new AtomicLong();
    private static final AtomicLong CACHE_BYTES = new AtomicLong();
    private static final AtomicLong CACHE_EPOCH = new AtomicLong();
    private static final Map<CacheKey, Future<HeightmapData>> PENDING = new ConcurrentHashMap<>();
    /** Single thread for ONNX and InfiniteTensor access. CPU hydrology runs elsewhere. */
    private static final AtomicReference<Thread> INFERENCE_THREAD = new AtomicReference<>();
    private static final ExecutorService INFERENCE_EXECUTOR = Executors.newSingleThreadExecutor(r -> {
        Thread thread = new Thread(r, "terrain-diffusion-inference");
        thread.setDaemon(true);
        INFERENCE_THREAD.set(thread);
        return thread;
    });
    private static volatile ExecutorService terrainExecutor = createTerrainExecutor();

    private static ExecutorService createTerrainExecutor() {
        return Executors.newFixedThreadPool(TerrainDiffusionConfig.hydrologyWorkerThreads(), runnable -> {
            Thread thread = new Thread(runnable, "terrain-diffusion-terrain-worker");
            thread.setDaemon(true);
            return thread;
        });
    }

    private static volatile LocalTerrainProvider INSTANCE;
    private static long instanceSeed;

    private final WorldPipeline pipeline;
    private final HydrologyProvider hydrologyProvider;
    private final float nativeResolution;

    private static final Object INIT_LOCK = new Object();

    private LocalTerrainProvider(long seed, PipelineModels models) {
        this.nativeResolution = WorldPipelineModelConfig.nativeResolution();
        this.pipeline = new WorldPipeline(seed, models);
        this.hydrologyProvider = new HydrologyProvider(this::computeHydrologyTile);
    }

    /** Seed is 64-bit world seed. Creates provider once; later worlds only update seed and clear caches (lightweight). */
    public static synchronized void init(long seed) {
        PipelineModels.awaitLoad();
        PipelineModels models = PipelineModels.getInstance();
        if (models == null) throw new IllegalStateException("PipelineModels failed to load");
        if (INSTANCE == null) {
            INSTANCE = new LocalTerrainProvider(seed, models);
            instanceSeed = seed;
        } else if (instanceSeed != seed) {
            INSTANCE.pipeline.setSeed(seed);
            INSTANCE.hydrologyProvider.clear();
            instanceSeed = seed;
            clearRegionCaches();
        }
    }

    public static LocalTerrainProvider getInstance() {
        if (INSTANCE != null) return INSTANCE;

        synchronized(INIT_LOCK) {
            if (INSTANCE != null) return INSTANCE;
            PipelineModels.awaitLoad();
            PipelineModels models = PipelineModels.getInstance();
            if (models == null) throw new IllegalStateException("PipelineModels failed to load");
            INSTANCE = new LocalTerrainProvider(0L, models);
            instanceSeed = 0L;
        }

        return INSTANCE;
    }

    public static void clearCache() {
        clearRegionCaches();
        LocalTerrainProvider provider = INSTANCE;
        if (provider != null) {
            provider.hydrologyProvider.clear();
            provider.pipeline.clearCaches();
        }
    }

    /** Drops world-bound providers before model sessions are rebuilt for new hardware settings. */
    static synchronized void resetForConfigurationChange() {
        clearRegionCaches();
        LocalTerrainProvider provider = INSTANCE;
        INSTANCE = null;
        if (provider != null) provider.hydrologyProvider.clear();
        ExecutorService previousExecutor = terrainExecutor;
        terrainExecutor = createTerrainExecutor();
        previousExecutor.shutdown();
        HydrologyProvider.reconfigureWorkerPool();
    }

    // =========================================================================
    // Explorer API — all pipeline calls routed through INFERENCE_EXECUTOR
    // =========================================================================

    /** Returns the current world seed used by the pipeline. */
    public static long getSeed() {
        return instanceSeed;
    }

    /** Changes whenever region data can no longer be reused by thread-local hot caches. */
    public static long cacheEpoch() {
        return CACHE_EPOCH.get();
    }

    /**
     * Run elevation and climate inference on the inference thread.
     *
     * @return float[2]: [0] = elev (H*W), [1] = climate (5*H*W, or null)
     */
    public static float[][] getPipelineData(int i1, int j1, int i2, int j2, boolean withClimate) throws Exception {
        return submitToInferenceThread(() -> getInstance().pipeline.get(i1, j1, i2, j2, withClimate));
    }

    /**
     * Fetch a coarse tensor slice on the inference thread.
     * Coordinates are in coarse index units (1 unit = 256 native pixels).
     *
     * @return FloatTensor with shape [7, ci1-ci0, cj1-cj0]
     */
    public static FloatTensor getPipelineCoarse(int ci0, int cj0, int ci1, int cj1) throws Exception {
        return submitToInferenceThread(() -> getInstance().pipeline.getCoarseSlice(ci0, cj0, ci1, cj1));
    }

    /**
     * Build pipeline elevation/climate plus fluvial routing for the explorer at native model resolution.
     */
    public static RiverTerrainData getRiverTerrainData(int i1, int j1, int i2, int j2, boolean withBiomes) throws Exception {
        return submitToTerrainThread(() -> getInstance().buildRiverTerrainData(i1, j1, i2, j2, 1, withBiomes));
    }

    /** Explorer detail fast path: compact typed water is retained without expanding river/lake fields to floats. */
    public static ExplorerDetailData getExplorerDetailData(int i1, int j1, int i2, int j2) throws Exception {
        return submitToTerrainThread(() -> getInstance().buildExplorerDetailData(i1, j1, i2, j2));
    }

    /**
     * Change the world seed used by the pipeline and clear all caches.
     * Note: this also affects terrain generation for new Minecraft chunks.
     */
    public static void changeSeedFromExplorer(long newSeed) throws Exception {
        submitToInferenceThread(() -> {
            LocalTerrainProvider provider = getInstance();
            provider.pipeline.setSeed(newSeed);
            provider.hydrologyProvider.clear();
            instanceSeed = newSeed;
            clearRegionCaches();
            return null;
        });
    }

    /** Change to a random new seed; returns the new seed value. */
    public static long generateRandomSeedFromExplorer() throws Exception {
        long newSeed = new Random().nextLong();
        changeSeedFromExplorer(newSeed);
        return newSeed;
    }

    private static <T> T submitToInferenceThread(Callable<T> task) throws Exception {
        if (Thread.currentThread() == INFERENCE_THREAD.get()) {
            return task.call();
        }
        return INFERENCE_EXECUTOR.submit(task).get();
    }

    private static <T> T submitToTerrainThread(Callable<T> task) throws Exception {
        return terrainExecutor.submit(task).get();
    }

    private static <T> T runOnInferenceThread(Callable<T> task) {
        try {
            return submitToInferenceThread(task);
        } catch (Exception exception) {
            throw new RuntimeException("Terrain inference failed", exception);
        }
    }

    private float[][] runPipeline(int i1, int j1, int i2, int j2, boolean withClimate) {
        return runOnInferenceThread(() -> pipeline.get(i1, j1, i2, j2, withClimate));
    }

    /**
     * Fetch heightmap for a block-coordinate region (i=Z, j=X).
     * Coordinates are in block space; scale from config determines blocks per native pixel.
     * Blocks the calling thread until the tile is ready (one tile can take 10–30+ seconds).
     * If the caller is the server or a chunk worker, the game will stall until this returns.
     */
    public HeightmapData fetchHeightmap(int i1, int j1, int i2, int j2) {
        return fetchHeightmapAtScale(i1, j1, i2, j2, WorldScaleManager.getCurrentScale());
    }

    /** Explicit-scale entry point used by reproducible performance runs. */
    public HeightmapData fetchHeightmapAtScale(int i1, int j1, int i2, int j2, int scale) {
        if (scale <= 0) throw new IllegalArgumentException("Scale must be positive");
        CacheKey key = new CacheKey(instanceSeed, scale, i1, j1, i2, j2);
        CacheEntry cached = CACHE.get(key);
        if (cached != null) {
            PerformanceTelemetry.recordCache("terrain.region", true);
            cached.lastAccessed.set(CACHE_CLOCK.incrementAndGet());
            return cached.data;
        }
        PerformanceTelemetry.recordCache("terrain.region", false);
        return this.genHeightmap(key, i1, j1, i2, j2);
    }

    private HeightmapData genHeightmap(CacheKey key, int i1, int j1, int i2, int j2) {
        int scale = key.scale();
        long generationEpoch = CACHE_EPOCH.get();
        AtomicReference<FutureTask<HeightmapData>> taskReference = new AtomicReference<>();
        FutureTask<HeightmapData> task = new FutureTask<>(() -> {
            try (PerformanceTelemetry.TraceScope trace = PerformanceTelemetry.beginTrace(
                    "terrain_region", key.seed(), i1, j1, i2 - i1, j2 - j1, scale)) {
                trace.tag("cache_mode", "generated");
                trace.tag("provider", OnnxModel.getResolvedInferenceProvider());
                long computedWindowCountBefore = pipeline.getTotalComputedWindowCount();
                HeightmapData data = scale <= 1
                        ? handle1x(i1, j1, i2, j2)
                        : handleUpsampled(i1, j1, i2, j2, scale);
                long computedWindowCountAfter = pipeline.getTotalComputedWindowCount();

                long newlyComputedWindowCount = computedWindowCountAfter - computedWindowCountBefore;
                trace.tag("computed_windows", newlyComputedWindowCount);
                trace.tag("provider", OnnxModel.getResolvedInferenceProvider());
                int regionWidth = j2 - j1;
                int regionHeight = i2 - i1;
                LOG.info(
                        "Terrain Diffusion ({}) finished generating region {}x{} ({} newly computed windows)",
                        OnnxModel.getResolvedInferenceProvider(), regionWidth, regionHeight, newlyComputedWindowCount);
                if (CACHE_EPOCH.get() == generationEpoch) cacheHeightmap(key, data);
                PENDING.remove(key, taskReference.get());
                return data;
            }
        });
        taskReference.set(task);
        Future<HeightmapData> existing = PENDING.putIfAbsent(key, task);
        PerformanceTelemetry.recordCache("terrain.pending", existing != null);
        FutureTask<HeightmapData> toRun = (existing == null) ? task : (FutureTask<HeightmapData>) existing;
        if (existing == null) {
            int regionWidth = j2 - j1;
            int regionHeight = i2 - i1;
            LOG.info(
                    "Terrain Diffusion ({}) uncached region requested: ({}, {})-({}, {}) size {}x{}",
                    OnnxModel.getResolvedInferenceProvider(), j1, i1, j2, i2, regionWidth, regionHeight);
            terrainExecutor.submit(toRun);
        }
        try {
            return toRun.get();
        } catch (Exception e) {
            PENDING.remove(key, toRun);
            throw new RuntimeException("Terrain tile failed: " + key, e);
        }
    }

    private static void clearRegionCaches() {
        CACHE.clear();
        CACHE_BYTES.set(0L);
        PENDING.clear();
        CACHE_EPOCH.incrementAndGet();
    }

    private static void cacheHeightmap(CacheKey key, HeightmapData data) {
        long bytes = estimateHeightmapBytes(data);
        CacheEntry previous = CACHE.put(key, new CacheEntry(data, new AtomicLong(CACHE_CLOCK.incrementAndGet()), bytes));
        if (previous != null) {
            CACHE_BYTES.addAndGet(-previous.bytes());
        }
        long retainedBytes = CACHE_BYTES.addAndGet(bytes);
        evictLruIfNeeded(retainedBytes);
    }

    private static void evictLruIfNeeded(long retainedBytes) {
        int maximumEntries = TerrainDiffusionConfig.terrainRegionCacheMaxEntries();
        long maximumBytes = TerrainDiffusionConfig.terrainRegionCacheMaxBytes();
        if (CACHE.size() <= maximumEntries && retainedBytes <= maximumBytes) {
            return;
        }

        CACHE.entrySet().stream()
                .sorted(Comparator.comparingLong(e -> e.getValue().lastAccessed.get()))
                .map(Map.Entry::getKey)
                .forEach(key -> {
                    if (CACHE.size() <= maximumEntries && CACHE_BYTES.get() <= maximumBytes) {
                        return;
                    }
                    CacheEntry removed = CACHE.remove(key);
                    if (removed != null) {
                        CACHE_BYTES.addAndGet(-removed.bytes());
                    }
                });
    }

    private static long estimateHeightmapBytes(HeightmapData data) {
        if (data == null) return 0L;
        return estimateShortArrayBytes(data.heightmap)
                + estimateShortArrayBytes(data.biomeIndexes)
                + estimateByteArrayBytes(data.riverWater)
                + estimateShortArrayBytes(data.riverWaterSurface)
                + estimateIntArrayBytes(data.terrainY)
                + estimateIntArrayBytes(data.waterY)
                + 96L;
    }

    private static long estimateShortArrayBytes(short[] values) {
        return values == null ? 0L : 16L + (long) values.length * Short.BYTES;
    }

    private static long estimateByteArrayBytes(byte[] values) {
        return values == null ? 0L : 16L + values.length;
    }

    private static long estimateIntArrayBytes(int[] values) {
        return values == null ? 0L : 16L + (long) values.length * Integer.BYTES;
    }

    // =========================================================================
    // Canonical hydrology shared by explorer and Minecraft world generation
    // =========================================================================

    private HeightmapData handle1x(int i1, int j1, int i2, int j2) {
        HydrologyProvider.HydrologyRegion hydrology = hydrologyProvider.getRegion(
                instanceSeed, i1, j1, i2, j2, 1, true);
        return buildHeightmapData(hydrology.adjustedElevation(), hydrology.biomeIndexes(),
                hydrology.waterMask(), hydrology.waterSurface(), hydrology.height(), hydrology.width());
    }

    private HeightmapData handleUpsampled(int i1, int j1, int i2, int j2, int scale) {
        DetailedTerrainData detailed = buildDetailedTerrainData(i1, j1, i2, j2, scale, true);
        return buildHeightmapData(detailed.elevation(), detailed.biomeIndexes(),
                detailed.waterMask(), detailed.waterSurface(), detailed.height(), detailed.width());
    }

    /** Compatibility/full-data path. World generation and detail_raw use compact specialised paths instead. */
    private RiverTerrainData buildRiverTerrainData(int i1, int j1, int i2, int j2, int scale, boolean withBiomes) {
        if (scale <= 1) {
            HydrologyProvider.HydrologyRegion hydrology = hydrologyProvider.getNativeRegion(
                    instanceSeed, i1, j1, i2, j2, withBiomes);
            float[] climate = sampleClimate(i1, j1, i2, j2, 1);
            return new RiverTerrainData(
                    shortsToFloats(hydrology.adjustedElevation()),
                    climate,
                    withBiomes ? hydrology.biomeIndexes() : null,
                    hydrology.waterMask(),
                    decodeWaterSurface(hydrology.waterSurface()),
                    hydrology.width(),
                    hydrology.height()
            );
        }

        DetailedTerrainData detailed = buildDetailedTerrainData(i1, j1, i2, j2, scale, withBiomes);
        return new RiverTerrainData(detailed.elevation(), detailed.climate(), detailed.biomeIndexes(),
                detailed.waterMask(), detailed.waterSurface(), detailed.width(), detailed.height());
    }

    private ExplorerDetailData buildExplorerDetailData(int i1, int j1, int i2, int j2) {
        HydrologyProvider.ExplorerRegion hydrology = hydrologyProvider.getExplorerRegion(
                instanceSeed, i1, j1, i2, j2, 1);
        float[] climate = sampleClimate(i1, j1, i2, j2, 1);
        short[] temperature = null;
        if (climate != null) {
            int n = Math.multiplyExact(hydrology.height(), hydrology.width());
            temperature = new short[n];
            for (int index = 0; index < n; index++) {
                temperature[index] = clampTemperatureCentiToShort(climate[index]);
            }
        }
        return new ExplorerDetailData(hydrology.adjustedElevation(), temperature,
                hydrology.biomeIndexes(), hydrology.waterField(), hydrology.width(), hydrology.height());
    }

    /** Generate exactly one fixed native hydrology tile, including its fixed native analysis halo. */
    private HydrologyProvider.HydrologyTile computeHydrologyTile(
            int coreI0, int coreJ0, int coreSize, int halo) {
        try (PerformanceTelemetry.TraceScope trace = PerformanceTelemetry.beginTrace(
                "hydrology_tile", instanceSeed, coreI0, coreJ0, coreSize, coreSize, 1)) {
        trace.tag("provider", OnnxModel.getResolvedInferenceProvider());
        trace.tag("analysis_halo", halo);
        int analysisI0 = coreI0 - halo;
        int analysisJ0 = coreJ0 - halo;
        int analysisI1 = coreI0 + coreSize + halo;
        int analysisJ1 = coreJ0 + coreSize + halo;
        int analysisHeight = analysisI1 - analysisI0;
        int analysisWidth = analysisJ1 - analysisJ0;

        float[][] raw = runPipeline(analysisI0, analysisJ0, analysisI1, analysisJ1, true);
        float[] elevation = raw[0];
        float[] climate = raw[1];
        float[] paddedElevation = padElevationOnePixel(elevation, analysisHeight, analysisWidth);
        byte[] hydrologyClasses = BiomeClassifier.classifyHydrology(
                elevation,
                climate,
                analysisI0,
                analysisJ0,
                paddedElevation,
                analysisHeight,
                analysisWidth,
                nativeResolution);
        FluvialRiverNetwork.RiverResult padded = FluvialRiverNetwork.buildWithClasses(
                analysisI0, analysisJ0, elevation, climate, hydrologyClasses, null,
                analysisHeight, analysisWidth, nativeResolution,
                TerrainDiffusionConfig.hydrologyTuning());
        float[] coreElevation = padded.cropAdjustedElevation(halo, halo, coreSize, coreSize);
        float[] coreClimate = cropClimate(climate, analysisHeight, analysisWidth,
                halo, halo, coreSize, coreSize);
        float[] classifierElevation = padded.cropAdjustedElevation(
                halo - 1, halo - 1, coreSize + 2, coreSize + 2);
        short[] biomes = BiomeClassifier.classify(coreElevation, coreClimate,
                coreI0, coreJ0, classifierElevation, coreSize, coreSize, nativeResolution);
        FluvialRiverNetwork.applyRiverBiomesFromWindow(
                biomes, coreClimate, padded, halo, halo, coreSize, coreSize);

        int cells = Math.multiplyExact(coreSize, coreSize);
        short[] compactElevation = new short[cells];
        byte[] compactWaterField = new byte[cells];
        short[] compactWaterSurface = new short[cells];
        float[] riverStrength = padded.riverStrength();
        float[] lakeDepth = padded.lakeDepth();
        float[] waterSurface = padded.waterSurface();
        for (int row = 0; row < coreSize; row++) {
            int sourceOffset = (halo + row) * analysisWidth + halo;
            int targetOffset = row * coreSize;
            for (int col = 0; col < coreSize; col++) {
                int sourceIndex = sourceOffset + col;
                int targetIndex = targetOffset + col;
                compactElevation[targetIndex] = clampTerrainElevationToShort(coreElevation[targetIndex]);
                compactWaterField[targetIndex] = FluvialRiverNetwork.encodeWaterField(
                        riverStrength[sourceIndex], lakeDepth[sourceIndex]);
                float surface = waterSurface[sourceIndex];
                compactWaterSurface[targetIndex] = Float.isFinite(surface)
                        ? clampWaterElevationToShort(surface)
                        : HeightmapData.NO_FLUVIAL_WATER;
            }
        }

        LOG.info("Generated canonical native hydrology tile at ({}, {}) size {} with halo {} ({} MiB compact)",
                coreJ0, coreI0, coreSize, halo,
                (compactElevation.length * 7L) / (1024L * 1024L));
        return new HydrologyProvider.HydrologyTile(
                coreI0,
                coreJ0,
                compactElevation,
                compactWaterField,
                compactWaterSurface,
                biomes,
                coreSize,
                coreSize
        );
        }
    }

    /**
     * Build detailed block-space terrain while keeping native hydrology as the only drainage source.
     *
     * <p>Hydrology contributes only topology, water level and a smooth cross-section mask. The actual bank and bed
     * geometry is carved into the detailed block-space terrain, never copied from the native/coarse adjusted DEM.</p>
     */
    private DetailedTerrainData buildDetailedTerrainData(
            int i1, int j1, int i2, int j2, int scale, boolean withBiomes) {
        int height = i2 - i1;
        int width = j2 - j1;
        int border = DETAILED_HYDROLOGY_BORDER;
        int expandedI1 = i1 - border;
        int expandedJ1 = j1 - border;
        int expandedI2 = i2 + border;
        int expandedJ2 = j2 + border;
        int expandedHeight = height + border * 2;
        int expandedWidth = width + border * 2;
        float pixelSizeM = nativeResolution / scale;

        UpsampledTerrainSample sample = sampleUpsampledTerrain(
                expandedI1, expandedJ1, expandedI2, expandedJ2, scale);
        float[] detailedExpanded = addElevationNoise(sample.elevation(), sample.elevationWithBorder(),
                expandedI1, expandedJ1, expandedHeight, expandedWidth, pixelSizeM);
        HydrologyProvider.ProjectedRegion projected = hydrologyProvider.getProjectedRegion(
                instanceSeed, expandedI1, expandedJ1, expandedI2, expandedJ2, scale);

        bridgeProjectedRiverGaps(projected, expandedHeight, expandedWidth, pixelSizeM);
        smoothProjectedHydrologyFields(projected, expandedHeight, expandedWidth);
        bridgeProjectedRiverGaps(projected, expandedHeight, expandedWidth, pixelSizeM);
        boolean[] outletNotches = stabilizeProjectedLakeOutlets(
                projected, expandedHeight, expandedWidth, pixelSizeM);
        applyProjectedHydrology(
                detailedExpanded, projected, outletNotches, expandedHeight, expandedWidth, pixelSizeM);

        float[] coreElevation = cropFlat(detailedExpanded, expandedHeight, expandedWidth,
                border, border, height, width);
        float[] coreClimate = cropClimate(sample.climate(), expandedHeight, expandedWidth,
                border, border, height, width);
        float[] coreRiver = cropFlat(projected.riverStrength(), expandedHeight, expandedWidth,
                border, border, height, width);
        float[] coreLake = cropFlat(projected.lakeDepth(), expandedHeight, expandedWidth,
                border, border, height, width);
        float[] coreWaterSurface = cropFlat(projected.waterSurface(), expandedHeight, expandedWidth,
                border, border, height, width);

        byte[] waterMask = new byte[height * width];
        for (int index = 0; index < waterMask.length; index++) {
            if (!Float.isFinite(coreWaterSurface[index])) continue;
            float river = coreRiver[index];
            float lake = coreLake[index];
            if (!projectedWaterVisible(river, lake)) continue;
            waterMask[index] = encodeProjectedWaterMask(river, lake);
        }

        short[] biomes = null;
        if (withBiomes) {
            float[] classifierElevation = cropFlat(
                    detailedExpanded, expandedHeight, expandedWidth,
                    border - 1, border - 1, height + 2, width + 2);
            biomes = BiomeClassifier.classify(coreElevation, coreClimate,
                    i1, j1, classifierElevation, height, width, pixelSizeM);
            FluvialRiverNetwork.applyProjectedWaterBiomes(
                    biomes, coreClimate, coreRiver, coreLake, height, width);
        }

        return new DetailedTerrainData(coreElevation, coreClimate, biomes,
                waterMask, coreWaterSurface, height, width);
    }

    /**
     * Carve smooth banks and a navigable thalweg into the detailed terrain only.
     *
     * <p>The local river maximum estimates discharge independently from cross-channel position. The cross-channel
     * ratio then produces a shallow edge and a progressively deeper centre, so larger downstream rivers carry several
     * blocks of water while high-altitude headwaters remain narrow and lightly charged.</p>
     */
    private static void applyProjectedHydrology(
            float[] detailedElevation,
            HydrologyProvider.ProjectedRegion projected,
            boolean[] outletNotches,
            int height,
            int width,
            float pixelSizeM) {
        int n = Math.multiplyExact(height, width);
        if (detailedElevation.length != n
                || projected.riverStrength().length != n
                || projected.lakeDepth().length != n
                || projected.waterSurface().length != n
                || outletNotches.length != n) {
            throw new IllegalArgumentException("Projected hydrology and detailed terrain shapes do not match");
        }

        float[] localRiverMaximum = localMaximum(projected.riverStrength(), height, width, 2);
        for (int index = 0; index < n; index++) {
            float surface = projected.waterSurface()[index];
            if (!Float.isFinite(surface)) continue;

            float river = projected.riverStrength()[index];
            float lake = projected.lakeDepth()[index];
            float finalElevation = detailedElevation[index];

            if (river >= 0.008f) {
                float localMaximum = Math.max(river, localRiverMaximum[index]);
                float crossSection = clamp01(river / Math.max(0.018f, localMaximum));
                float flow = smoothstep(0.07f, 0.92f, localMaximum);
                float bankInfluence = smoothstep(0.008f, 0.065f, river);
                float coreProfile = (float) Math.pow(smoothstep(0.12f, 0.96f, crossSection), 1.65);

                float centreDepthBlocks = 1.65f + 3.95f * flow;
                float depthBlocks = 0.30f + centreDepthBlocks * coreProfile;
                if (outletNotches[index]) depthBlocks += 1.0f;
                float targetBed = surface - depthBlocks * pixelSizeM;

                // The weak projected fringe shapes the bank without flattening detailed terrain into the coarse DEM.
                float bankShelf = surface + (0.72f - 0.48f * coreProfile) * pixelSizeM;
                if (finalElevation > bankShelf) {
                    finalElevation += (bankShelf - finalElevation) * (0.58f * bankInfluence);
                }
                float carved = Math.min(finalElevation, targetBed);
                finalElevation += (carved - finalElevation) * bankInfluence;
            }

            if (lake >= 0.035f) {
                float lakeInterior = smoothstep(0.035f, 0.62f, lake);
                float depthInBlocks = lake / Math.max(1.0f, pixelSizeM);
                float lakeDepthBlocks = 1.15f + Math.min(6.0f,
                        1.35f * (float) Math.sqrt(Math.max(0.0f, depthInBlocks)));
                float targetBed = surface - lakeDepthBlocks * pixelSizeM;
                float carved = Math.min(finalElevation, targetBed);
                finalElevation += (carved - finalElevation) * lakeInterior;
            }

            detailedElevation[index] = finalElevation;
        }
    }

    private static float[] localMaximum(float[] values, int height, int width, int radius) {
        float[] maximum = new float[values.length];
        for (int row = 0; row < height; row++) {
            int row0 = Math.max(0, row - radius);
            int row1 = Math.min(height - 1, row + radius);
            for (int col = 0; col < width; col++) {
                int col0 = Math.max(0, col - radius);
                int col1 = Math.min(width - 1, col + radius);
                float value = 0.0f;
                for (int sampleRow = row0; sampleRow <= row1; sampleRow++) {
                    int offset = sampleRow * width;
                    for (int sampleCol = col0; sampleCol <= col1; sampleCol++) {
                        value = Math.max(value, values[offset + sampleCol]);
                    }
                }
                maximum[row * width + col] = value;
            }
        }
        return maximum;
    }

    /**
     * Gaussian-like field smoothing removes bilinear staircase banks while retaining the native centre-line. Newly
     * activated fringe cells only receive a water level from neighbours of the same water type.
     */
    private static void smoothProjectedHydrologyFields(
            HydrologyProvider.ProjectedRegion projected,
            int height,
            int width) {
        for (int pass = 0; pass < 2; pass++) {
            float[] sourceRiver = projected.riverStrength().clone();
            float[] sourceLake = projected.lakeDepth().clone();
            float[] sourceSurface = projected.waterSurface().clone();
            for (int row = 1; row < height - 1; row++) {
                for (int col = 1; col < width - 1; col++) {
                    int index = row * width + col;
                    float riverBlur = gaussian3x3(sourceRiver, row, col, width);
                    float lakeBlur = gaussian3x3(sourceLake, row, col, width);
                    float river = Math.max(sourceRiver[index] * 0.82f, riverBlur * 0.94f);
                    float lake = sourceLake[index] * 0.72f + lakeBlur * 0.28f;
                    projected.riverStrength()[index] = river;
                    projected.lakeDepth()[index] = lake;

                    if (!Float.isFinite(sourceSurface[index]) && projectedWaterVisible(river, lake)) {
                        boolean preferLake = lake >= 0.08f && lake >= river * 1.15f;
                        float repairedSurface = sameTypeNeighbourSurface(
                                sourceSurface, sourceRiver, sourceLake, row, col, height, width, preferLake);
                        if (Float.isFinite(repairedSurface)) {
                            projected.waterSurface()[index] = repairedSurface;
                        }
                    }
                }
            }
        }
    }

    private static float gaussian3x3(float[] values, int row, int col, int width) {
        int upper = (row - 1) * width + col;
        int middle = row * width + col;
        int lower = (row + 1) * width + col;
        return (values[upper - 1] + values[upper + 1] + values[lower - 1] + values[lower + 1]
                + 2.0f * (values[upper] + values[middle - 1] + values[middle + 1] + values[lower])
                + 4.0f * values[middle]) / 16.0f;
    }

    private static float sameTypeNeighbourSurface(
            float[] surfaces,
            float[] river,
            float[] lake,
            int row,
            int col,
            int height,
            int width,
            boolean preferLake) {
        float sum = 0.0f;
        float weight = 0.0f;
        for (int dr = -1; dr <= 1; dr++) {
            int sampleRow = row + dr;
            if (sampleRow < 0 || sampleRow >= height) continue;
            for (int dc = -1; dc <= 1; dc++) {
                int sampleCol = col + dc;
                if (sampleCol < 0 || sampleCol >= width || (dr == 0 && dc == 0)) continue;
                int index = sampleRow * width + sampleCol;
                if (!Float.isFinite(surfaces[index])) continue;
                boolean sampleLake = lake[index] >= 0.08f && lake[index] >= river[index] * 1.15f;
                if (sampleLake != preferLake) continue;
                float sampleWeight = preferLake ? lake[index] : river[index];
                if (sampleWeight <= 0.0f) continue;
                sum += surfaces[index] * sampleWeight;
                weight += sampleWeight;
            }
        }
        return weight > 0.0f ? sum / weight : Float.NaN;
    }

    /**
     * Repair a single projected dry cell only when two opposite river cells prove that the same centre line crosses
     * it. This closes rasterisation cuts without dilating every bank.
     */
    private static void bridgeProjectedRiverGaps(
            HydrologyProvider.ProjectedRegion projected,
            int height,
            int width,
            float pixelSizeM) {
        if (height < 3 || width < 3) return;
        float[] sourceRiver = projected.riverStrength().clone();
        float[] sourceSurface = projected.waterSurface().clone();
        int[][] directions = {
                {0, -1, 0, 1},
                {-1, 0, 1, 0},
                {-1, -1, 1, 1},
                {-1, 1, 1, -1}
        };
        float maximumSurfaceStep = Math.max(8.0f, pixelSizeM * 1.75f);

        for (int row = 1; row < height - 1; row++) {
            for (int col = 1; col < width - 1; col++) {
                int index = row * width + col;
                if (sourceRiver[index] >= 0.014f || projected.lakeDepth()[index] >= 0.08f) continue;

                int bestA = -1;
                int bestB = -1;
                float bestStrength = 0.0f;
                for (int[] direction : directions) {
                    int a = (row + direction[0]) * width + col + direction[1];
                    int b = (row + direction[2]) * width + col + direction[3];
                    if (sourceRiver[a] < 0.035f || sourceRiver[b] < 0.035f) continue;
                    if (!Float.isFinite(sourceSurface[a]) || !Float.isFinite(sourceSurface[b])) continue;
                    if (Math.abs(sourceSurface[a] - sourceSurface[b]) > maximumSurfaceStep) continue;
                    float strength = Math.min(sourceRiver[a], sourceRiver[b]);
                    if (strength > bestStrength) {
                        bestStrength = strength;
                        bestA = a;
                        bestB = b;
                    }
                }
                if (bestA < 0) continue;

                projected.riverStrength()[index] = Math.max(0.065f, bestStrength * 0.82f);
                projected.waterSurface()[index] =
                        (sourceSurface[bestA] + sourceSurface[bestB]) * 0.50f;
            }
        }
    }

    /**
     * Move a lake-to-river transition one block into the lower channel and deepen that pair of cells. This prevents a
     * flat lake level from projecting as a tongue above the outlet while preserving an unbroken water path.
     */
    private static boolean[] stabilizeProjectedLakeOutlets(
            HydrologyProvider.ProjectedRegion projected,
            int height,
            int width,
            float pixelSizeM) {
        boolean[] notch = new boolean[height * width];
        float[] sourceRiver = projected.riverStrength().clone();
        float[] sourceLake = projected.lakeDepth().clone();
        float[] sourceSurface = projected.waterSurface().clone();
        for (int row = 1; row < height - 1; row++) {
            for (int col = 1; col < width - 1; col++) {
                int index = row * width + col;
                if (!Float.isFinite(sourceSurface[index])) continue;
                boolean transition = sourceRiver[index] >= 0.012f && sourceLake[index] >= 0.035f;
                boolean riverAtLakeEdge = sourceRiver[index] >= 0.018f
                        && sourceLake[index] < 0.08f
                        && hasLakeNeighbour(sourceLake, row, col, width);
                if (!transition && !riverAtLakeEdge) continue;

                int lowerRiver = lowestRiverNeighbour(
                        sourceRiver, sourceLake, sourceSurface, row, col, height, width);
                if (lowerRiver < 0) continue;
                notch[index] = true;
                notch[lowerRiver] = true;
                projected.lakeDepth()[index] *= 0.20f;
                projected.riverStrength()[index] = Math.max(projected.riverStrength()[index], 0.055f);
                float maximumOutletSurface = sourceSurface[lowerRiver] + pixelSizeM * 0.35f;
                projected.waterSurface()[index] = Math.min(sourceSurface[index], maximumOutletSurface);
            }
        }
        return notch;
    }

    private static boolean hasLakeNeighbour(float[] lake, int row, int col, int width) {
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                if (dr == 0 && dc == 0) continue;
                if (lake[(row + dr) * width + col + dc] >= 0.10f) return true;
            }
        }
        return false;
    }

    private static int lowestRiverNeighbour(
            float[] river,
            float[] lake,
            float[] surface,
            int row,
            int col,
            int height,
            int width) {
        int best = -1;
        float bestSurface = Float.POSITIVE_INFINITY;
        for (int dr = -1; dr <= 1; dr++) {
            int sampleRow = row + dr;
            if (sampleRow < 0 || sampleRow >= height) continue;
            for (int dc = -1; dc <= 1; dc++) {
                int sampleCol = col + dc;
                if (sampleCol < 0 || sampleCol >= width || (dr == 0 && dc == 0)) continue;
                int index = sampleRow * width + sampleCol;
                if (river[index] < 0.014f || lake[index] >= 0.08f || !Float.isFinite(surface[index])) continue;
                if (surface[index] < bestSurface) {
                    bestSurface = surface[index];
                    best = index;
                }
            }
        }
        return best;
    }

    private static boolean projectedWaterVisible(float riverStrength, float lakeDepth) {
        return riverStrength >= 0.014f || lakeDepth >= 0.08f;
    }

    private static byte encodeProjectedWaterMask(float riverStrength, float lakeDepth) {
        if (lakeDepth >= 0.08f) {
            int intensity = Math.max(1, Math.min(127,
                    Math.round(smoothstep(0.08f, 0.75f, lakeDepth) * 127.0f)));
            return (byte) (0x80 | intensity);
        }
        int intensity = Math.max(1, Math.min(127,
                Math.round(smoothstep(0.014f, 0.18f, riverStrength) * 127.0f)));
        return (byte) intensity;
    }

    private static float clamp01(float value) {
        if (value <= 0.0f) return 0.0f;
        if (value >= 1.0f) return 1.0f;
        return value;
    }

    private static float smoothstep(float edge0, float edge1, float value) {
        if (value <= edge0) return 0.0f;
        if (value >= edge1) return 1.0f;
        float t = (value - edge0) / (edge1 - edge0);
        return t * t * (3.0f - 2.0f * t);
    }

    private record DetailedTerrainData(float[] elevation, float[] climate, short[] biomeIndexes,
                                       byte[] waterMask, float[] waterSurface, int height, int width) {}

    private float[] sampleClimate(int i1, int j1, int i2, int j2, int scale) {
        if (scale <= 1) {
            return runPipeline(i1, j1, i2, j2, true)[1];
        }
        return sampleUpsampledTerrain(i1, j1, i2, j2, scale).climate();
    }

    /**
     * Sample deterministic upscaled terrain/climate for an exact block-space region. The returned
     * elevationWithBorder contains one extra output pixel on every side for slope calculation.
     */
    private UpsampledTerrainSample sampleUpsampledTerrain(int i1, int j1, int i2, int j2, int scale) {
        int height = i2 - i1;
        int width = j2 - j1;

        int i1n = Math.floorDiv(i1, scale);
        int j1n = Math.floorDiv(j1, scale);
        int i2n = -Math.floorDiv(-i2, scale);
        int j2n = -Math.floorDiv(-j2, scale);
        int i1p = i1n - 2;
        int j1p = j1n - 2;
        int i2p = i2n + 2;
        int j2p = j2n + 2;
        int nativeHeight = i2p - i1p;
        int nativeWidth = j2p - j1p;

        float[][] raw = runPipeline(i1p, j1p, i2p, j2p, true);
        int upHeight = nativeHeight * scale;
        int upWidth = nativeWidth * scale;
        float[] upscaledElevation = LaplacianUtils.bilinearResize(
                raw[0], nativeHeight, nativeWidth, upHeight, upWidth);

        int nativePadUp = 2 * scale;
        int offsetI = i1 - i1n * scale;
        int offsetJ = j1 - j1n * scale;
        int cropI = nativePadUp + offsetI;
        int cropJ = nativePadUp + offsetJ;

        float[] elevation = cropFlat(upscaledElevation, upHeight, upWidth,
                cropI, cropJ, height, width);
        float[] elevationWithBorder = cropFlat(upscaledElevation, upHeight, upWidth,
                cropI - 1, cropJ - 1, height + 2, width + 2);
        float[] climate = upsampleClimate(raw[1], nativeHeight, nativeWidth,
                cropI, cropJ, height, width, scale, upHeight, upWidth);
        return new UpsampledTerrainSample(elevation, elevationWithBorder, climate);
    }

    private record UpsampledTerrainSample(float[] elevation, float[] elevationWithBorder, float[] climate) {}

    // =========================================================================
    // Helpers
    // =========================================================================

    private float[] addElevationNoise(float[] elevSmooth, float[] elevPadded,
                                       int i1, int j1, int H, int W, float pixelSizeM) {
        float[] slopeGradient = sobelGradient(elevPadded, H + 2, W + 2, H, W);
        float[] elevOut = elevSmooth.clone();
        float normFactor = 40f * pixelSizeM / nativeResolution;
        float ampC = 100f * pixelSizeM / nativeResolution;
        float ampF = 70f  * pixelSizeM / nativeResolution;

        for (int r = 0; r < H; r++) {
            for (int c = 0; c < W; c++) {
                int idx = r * W + c;
                float e = elevSmooth[idx];
                if (e < 0f) continue;

                float grad = slopeGradient[idx];
                float sf = Math.min(1f, grad / normFactor);
                sf = sf * sf * (float) Math.sqrt(sf);

                float nx = j1 + c, ny = i1 + r;
                elevOut[idx] = e
                        + ELEV_NOISE_COARSE.GetNoise(nx, ny) * ampC * sf
                        + ELEV_NOISE_FINE.GetNoise(nx, ny)   * ampF * sf;
            }
        }
        return elevOut;
    }

    private static float[] sobelGradient(float[] padded, int pH, int pW, int H, int W) {
        final float[] SOBEL_X = {-1,0,1, -2,0,2, -1,0,1};
        final float[] SOBEL_Y = {-1,-2,-1, 0,0,0, 1,2,1};
        float[] result = new float[H * W];
        for (int r = 0; r < H; r++) {
            for (int c = 0; c < W; c++) {
                float dx = 0, dy = 0;
                for (int k = 0; k < 9; k++) {
                    float v = padded[(r + k/3) * pW + (c + k%3)];
                    dx += v * SOBEL_X[k];
                    dy += v * SOBEL_Y[k];
                }
                dx /= 8f; dy /= 8f;
                result[r * W + c] = (float) Math.sqrt(dx * dx + dy * dy);
            }
        }
        return result;
    }

    private static float[] upsampleClimate(float[] climNative, int nH, int nW,
                                            int cropI1, int cropJ1, int H, int W,
                                            int scale, int upH, int upW) {
        if (climNative == null) return null;
        int nativePlane = Math.multiplyExact(nH, nW);
        int outputPlane = Math.multiplyExact(H, W);
        float[] result = new float[Math.multiplyExact(4, outputPlane)];
        float[] nativeChannel = new float[nativePlane];
        for (int channel = 0; channel < 4; channel++) {
            System.arraycopy(climNative, channel * nativePlane, nativeChannel, 0, nativePlane);
            float[] upsampled = LaplacianUtils.bilinearResize(nativeChannel, nH, nW, upH, upW);
            copyCroppedPlane(upsampled, upH, upW, cropI1, cropJ1,
                    result, channel * outputPlane, H, W);
        }
        return result;
    }

    private static float[] cropFlat(float[] src, int srcH, int srcW,
                                    int row0, int col0, int H, int W) {
        float[] out = new float[H * W];
        for (int row = 0; row < H; row++) {
            int sourceRow = Math.max(0, Math.min(srcH - 1, row0 + row));
            int sourceOffset = sourceRow * srcW;
            int targetOffset = row * W;
            for (int col = 0; col < W; col++) {
                int sourceCol = Math.max(0, Math.min(srcW - 1, col0 + col));
                out[targetOffset + col] = src[sourceOffset + sourceCol];
            }
        }
        return out;
    }

    private static void copyCroppedPlane(float[] src, int srcH, int srcW,
                                         int row0, int col0, float[] dst, int dstOffset,
                                         int height, int width) {
        boolean columnsInBounds = col0 >= 0 && col0 + width <= srcW;
        for (int row = 0; row < height; row++) {
            int sourceRow = Math.max(0, Math.min(srcH - 1, row0 + row));
            int targetOffset = dstOffset + row * width;
            if (columnsInBounds) {
                System.arraycopy(src, sourceRow * srcW + col0, dst, targetOffset, width);
            } else {
                int sourceOffset = sourceRow * srcW;
                for (int col = 0; col < width; col++) {
                    int sourceCol = Math.max(0, Math.min(srcW - 1, col0 + col));
                    dst[targetOffset + col] = src[sourceOffset + sourceCol];
                }
            }
        }
    }

    private static float[] cropClimate(float[] src, int srcH, int srcW, int row0, int col0, int H, int W) {
        if (src == null) return null;
        int srcPlane = srcH * srcW;
        int channels = Math.max(1, src.length / srcPlane);
        float[] out = new float[channels * H * W];
        int outPlane = H * W;
        for (int ch = 0; ch < channels; ch++) {
            for (int r = 0; r < H; r++) {
                int sr = Math.max(0, Math.min(srcH - 1, row0 + r));
                for (int c = 0; c < W; c++) {
                    int sc = Math.max(0, Math.min(srcW - 1, col0 + c));
                    out[ch * outPlane + r * W + c] = src[ch * srcPlane + sr * srcW + sc];
                }
            }
        }
        return out;
    }

    private static float[] padElevationOnePixel(float[] src, int H, int W) {
        float[] out = new float[(H + 2) * (W + 2)];
        for (int r = 0; r < H + 2; r++) {
            int sr = Math.max(0, Math.min(H - 1, r - 1));
            for (int c = 0; c < W + 2; c++) {
                int sc = Math.max(0, Math.min(W - 1, c - 1));
                out[r * (W + 2) + c] = src[sr * W + sc];
            }
        }
        return out;
    }

    private static HeightmapData buildHeightmapData(short[] elevFlat, short[] biomeFlat, byte[] waterMask,
                                                     short[] waterSurface, int H, int W) {
        int cells = Math.multiplyExact(H, W);
        short[] biomes = biomeFlat != null ? biomeFlat : new short[cells];
        return new HeightmapData(elevFlat, biomes, waterMask, waterSurface, W, H);
    }

    private static float[] shortsToFloats(short[] values) {
        float[] out = new float[values.length];
        for (int index = 0; index < values.length; index++) out[index] = values[index];
        return out;
    }

    private static float[] decodeWaterSurface(short[] values) {
        if (values == null) return null;
        float[] out = new float[values.length];
        for (int index = 0; index < values.length; index++) {
            short value = values[index];
            out[index] = value == HeightmapData.NO_FLUVIAL_WATER ? Float.NaN : value;
        }
        return out;
    }

    private static HeightmapData buildHeightmapData(float[] elevFlat, short[] biomeFlat, int H, int W) {
        return buildHeightmapData(elevFlat, biomeFlat, null, null, H, W);
    }

    private static HeightmapData buildHeightmapData(float[] elevFlat, short[] biomeFlat, byte[] waterMask,
                                                    float[] waterSurface, int H, int W) {
        int cells = Math.multiplyExact(H, W);
        short[] heightmap = new short[cells];
        short[] biomeIndexes = biomeFlat != null ? biomeFlat : new short[cells];
        short[] riverWaterSurface = waterSurface != null ? new short[cells] : null;
        for (int index = 0; index < cells; index++) {
            heightmap[index] = clampTerrainElevationToShort(elevFlat[index]);
            if (riverWaterSurface != null) {
                float surface = waterSurface[index];
                riverWaterSurface[index] = Float.isFinite(surface)
                        ? clampWaterElevationToShort(surface)
                        : HeightmapData.NO_FLUVIAL_WATER;
            }
        }
        return new HeightmapData(heightmap, biomeIndexes, waterMask, riverWaterSurface, W, H);
    }

    private static short clampTemperatureCentiToShort(float temperatureC) {
        return (short) Math.max(Short.MIN_VALUE,
                Math.min(Short.MAX_VALUE, Math.round(temperatureC * 100.0f)));
    }

    private static short clampTerrainElevationToShort(float elevation) {
        return (short) Math.max(Short.MIN_VALUE,
                Math.min(Short.MAX_VALUE, (int) Math.floor(elevation)));
    }

    private static short clampWaterElevationToShort(float elevation) {
        return (short) Math.max(Short.MIN_VALUE + 1,
                Math.min(Short.MAX_VALUE, (int) Math.floor(elevation)));
    }
}
