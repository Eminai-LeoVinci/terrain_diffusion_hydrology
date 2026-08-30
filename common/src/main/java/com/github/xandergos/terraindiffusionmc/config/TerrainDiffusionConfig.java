package com.github.xandergos.terraindiffusionmc.config;

import com.github.xandergos.terraindiffusionmc.platform.PlatformPaths;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;

/** Validated runtime configuration, atomically reloaded when the world-creation editor saves a profile. */
public final class TerrainDiffusionConfig {
    private static final String FILE_NAME = "terrain-diffusion-mc.properties";
    private static final String RESOURCE_PATH = "/" + FILE_NAME;

    private static final boolean DEFAULT_OFFLOAD_MODELS = true;
    private static final int DEFAULT_DECODER_BATCH_SIZE = 0;
    private static final int DEFAULT_HYDROLOGY_WORKER_THREADS = 2;
    private static final int DEFAULT_HYDROLOGY_MAX_IN_FLIGHT = 2;
    private static final int DEFAULT_EXPLORER_PORT = 19801;
    private static final int DEFAULT_TILE_SIZE = 256;
    private static final int DEFAULT_TERRAIN_REGION_CACHE_MAX_MIB = 64;
    private static final int DEFAULT_TERRAIN_REGION_CACHE_MAX_ENTRIES = 32;
    private static final int DEFAULT_PIPELINE_TENSOR_CACHE_MAX_MIB = 64;
    private static final int DEFAULT_HYDROLOGY_TILE_SIZE = 2048;
    private static final int DEFAULT_HYDROLOGY_ANALYSIS_HALO = 128;
    private static final int DEFAULT_HYDROLOGY_CACHE_MAX_MIB = 160;
    private static final int DEFAULT_HYDROLOGY_CACHE_MAX_ENTRIES = 5;
    private static final boolean DEFAULT_HYDROLOGY_DISK_CACHE_ENABLED = true;
    private static final int DEFAULT_HYDROLOGY_DISK_CACHE_MAX_MIB = 4096;

    // Hydrology model tuning. These change the generated river network, so they are folded into the
    // cache fingerprint; see HydrologyProvider.cacheFingerprint().
    private static final float DEFAULT_HYDROLOGY_MIN_VISIBLE_FLOW = 0.18f;
    private static final float DEFAULT_HYDROLOGY_RILL_FLOW = 0.08f;
    private static final float DEFAULT_HYDROLOGY_FLATLAND_START_FLOW = 2.80f;
    private static final float DEFAULT_HYDROLOGY_FLAT_RELIEF_METERS = 10.0f;
    private static final float DEFAULT_HYDROLOGY_HIGH_RELIEF_METERS = 72.0f;
    private static final float DEFAULT_HYDROLOGY_LAKE_MIN_DEPTH_METERS = 0.75f;
    private static final float DEFAULT_HYDROLOGY_LAKE_MAX_DEPTH_BLOCKS = 8.0f;
    private static final float DEFAULT_HYDROLOGY_LAKE_MIN_SPILLING_BALANCE = 0.20f;
    private static final float DEFAULT_HYDROLOGY_LAKE_MIN_RETAINED_FRACTION = 0.10f;
    private static final float DEFAULT_HYDROLOGY_LAKE_MAX_ENDORHEIC_DROP_FRACTION = 0.92f;
    private static final float DEFAULT_HYDROLOGY_CHANNEL_MIN_RADIUS_PX = 0.30f;
    private static final float DEFAULT_HYDROLOGY_CHANNEL_RADIUS_BOOST = 1.22f;
    private static final float DEFAULT_HYDROLOGY_CHANNEL_MAX_RADIUS_PX = 8.0f;
    private static final float DEFAULT_HYDROLOGY_CHANNEL_MAX_DEPTH_BLOCKS = 6.0f;
    // Raised from the original 0.48: that pinned the drawn centre-line to the flow path and left rivers
    // visibly straight. Meander migration needs room to move before a bend is worth anything.
    private static final float DEFAULT_HYDROLOGY_CHANNEL_MAX_DISPLACEMENT_PX = 3.20f;
    private static final float DEFAULT_HYDROLOGY_CHANNEL_MEANDER_RATE = 0.55f;
    private static final boolean DEFAULT_PERFORMANCE_TELEMETRY_ENABLED = false;
    private static final boolean DEFAULT_PERFORMANCE_REPORT_FILE_ENABLED = false;
    private static final boolean DEFAULT_PERFORMANCE_VRAM_SAMPLING_ENABLED = false;
    private static final int DEFAULT_PERFORMANCE_HEAP_SAMPLE_INTERVAL_MS = 25;
    private static final int DEFAULT_PERFORMANCE_VRAM_SAMPLE_INTERVAL_MS = 500;
    private static final String DEFAULT_PERFORMANCE_REPORT_FILE =
            "terrain-diffusion-cache/performance/terrain-performance.jsonl";

    private static volatile Settings SETTINGS = loadSettings();

    private TerrainDiffusionConfig() {
    }

    public enum SessionProfile {
        LOW_VRAM,
        BALANCED,
        FAST
    }

    public enum ModelValidationMode {
        NONE,
        FAST,
        FULL
    }

    public enum HardwarePreset {
        LOW_END(new HardwareSettings("auto", SessionProfile.LOW_VRAM, 1, 128,
                16, 8, 16, 1, 1, 64, 5, 2048)),
        BALANCED(new HardwareSettings("auto", SessionProfile.BALANCED, 4, 256,
                64, 32, 64, 2, 2, 192, 12, 4096)),
        HIGH_END(new HardwareSettings("auto", SessionProfile.FAST, 0, 512,
                256, 64, 256, 4, 2, 512, 32, 8192));

        private final HardwareSettings settings;

        HardwarePreset(HardwareSettings settings) {
            this.settings = settings;
        }

        public HardwareSettings settings() {
            return settings;
        }
    }

    /** Editable hardware settings exposed by the world-creation customization screen. */
    public record HardwareSettings(
            String inferenceDevice,
            SessionProfile sessionProfile,
            int decoderBatchSize,
            int tileSize,
            int terrainCacheMib,
            int terrainCacheEntries,
            int pipelineCacheMib,
            int hydrologyWorkerThreads,
            int hydrologyMaxInFlight,
            int hydrologyCacheMib,
            int hydrologyCacheEntries,
            int hydrologyDiskCacheMib) {

        public HardwareSettings {
            inferenceDevice = inferenceDevice == null
                    ? ""
                    : inferenceDevice.trim().toLowerCase(Locale.ROOT);
            if (!inferenceDevice.equals("auto")
                    && !inferenceDevice.equals("cpu")
                    && !inferenceDevice.equals("gpu")) {
                throw new IllegalArgumentException("Inference device must be auto, cpu, or gpu");
            }
            if (sessionProfile == null) {
                throw new IllegalArgumentException("Session profile is required");
            }
            requireRange("Decoder batch size", decoderBatchSize, 0, 8);
            if (tileSize < 64 || tileSize > 4096 || (tileSize & (tileSize - 1)) != 0) {
                throw new IllegalArgumentException("Tile size must be a power of two from 64 to 4096");
            }
            requirePositive("Terrain cache MiB", terrainCacheMib);
            requirePositive("Terrain cache entries", terrainCacheEntries);
            requirePositive("Pipeline cache MiB", pipelineCacheMib);
            requireRange("Hydrology worker threads", hydrologyWorkerThreads, 1, 4);
            requireRange("Hydrology max in flight", hydrologyMaxInFlight, 1, 2);
            requirePositive("Hydrology cache MiB", hydrologyCacheMib);
            requirePositive("Hydrology cache entries", hydrologyCacheEntries);
            requirePositive("Hydrology disk cache MiB", hydrologyDiskCacheMib);
        }

        private static void requirePositive(String name, int value) {
            if (value <= 0) throw new IllegalArgumentException(name + " must be positive");
        }

        private static void requireRange(String name, int value, int minimum, int maximum) {
            if (value < minimum || value > maximum) {
                throw new IllegalArgumentException(name + " must be between " + minimum + " and " + maximum);
            }
        }
    }

    /**
     * Hydrology model tuning. Unlike {@link HardwareSettings} these values change the generated river
     * network, so {@link #fingerprint()} feeds the hydrology cache discriminator: a world tuned with one
     * set of values never reuses tiles built with another.
     *
     * <p>Passed explicitly into the network builder rather than read from global state, so regression
     * tests stay deterministic and order-independent.</p>
     */
    public record HydrologyTuning(
            float minVisibleFlow,
            float rillFlow,
            float flatlandStartFlow,
            float flatReliefMeters,
            float highReliefMeters,
            float lakeMinDepthMeters,
            float lakeMaxDepthBlocks,
            float lakeMinSpillingBalance,
            float lakeMinRetainedFraction,
            float lakeMaxEndorheicDropFraction,
            float channelMinRadiusPx,
            float channelRadiusBoost,
            float channelMaxRadiusPx,
            float channelMaxDepthBlocks,
            float channelMaxDisplacementPx,
            float channelMeanderRate) {

        public static final HydrologyTuning DEFAULTS = new HydrologyTuning(
                DEFAULT_HYDROLOGY_MIN_VISIBLE_FLOW,
                DEFAULT_HYDROLOGY_RILL_FLOW,
                DEFAULT_HYDROLOGY_FLATLAND_START_FLOW,
                DEFAULT_HYDROLOGY_FLAT_RELIEF_METERS,
                DEFAULT_HYDROLOGY_HIGH_RELIEF_METERS,
                DEFAULT_HYDROLOGY_LAKE_MIN_DEPTH_METERS,
                DEFAULT_HYDROLOGY_LAKE_MAX_DEPTH_BLOCKS,
                DEFAULT_HYDROLOGY_LAKE_MIN_SPILLING_BALANCE,
                DEFAULT_HYDROLOGY_LAKE_MIN_RETAINED_FRACTION,
                DEFAULT_HYDROLOGY_LAKE_MAX_ENDORHEIC_DROP_FRACTION,
                DEFAULT_HYDROLOGY_CHANNEL_MIN_RADIUS_PX,
                DEFAULT_HYDROLOGY_CHANNEL_RADIUS_BOOST,
                DEFAULT_HYDROLOGY_CHANNEL_MAX_RADIUS_PX,
                DEFAULT_HYDROLOGY_CHANNEL_MAX_DEPTH_BLOCKS,
                DEFAULT_HYDROLOGY_CHANNEL_MAX_DISPLACEMENT_PX,
                DEFAULT_HYDROLOGY_CHANNEL_MEANDER_RATE);

        public HydrologyTuning {
            requireRange("Hydrology min visible flow", minVisibleFlow, 0.01f, 20.0f);
            requireRange("Hydrology rill flow", rillFlow, 0.0f, 20.0f);
            requireRange("Hydrology flatland start flow", flatlandStartFlow, 0.01f, 100.0f);
            requireRange("Hydrology flat relief metres", flatReliefMeters, 0.5f, 500.0f);
            requireRange("Hydrology high relief metres", highReliefMeters, 1.0f, 2000.0f);
            // Floored at the encodeWaterField lake/river threshold: generation may be stricter than the
            // tile format but never looser, or a shallower lake would encode as a river.
            requireRange("Hydrology lake min depth metres", lakeMinDepthMeters, 0.75f, 64.0f);
            requireRange("Hydrology lake max depth blocks", lakeMaxDepthBlocks, 1.0f, 128.0f);
            requireRange("Hydrology lake min spilling balance", lakeMinSpillingBalance, 0.0f, 1.0f);
            requireRange("Hydrology lake min retained fraction", lakeMinRetainedFraction, 0.0f, 1.0f);
            requireRange("Hydrology lake max endorheic drop fraction", lakeMaxEndorheicDropFraction, 0.0f, 1.0f);
            requireRange("Hydrology channel min radius px", channelMinRadiusPx, 0.05f, 64.0f);
            requireRange("Hydrology channel radius boost", channelRadiusBoost, 0.1f, 10.0f);
            requireRange("Hydrology channel max radius px", channelMaxRadiusPx, 0.5f, 128.0f);
            requireRange("Hydrology channel max depth blocks", channelMaxDepthBlocks, 1.0f, 128.0f);
            requireRange("Hydrology channel max displacement px", channelMaxDisplacementPx, 0.0f, 16.0f);
            requireRange("Hydrology channel meander rate", channelMeanderRate, 0.0f, 1.0f);

            if (rillFlow > minVisibleFlow) {
                throw new IllegalArgumentException("Hydrology rill flow must not exceed min visible flow");
            }
            if (channelMinRadiusPx > channelMaxRadiusPx) {
                throw new IllegalArgumentException("Hydrology channel min radius must not exceed max radius");
            }
            if (flatReliefMeters >= highReliefMeters) {
                throw new IllegalArgumentException("Hydrology flat relief must be below high relief");
            }
        }

        /**
         * Cache discriminator. Empty while every value is default, so worlds that never touch these knobs
         * keep reusing tiles generated before the settings existed.
         */
        public String fingerprint() {
            if (DEFAULTS.equals(this)) return "";
            int hash = 0x811c9dc5;
            for (float value : new float[]{
                    minVisibleFlow, rillFlow, flatlandStartFlow, flatReliefMeters, highReliefMeters,
                    lakeMinDepthMeters, lakeMaxDepthBlocks, lakeMinSpillingBalance,
                    lakeMinRetainedFraction, lakeMaxEndorheicDropFraction,
                    channelMinRadiusPx, channelRadiusBoost, channelMaxRadiusPx,
                    channelMaxDepthBlocks, channelMaxDisplacementPx, channelMeanderRate}) {
                int bits = Float.floatToIntBits(value);
                for (int shift = 0; shift < 32; shift += 8) {
                    hash = (hash ^ ((bits >>> shift) & 0xFF)) * 0x01000193;
                }
            }
            return "-x" + String.format(Locale.ROOT, "%08x", hash);
        }

        private static void requireRange(String name, float value, float minimum, float maximum) {
            if (!Float.isFinite(value) || value < minimum || value > maximum) {
                throw new IllegalArgumentException(name + " must be between " + minimum + " and " + maximum);
            }
        }
    }

    public static HydrologyTuning hydrologyTuning() {
        return SETTINGS.hydrologyTuning;
    }

    public static HardwareSettings hardwareSettings() {
        Settings settings = SETTINGS;
        return new HardwareSettings(
                settings.inferenceDevice,
                settings.sessionProfile,
                settings.decoderBatchSize,
                settings.tileSize,
                bytesToMib(settings.terrainRegionCacheMaxBytes),
                settings.terrainRegionCacheMaxEntries,
                bytesToMib(settings.pipelineTensorCacheMaxBytes),
                settings.hydrologyWorkerThreads,
                settings.hydrologyMaxInFlight,
                bytesToMib(settings.hydrologyCacheMaxBytes),
                settings.hydrologyCacheMaxEntries,
                bytesToMib(settings.hydrologyDiskCacheMaxBytes));
    }

    /** Persists a validated hardware profile while preserving unrelated configuration lines. */
    public static synchronized void applyHardwareSettings(HardwareSettings hardwareSettings) throws IOException {
        HardwareSettings validated = new HardwareSettings(
                hardwareSettings.inferenceDevice,
                hardwareSettings.sessionProfile,
                hardwareSettings.decoderBatchSize,
                hardwareSettings.tileSize,
                hardwareSettings.terrainCacheMib,
                hardwareSettings.terrainCacheEntries,
                hardwareSettings.pipelineCacheMib,
                hardwareSettings.hydrologyWorkerThreads,
                hardwareSettings.hydrologyMaxInFlight,
                hardwareSettings.hydrologyCacheMib,
                hardwareSettings.hydrologyCacheEntries,
                hardwareSettings.hydrologyDiskCacheMib);

        Map<String, String> updates = new LinkedHashMap<>();
        updates.put("inference.device", validated.inferenceDevice);
        updates.put("inference.session_profile", sessionProfileId(validated.sessionProfile));
        updates.put("inference.offload_models", String.valueOf(validated.sessionProfile == SessionProfile.LOW_VRAM));
        updates.put("inference.decoder_batch_size", String.valueOf(validated.decoderBatchSize));
        updates.put("tile_size", String.valueOf(validated.tileSize));
        updates.put("terrain_cache.max_mib", String.valueOf(validated.terrainCacheMib));
        updates.put("terrain_cache.max_entries", String.valueOf(validated.terrainCacheEntries));
        updates.put("pipeline_cache.tensor_max_mib", String.valueOf(validated.pipelineCacheMib));
        updates.put("hydrology.worker_threads", String.valueOf(validated.hydrologyWorkerThreads));
        updates.put("hydrology.max_in_flight", String.valueOf(validated.hydrologyMaxInFlight));
        updates.put("hydrology.cache.max_mib", String.valueOf(validated.hydrologyCacheMib));
        updates.put("hydrology.cache.max_entries", String.valueOf(validated.hydrologyCacheEntries));
        updates.put("hydrology.disk_cache.enabled", "true");
        updates.put("hydrology.disk_cache.max_mib", String.valueOf(validated.hydrologyDiskCacheMib));
        updateConfigFile(updates);
        SETTINGS = loadSettings();
    }

    /** Inference device: "cpu", "gpu", or "auto". */
    public static String inferenceDevice() {
        return SETTINGS.inferenceDevice;
    }

    public static boolean offloadModels() {
        return SETTINGS.sessionProfile == SessionProfile.LOW_VRAM;
    }

    public static SessionProfile sessionProfile() {
        return SETTINGS.sessionProfile;
    }

    /** 0 means choose automatically from the active provider. */
    public static int decoderBatchSize() {
        return SETTINGS.decoderBatchSize;
    }

    public static int hydrologyWorkerThreads() {
        return SETTINGS.hydrologyWorkerThreads;
    }

    public static int hydrologyMaxInFlight() {
        return SETTINGS.hydrologyMaxInFlight;
    }

    public static int explorerPort() {
        return SETTINGS.explorerPort;
    }

    /** Compatibility accessor. FAST and FULL both validate model identity. */
    public static boolean validateModel() {
        return SETTINGS.modelValidationMode != ModelValidationMode.NONE;
    }

    public static ModelValidationMode modelValidationMode() {
        return SETTINGS.modelValidationMode;
    }

    public static int spawnSearchInitialSize() {
        return SETTINGS.spawnSearchInitialSize;
    }

    public static int spawnSearchMaxSize() {
        return SETTINGS.spawnSearchMaxSize;
    }

    public static int tileSize() {
        return SETTINGS.tileSize;
    }

    public static int tileShift() {
        return SETTINGS.tileShift;
    }

    public static long terrainRegionCacheMaxBytes() {
        return SETTINGS.terrainRegionCacheMaxBytes;
    }

    public static int terrainRegionCacheMaxEntries() {
        return SETTINGS.terrainRegionCacheMaxEntries;
    }

    public static long pipelineTensorCacheMaxBytes() {
        return SETTINGS.pipelineTensorCacheMaxBytes;
    }

    public static int hydrologyTileSize() {
        return SETTINGS.hydrologyTileSize;
    }

    public static int hydrologyAnalysisHalo() {
        return SETTINGS.hydrologyAnalysisHalo;
    }

    public static long hydrologyCacheMaxBytes() {
        return SETTINGS.hydrologyCacheMaxBytes;
    }

    public static int hydrologyCacheMaxEntries() {
        return SETTINGS.hydrologyCacheMaxEntries;
    }

    public static boolean hydrologyDiskCacheEnabled() {
        return SETTINGS.hydrologyDiskCacheEnabled;
    }

    public static long hydrologyDiskCacheMaxBytes() {
        return SETTINGS.hydrologyDiskCacheMaxBytes;
    }

    public static String hydrologyDiskCacheNamespace() {
        return SETTINGS.hydrologyDiskCacheNamespace;
    }

    public static boolean performanceTelemetryEnabled() {
        return SETTINGS.performanceTelemetryEnabled;
    }

    public static boolean performanceReportFileEnabled() {
        return SETTINGS.performanceReportFileEnabled;
    }

    public static String performanceReportFile() {
        return SETTINGS.performanceReportFile;
    }

    public static int performanceHeapSampleIntervalMillis() {
        return SETTINGS.performanceHeapSampleIntervalMillis;
    }

    public static boolean performanceVramSamplingEnabled() {
        return SETTINGS.performanceVramSamplingEnabled;
    }

    public static int performanceVramSampleIntervalMillis() {
        return SETTINGS.performanceVramSampleIntervalMillis;
    }

    public static String buildVariant() {
        return SETTINGS.buildVariant;
    }

    private static Settings loadSettings() {
        Properties properties = new Properties();
        loadDefaults(properties);
        Path configPath = PlatformPaths.configDir().resolve(FILE_NAME);
        Properties overrides = loadOverrides(configPath);
        properties.putAll(overrides);

        String buildVariant = readBuildVariant();
        String inferenceDevice = readString(properties, "inference.device", "gpu");
        if ("cpu".equals(buildVariant)) {
            inferenceDevice = "auto";
        }

        int tileSize = validatedPowerOfTwo(properties, "tile_size", DEFAULT_TILE_SIZE, 64, 4096);
        int hydrologyTileSize = validatedPowerOfTwo(
                properties, "hydrology.tile_size", DEFAULT_HYDROLOGY_TILE_SIZE, 256, 4096);
        int hydrologyHalo = readPositiveInt(
                properties, "hydrology.analysis_halo", DEFAULT_HYDROLOGY_ANALYSIS_HALO);
        int maximumHalo = Math.max(1, hydrologyTileSize / 2);
        if (hydrologyHalo > maximumHalo) {
            warn("Invalid hydrology.analysis_halo: " + hydrologyHalo + ", clamping to " + maximumHalo);
            hydrologyHalo = maximumHalo;
        }

        int initialSpawnSize = readPositiveInt(properties, "spawn_search.initial_size", 16);
        int maximumSpawnSize = readPositiveInt(properties, "spawn_search.max_size", 128);
        if (maximumSpawnSize < initialSpawnSize) {
            warn("spawn_search.max_size is below initial_size; using " + initialSpawnSize);
            maximumSpawnSize = initialSpawnSize;
        }

        return new Settings(
                buildVariant,
                inferenceDevice,
                readSessionProfile(properties, overrides),
                readBoundedNonNegativeInt(properties, "inference.decoder_batch_size", DEFAULT_DECODER_BATCH_SIZE, 0, 8),
                readBoundedPositiveInt(properties, "hydrology.worker_threads", DEFAULT_HYDROLOGY_WORKER_THREADS, 1, 4),
                readBoundedPositiveInt(properties, "hydrology.max_in_flight", DEFAULT_HYDROLOGY_MAX_IN_FLIGHT, 1, 2),
                readBoundedPositiveInt(properties, "explorer.port", DEFAULT_EXPLORER_PORT, 1, 65535),
                readModelValidationMode(properties, overrides),
                initialSpawnSize,
                maximumSpawnSize,
                tileSize,
                Integer.numberOfTrailingZeros(tileSize),
                positiveMibToBytes(properties, "terrain_cache.max_mib", DEFAULT_TERRAIN_REGION_CACHE_MAX_MIB),
                readPositiveInt(properties, "terrain_cache.max_entries", DEFAULT_TERRAIN_REGION_CACHE_MAX_ENTRIES),
                positiveMibToBytes(properties, "pipeline_cache.tensor_max_mib", DEFAULT_PIPELINE_TENSOR_CACHE_MAX_MIB),
                hydrologyTileSize,
                hydrologyHalo,
                positiveMibToBytes(properties, "hydrology.cache.max_mib", DEFAULT_HYDROLOGY_CACHE_MAX_MIB),
                readPositiveInt(properties, "hydrology.cache.max_entries", DEFAULT_HYDROLOGY_CACHE_MAX_ENTRIES),
                readHydrologyDiskCacheEnabled(properties, overrides),
                positiveMibToBytes(properties, "hydrology.disk_cache.max_mib", DEFAULT_HYDROLOGY_DISK_CACHE_MAX_MIB),
                sanitizeSimpleValue(readRawString(properties, "hydrology.disk_cache.namespace", "default"), "default"),
                readHydrologyTuning(properties),
                readBoolean(properties, "performance.enabled", DEFAULT_PERFORMANCE_TELEMETRY_ENABLED),
                readBoolean(properties, "performance.report_file.enabled", DEFAULT_PERFORMANCE_REPORT_FILE_ENABLED),
                validatedRelativePath(properties, "performance.report_file", DEFAULT_PERFORMANCE_REPORT_FILE),
                readBoundedPositiveInt(properties, "performance.heap_sample_interval_ms",
                        DEFAULT_PERFORMANCE_HEAP_SAMPLE_INTERVAL_MS, 5, 5_000),
                readBoolean(properties, "performance.vram_sampling.enabled",
                        DEFAULT_PERFORMANCE_VRAM_SAMPLING_ENABLED),
                readBoundedPositiveInt(properties, "performance.vram_sample_interval_ms",
                        DEFAULT_PERFORMANCE_VRAM_SAMPLE_INTERVAL_MS, 100, 10_000)
        );
    }

    /**
     * Reads the hydrology model knobs. A rejected combination warns and falls back to the stock model
     * rather than failing world load, matching how every other invalid value here is handled.
     */
    private static HydrologyTuning readHydrologyTuning(Properties properties) {
        try {
            return new HydrologyTuning(
                    readBoundedFloat(properties, "hydrology.flow.min_visible",
                            DEFAULT_HYDROLOGY_MIN_VISIBLE_FLOW, 0.01f, 20.0f),
                    readBoundedFloat(properties, "hydrology.flow.rill",
                            DEFAULT_HYDROLOGY_RILL_FLOW, 0.0f, 20.0f),
                    readBoundedFloat(properties, "hydrology.flow.flatland_start",
                            DEFAULT_HYDROLOGY_FLATLAND_START_FLOW, 0.01f, 100.0f),
                    readBoundedFloat(properties, "hydrology.relief.flat_meters",
                            DEFAULT_HYDROLOGY_FLAT_RELIEF_METERS, 0.5f, 500.0f),
                    readBoundedFloat(properties, "hydrology.relief.high_meters",
                            DEFAULT_HYDROLOGY_HIGH_RELIEF_METERS, 1.0f, 2000.0f),
                    readBoundedFloat(properties, "hydrology.lake.min_depth_meters",
                            DEFAULT_HYDROLOGY_LAKE_MIN_DEPTH_METERS, 0.75f, 64.0f),
                    readBoundedFloat(properties, "hydrology.lake.max_depth_blocks",
                            DEFAULT_HYDROLOGY_LAKE_MAX_DEPTH_BLOCKS, 1.0f, 128.0f),
                    readBoundedFloat(properties, "hydrology.lake.min_spilling_balance",
                            DEFAULT_HYDROLOGY_LAKE_MIN_SPILLING_BALANCE, 0.0f, 1.0f),
                    readBoundedFloat(properties, "hydrology.lake.min_retained_fraction",
                            DEFAULT_HYDROLOGY_LAKE_MIN_RETAINED_FRACTION, 0.0f, 1.0f),
                    readBoundedFloat(properties, "hydrology.lake.max_endorheic_drop_fraction",
                            DEFAULT_HYDROLOGY_LAKE_MAX_ENDORHEIC_DROP_FRACTION, 0.0f, 1.0f),
                    readBoundedFloat(properties, "hydrology.channel.min_radius_px",
                            DEFAULT_HYDROLOGY_CHANNEL_MIN_RADIUS_PX, 0.05f, 64.0f),
                    readBoundedFloat(properties, "hydrology.channel.radius_boost",
                            DEFAULT_HYDROLOGY_CHANNEL_RADIUS_BOOST, 0.1f, 10.0f),
                    readBoundedFloat(properties, "hydrology.channel.max_radius_px",
                            DEFAULT_HYDROLOGY_CHANNEL_MAX_RADIUS_PX, 0.5f, 128.0f),
                    readBoundedFloat(properties, "hydrology.channel.max_depth_blocks",
                            DEFAULT_HYDROLOGY_CHANNEL_MAX_DEPTH_BLOCKS, 1.0f, 128.0f),
                    readBoundedFloat(properties, "hydrology.channel.max_centerline_displacement_px",
                            DEFAULT_HYDROLOGY_CHANNEL_MAX_DISPLACEMENT_PX, 0.0f, 16.0f),
                    readBoundedFloat(properties, "hydrology.channel.meander_rate",
                            DEFAULT_HYDROLOGY_CHANNEL_MEANDER_RATE, 0.0f, 1.0f));
        } catch (IllegalArgumentException exception) {
            warn("Invalid hydrology tuning: " + exception.getMessage() + ", using defaults");
            return HydrologyTuning.DEFAULTS;
        }
    }

    private static void loadDefaults(Properties properties) {
        try (InputStream in = TerrainDiffusionConfig.class.getResourceAsStream(RESOURCE_PATH)) {
            if (in != null) {
                properties.load(in);
                return;
            }
        } catch (IOException exception) {
            warn("Failed to load default config resource: " + exception.getMessage());
        }

        properties.setProperty("inference.device", "gpu");
        properties.setProperty("inference.offload_models", String.valueOf(DEFAULT_OFFLOAD_MODELS));
        properties.setProperty("inference.session_profile", "low_vram");
        properties.setProperty("inference.decoder_batch_size", String.valueOf(DEFAULT_DECODER_BATCH_SIZE));
        properties.setProperty("hydrology.worker_threads", String.valueOf(DEFAULT_HYDROLOGY_WORKER_THREADS));
        properties.setProperty("hydrology.max_in_flight", String.valueOf(DEFAULT_HYDROLOGY_MAX_IN_FLIGHT));
        properties.setProperty("model_validation.mode", "fast");
        properties.setProperty("tile_size", String.valueOf(DEFAULT_TILE_SIZE));
        properties.setProperty("terrain_cache.max_mib", String.valueOf(DEFAULT_TERRAIN_REGION_CACHE_MAX_MIB));
        properties.setProperty("terrain_cache.max_entries", String.valueOf(DEFAULT_TERRAIN_REGION_CACHE_MAX_ENTRIES));
        properties.setProperty("pipeline_cache.tensor_max_mib", String.valueOf(DEFAULT_PIPELINE_TENSOR_CACHE_MAX_MIB));
        properties.setProperty("hydrology.tile_size", String.valueOf(DEFAULT_HYDROLOGY_TILE_SIZE));
        properties.setProperty("hydrology.analysis_halo", String.valueOf(DEFAULT_HYDROLOGY_ANALYSIS_HALO));
        properties.setProperty("hydrology.cache.max_mib", String.valueOf(DEFAULT_HYDROLOGY_CACHE_MAX_MIB));
        properties.setProperty("hydrology.cache.max_entries", String.valueOf(DEFAULT_HYDROLOGY_CACHE_MAX_ENTRIES));
        properties.setProperty("hydrology.disk_cache.enabled", String.valueOf(DEFAULT_HYDROLOGY_DISK_CACHE_ENABLED));
        properties.setProperty("hydrology.disk_cache.max_mib", String.valueOf(DEFAULT_HYDROLOGY_DISK_CACHE_MAX_MIB));
        properties.setProperty("hydrology.disk_cache.namespace", "default");
        properties.setProperty("performance.enabled", String.valueOf(DEFAULT_PERFORMANCE_TELEMETRY_ENABLED));
        properties.setProperty("performance.report_file.enabled", String.valueOf(DEFAULT_PERFORMANCE_REPORT_FILE_ENABLED));
        properties.setProperty("performance.report_file", DEFAULT_PERFORMANCE_REPORT_FILE);
    }

    private static Properties loadOverrides(Path configPath) {
        Properties overrides = new Properties();
        try {
            Files.createDirectories(configPath.getParent());
            if (!Files.exists(configPath)) {
                writeConfig(configPath);
                return overrides;
            }
            try (InputStream in = Files.newInputStream(configPath)) {
                overrides.load(in);
            }
        } catch (IOException exception) {
            warn("Failed to read config file: " + exception.getMessage());
        }
        return overrides;
    }

    private static void writeConfig(Path configPath) {
        try (InputStream in = TerrainDiffusionConfig.class.getResourceAsStream(RESOURCE_PATH)) {
            if (in == null) {
                warn("Default config resource not found: " + RESOURCE_PATH);
                return;
            }
            Files.copy(in, configPath);
        } catch (IOException exception) {
            warn("Failed to copy default config resource: " + exception.getMessage());
        }
    }

    private static boolean readHydrologyDiskCacheEnabled(Properties properties, Properties overrides) {
        String configured = overrides.getProperty("hydrology.disk_cache.enabled");
        boolean legacyGeneratedDefault = configured != null
                && "false".equalsIgnoreCase(configured.trim())
                && !overrides.containsKey("hydrology.disk_cache.max_mib");
        if (legacyGeneratedDefault) {
            warn("Migrating legacy hydrology disk cache default from false to true; "
                    + "set hydrology.disk_cache.max_mib and keep enabled=false to disable it explicitly");
            return true;
        }
        return readBoolean(properties, "hydrology.disk_cache.enabled", DEFAULT_HYDROLOGY_DISK_CACHE_ENABLED);
    }


    private static SessionProfile readSessionProfile(Properties properties, Properties overrides) {
        String explicit = overrides.getProperty("inference.session_profile");
        if (explicit == null && overrides.containsKey("inference.offload_models")) {
            return readBoolean(overrides, "inference.offload_models", DEFAULT_OFFLOAD_MODELS)
                    ? SessionProfile.LOW_VRAM
                    : SessionProfile.FAST;
        }
        if (explicit == null) explicit = properties.getProperty("inference.session_profile");
        if (explicit != null) {
            return switch (explicit.trim().toLowerCase(Locale.ROOT)) {
                case "low_vram", "low-vram", "low" -> SessionProfile.LOW_VRAM;
                case "balanced", "balance" -> SessionProfile.BALANCED;
                case "fast", "resident" -> SessionProfile.FAST;
                default -> {
                    warn("Invalid inference.session_profile: " + explicit + ", using low_vram");
                    yield SessionProfile.LOW_VRAM;
                }
            };
        }
        return readBoolean(overrides, "inference.offload_models", DEFAULT_OFFLOAD_MODELS)
                ? SessionProfile.LOW_VRAM
                : SessionProfile.FAST;
    }

    private static ModelValidationMode readModelValidationMode(Properties properties, Properties overrides) {
        String explicit = overrides.getProperty("model_validation.mode");
        if (explicit == null && !overrides.containsKey("validate_model")) {
            explicit = properties.getProperty("model_validation.mode");
        }
        if (explicit != null) {
            return switch (explicit.trim().toLowerCase(Locale.ROOT)) {
                case "none", "off", "false" -> ModelValidationMode.NONE;
                case "full", "strict" -> ModelValidationMode.FULL;
                case "fast", "cached", "true" -> ModelValidationMode.FAST;
                default -> {
                    warn("Invalid model_validation.mode: " + explicit + ", using fast");
                    yield ModelValidationMode.FAST;
                }
            };
        }
        // Existing installations only have validate_model. Preserve false, migrate true to cached validation.
        return readBoolean(overrides, "validate_model", true)
                ? ModelValidationMode.FAST
                : ModelValidationMode.NONE;
    }

    private static String validatedRelativePath(Properties properties, String key, String defaultValue) {
        String value = readRawString(properties, key, defaultValue);
        if (value.isBlank()) return defaultValue;
        Path path = Path.of(value).normalize();
        if (path.isAbsolute() || path.startsWith("..")) {
            warn("Invalid " + key + ": " + value + ", using " + defaultValue);
            return defaultValue;
        }
        return path.toString();
    }

    private static int validatedPowerOfTwo(Properties properties, String key, int defaultValue,
                                            int minimum, int maximum) {
        int value = readInt(properties, key, defaultValue);
        if (value < minimum || value > maximum || (value & (value - 1)) != 0) {
            warn("Invalid " + key + ": " + value + ", using " + defaultValue);
            return defaultValue;
        }
        return value;
    }

    private static String readString(Properties properties, String key, String defaultValue) {
        return readRawString(properties, key, defaultValue).toLowerCase(Locale.ROOT);
    }

    private static String readRawString(Properties properties, String key, String defaultValue) {
        String value = properties.getProperty(key);
        return value == null ? defaultValue : value.trim();
    }

    private static boolean readBoolean(Properties properties, String key, boolean defaultValue) {
        String value = properties.getProperty(key);
        return value == null ? defaultValue : Boolean.parseBoolean(value.trim());
    }

    private static int readInt(Properties properties, String key, int defaultValue) {
        String value = properties.getProperty(key);
        if (value == null) return defaultValue;
        try {
            return Integer.parseInt(value.trim());
        } catch (NumberFormatException exception) {
            warn("Invalid int for " + key + ": " + value + ", using " + defaultValue);
            return defaultValue;
        }
    }

    private static int readPositiveInt(Properties properties, String key, int defaultValue) {
        int value = readInt(properties, key, defaultValue);
        if (value <= 0) {
            warn("Invalid positive int for " + key + ": " + value + ", using " + defaultValue);
            return defaultValue;
        }
        return value;
    }

    private static int readBoundedNonNegativeInt(Properties properties, String key, int defaultValue,
                                                 int minimum, int maximum) {
        int value = readInt(properties, key, defaultValue);
        if (value < minimum || value > maximum) {
            warn("Invalid value for " + key + ": " + value + ", using " + defaultValue);
            return defaultValue;
        }
        return value;
    }

    private static int readBoundedPositiveInt(Properties properties, String key, int defaultValue,
                                               int minimum, int maximum) {
        int value = readPositiveInt(properties, key, defaultValue);
        if (value < minimum || value > maximum) {
            warn("Invalid value for " + key + ": " + value + ", using " + defaultValue);
            return defaultValue;
        }
        return value;
    }

    private static float readBoundedFloat(Properties properties, String key, float defaultValue,
                                          float minimum, float maximum) {
        String raw = properties.getProperty(key);
        if (raw == null) return defaultValue;
        float value;
        try {
            value = Float.parseFloat(raw.trim());
        } catch (NumberFormatException exception) {
            warn("Invalid float for " + key + ": " + raw + ", using " + defaultValue);
            return defaultValue;
        }
        if (!Float.isFinite(value) || value < minimum || value > maximum) {
            warn("Invalid value for " + key + ": " + value + ", using " + defaultValue);
            return defaultValue;
        }
        return value;
    }

    private static long positiveMibToBytes(Properties properties, String key, int defaultMib) {
        return (long) readPositiveInt(properties, key, defaultMib) * 1024L * 1024L;
    }

    private static String sanitizeSimpleValue(String value, String fallback) {
        String sanitized = value.replaceAll("[^a-zA-Z0-9._-]", "_");
        return sanitized.isBlank() ? fallback : sanitized;
    }

    private static int bytesToMib(long bytes) {
        return Math.toIntExact(bytes / (1024L * 1024L));
    }

    private static String sessionProfileId(SessionProfile profile) {
        return switch (profile) {
            case LOW_VRAM -> "low_vram";
            case BALANCED -> "balanced";
            case FAST -> "fast";
        };
    }

    private static void updateConfigFile(Map<String, String> requestedUpdates) throws IOException {
        Path configPath = PlatformPaths.configDir().resolve(FILE_NAME);
        Files.createDirectories(configPath.getParent());
        if (!Files.exists(configPath)) writeConfig(configPath);

        List<String> sourceLines = Files.exists(configPath)
                ? Files.readAllLines(configPath, StandardCharsets.UTF_8)
                : List.of();
        Map<String, String> remaining = new LinkedHashMap<>(requestedUpdates);
        List<String> outputLines = new ArrayList<>(sourceLines.size() + remaining.size() + 2);
        for (String line : sourceLines) {
            String trimmed = line.trim();
            int separator = trimmed.indexOf('=');
            if (separator > 0 && !trimmed.startsWith("#") && !trimmed.startsWith("!")) {
                String key = trimmed.substring(0, separator).trim();
                String replacement = remaining.remove(key);
                if (replacement != null) {
                    outputLines.add(key + "=" + replacement);
                    continue;
                }
            }
            outputLines.add(line);
        }
        if (!remaining.isEmpty()) {
            if (!outputLines.isEmpty() && !outputLines.get(outputLines.size() - 1).isBlank()) {
                outputLines.add("");
            }
            outputLines.add("# Hardware settings saved from the world creation screen.");
            remaining.forEach((key, value) -> outputLines.add(key + "=" + value));
        }

        Path temporaryPath = configPath.resolveSibling(configPath.getFileName() + ".tmp");
        Files.write(temporaryPath, outputLines, StandardCharsets.UTF_8);
        try {
            Files.move(temporaryPath, configPath,
                    StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (java.nio.file.AtomicMoveNotSupportedException exception) {
            Files.move(temporaryPath, configPath, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static String readBuildVariant() {
        try (InputStream in = TerrainDiffusionConfig.class.getResourceAsStream("/build-variant.properties")) {
            if (in == null) return "unknown";
            Properties properties = new Properties();
            properties.load(in);
            return properties.getProperty("build.variant", "unknown").trim().toLowerCase(Locale.ROOT);
        } catch (IOException exception) {
            return "unknown";
        }
    }

    private static void warn(String message) {
        System.err.println(message);
    }

    private record Settings(
            String buildVariant,
            String inferenceDevice,
            SessionProfile sessionProfile,
            int decoderBatchSize,
            int hydrologyWorkerThreads,
            int hydrologyMaxInFlight,
            int explorerPort,
            ModelValidationMode modelValidationMode,
            int spawnSearchInitialSize,
            int spawnSearchMaxSize,
            int tileSize,
            int tileShift,
            long terrainRegionCacheMaxBytes,
            int terrainRegionCacheMaxEntries,
            long pipelineTensorCacheMaxBytes,
            int hydrologyTileSize,
            int hydrologyAnalysisHalo,
            long hydrologyCacheMaxBytes,
            int hydrologyCacheMaxEntries,
            boolean hydrologyDiskCacheEnabled,
            long hydrologyDiskCacheMaxBytes,
            String hydrologyDiskCacheNamespace,
            HydrologyTuning hydrologyTuning,
            boolean performanceTelemetryEnabled,
            boolean performanceReportFileEnabled,
            String performanceReportFile,
            int performanceHeapSampleIntervalMillis,
            boolean performanceVramSamplingEnabled,
            int performanceVramSampleIntervalMillis
    ) {
    }
}
