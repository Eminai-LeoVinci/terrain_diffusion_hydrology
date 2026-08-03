package com.github.xandergos.terraindiffusionmc.performance;

import com.github.xandergos.terraindiffusionmc.hydrology.HydrologyProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.OnnxModel;
import com.github.xandergos.terraindiffusionmc.pipeline.PipelineModels;
import com.github.xandergos.terraindiffusionmc.platform.PlatformPaths;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/** Headless runner used by the external benchmark matrix script. */
public final class PerformanceBenchmark {
    private PerformanceBenchmark() {
    }

    public static void main(String[] args) throws Exception {
        Map<String, String> options = parseArgs(args);
        long seed = Long.parseLong(options.getOrDefault("seed", "-5408366058459925370"));
        int scale = Integer.parseInt(options.getOrDefault("scale", "2"));
        int size = Integer.parseInt(options.getOrDefault("size", "256"));
        String mode = options.getOrDefault("mode", "cold").toLowerCase(Locale.ROOT);
        String scenario = options.getOrDefault("scenario", "plain").toLowerCase(Locale.ROOT);

        Path gameDir = Path.of(options.getOrDefault("game-dir", "build/performance-game")).toAbsolutePath().normalize();
        Path configDir = Path.of(options.getOrDefault("config-dir", gameDir.resolve("config").toString()))
                .toAbsolutePath().normalize();
        Files.createDirectories(gameDir);
        Files.createDirectories(configDir);
        PlatformPaths.configure(configDir, gameDir);
        String modelDirectory = options.get("model-dir");
        if (modelDirectory != null) {
            System.setProperty(PlatformPaths.DEV_MODEL_DIRECTORY_PROPERTY,
                    Path.of(modelDirectory).toAbsolutePath().normalize().toString());
        }

        PipelineModels.load();
        PipelineModels.awaitLoad();
        LocalTerrainProvider.init(seed);
        LocalTerrainProvider provider = LocalTerrainProvider.getInstance();

        int nativeI;
        int nativeJ;
        if (options.containsKey("i0") && options.containsKey("j0")) {
            nativeI = Integer.parseInt(options.get("i0"));
            nativeJ = Integer.parseInt(options.get("j0"));
        } else {
            int[] discovered = discoverScenario(scenario);
            nativeI = discovered[0];
            nativeJ = discovered[1];
            LocalTerrainProvider.clearCache();
        }

        int blockI = Math.multiplyExact(nativeI, scale);
        int blockJ = Math.multiplyExact(nativeJ, scale);
        LocalTerrainProvider.HeightmapData result;
        switch (mode) {
            case "cold" -> {
                LocalTerrainProvider.clearCache();
                result = provider.fetchHeightmapAtScale(blockI, blockJ, blockI + size, blockJ + size, scale);
            }
            case "adjacent" -> {
                LocalTerrainProvider.clearCache();
                provider.fetchHeightmapAtScale(blockI, blockJ, blockI + size, blockJ + size, scale);
                result = provider.fetchHeightmapAtScale(blockI, blockJ + size, blockI + size, blockJ + size * 2, scale);
            }
            case "hot" -> {
                LocalTerrainProvider.clearCache();
                provider.fetchHeightmapAtScale(blockI, blockJ, blockI + size, blockJ + size, scale);
                result = provider.fetchHeightmapAtScale(blockI, blockJ, blockI + size, blockJ + size, scale);
            }
            case "restart" -> result = provider.fetchHeightmapAtScale(
                    blockI, blockJ, blockI + size, blockJ + size, scale);
            default -> throw new IllegalArgumentException("Unknown mode: " + mode);
        }

        String hash = DeterministicHash.heightmap(result);
        if (!HydrologyProvider.awaitPendingDiskWrites(120_000L)) {
            throw new IllegalStateException("Timed out while flushing hydrology cache writes");
        }
        Path snapshot = Path.of(options.getOrDefault("snapshot", gameDir.resolve("performance-snapshot.json").toString()));
        PerformanceTelemetry.writeGlobalSnapshot(snapshot);
        System.out.printf(Locale.ROOT,
                "BENCHMARK_RESULT provider=%s seed=%d scenario=%s scale=%d mode=%s i0=%d j0=%d hash=%s%n",
                OnnxModel.getResolvedInferenceProvider(), seed, scenario, scale, mode, nativeI, nativeJ, hash);
    }

    private static int[] discoverScenario(String scenario) throws Exception {
        int radius = 256;
        int size = radius * 2;
        float[] elevation = LocalTerrainProvider.getPipelineData(-radius, -radius, radius, radius, false)[0];
        int bestIndex = 0;
        double bestScore = Double.POSITIVE_INFINITY;
        for (int row = 1; row < size - 1; row++) {
            for (int col = 1; col < size - 1; col++) {
                int index = row * size + col;
                float value = elevation[index];
                float relief = localRelief(elevation, size, row, col);
                double score = switch (scenario) {
                    case "coast" -> Math.abs(value) + (crossesSeaLevel(elevation, size, row, col) ? 0.0 : 500.0);
                    case "mountain" -> -(value + relief * 8.0);
                    case "plain" -> Math.abs(value - 180.0) + relief * 25.0 + (value <= 5.0 ? 1_000.0 : 0.0);
                    default -> throw new IllegalArgumentException("Unknown scenario: " + scenario);
                };
                if (score < bestScore) {
                    bestScore = score;
                    bestIndex = index;
                }
            }
        }
        int row = bestIndex / size;
        int col = bestIndex % size;
        return new int[]{row - radius - 64, col - radius - 64};
    }

    private static float localRelief(float[] elevation, int width, int row, int col) {
        float minimum = Float.POSITIVE_INFINITY;
        float maximum = Float.NEGATIVE_INFINITY;
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                float value = elevation[(row + dr) * width + col + dc];
                minimum = Math.min(minimum, value);
                maximum = Math.max(maximum, value);
            }
        }
        return maximum - minimum;
    }

    private static boolean crossesSeaLevel(float[] elevation, int width, int row, int col) {
        boolean land = false;
        boolean water = false;
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                float value = elevation[(row + dr) * width + col + dc];
                land |= value > 0.0f;
                water |= value <= 0.0f;
            }
        }
        return land && water;
    }

    private static Map<String, String> parseArgs(String[] args) {
        Map<String, String> values = new HashMap<>();
        for (String arg : args) {
            if (!arg.startsWith("--")) throw new IllegalArgumentException("Expected --key=value, got " + arg);
            int separator = arg.indexOf('=');
            if (separator < 3) throw new IllegalArgumentException("Expected --key=value, got " + arg);
            values.put(arg.substring(2, separator), arg.substring(separator + 1));
        }
        return values;
    }
}
