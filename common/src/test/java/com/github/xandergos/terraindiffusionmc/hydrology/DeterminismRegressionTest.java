package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeCatalog;
import com.github.xandergos.terraindiffusionmc.performance.DeterministicHash;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/** Dependency-free checks for request-order and worker-count determinism. */
public final class DeterminismRegressionTest {
    private static final int TILE_SIZE = 32;
    private static final int HALO = 3;
    private static final int REGION_START = -63;
    private static final int REGION_END = 71;
    private static final long[] SEEDS = {0L, -5408366058459925370L, 0x6A09E667F3BCC909L};

    private DeterminismRegressionTest() {
    }

    public static void main(String[] args) throws Exception {
        for (long seed : SEEDS) {
            providerHashIsIndependentOfRequestOrder(seed);
            providerHashIsIndependentOfWorkerCount(seed);
            riverHashIsIndependentOfWorkerCount(seed);
        }
        System.out.println("Determinism regression checks passed.");
    }

    private static void providerHashIsIndependentOfRequestOrder(long seed) {
        List<Bounds> requests = requestSet();
        HydrologyProvider forward = provider(seed, "forward");
        for (Bounds request : requests) request.read(forward, seed);
        String forwardHash = fullHash(forward, seed);

        Collections.reverse(requests);
        HydrologyProvider reverse = provider(seed, "reverse");
        for (Bounds request : requests) request.read(reverse, seed);
        String reverseHash = fullHash(reverse, seed);
        require(forwardHash.equals(reverseHash),
                "Hydrology changed with request order for seed " + seed + ": " + forwardHash + " != " + reverseHash);
    }

    private static void providerHashIsIndependentOfWorkerCount(long seed) throws Exception {
        List<Bounds> requests = requestSet();
        Collections.shuffle(requests, new Random(seed));

        HydrologyProvider single = provider(seed, "single");
        for (Bounds request : requests) request.read(single, seed);
        String singleHash = fullHash(single, seed);

        HydrologyProvider parallel = provider(seed, "parallel");
        ExecutorService workers = Executors.newFixedThreadPool(4);
        try {
            List<Future<?>> futures = new ArrayList<>();
            for (Bounds request : requests) {
                futures.add(workers.submit(() -> request.read(parallel, seed)));
            }
            for (Future<?> future : futures) future.get();
        } finally {
            workers.shutdownNow();
        }
        String parallelHash = fullHash(parallel, seed);
        require(singleHash.equals(parallelHash),
                "Hydrology changed with worker count for seed " + seed + ": " + singleHash + " != " + parallelHash);
    }

    private static void riverHashIsIndependentOfWorkerCount(long seed) throws Exception {
        int height = 128;
        int width = 144;
        int cells = height * width;
        float[] elevation = new float[cells];
        float[] climate = new float[5 * cells];
        short[] biomes = new short[cells];
        for (int row = 0; row < height; row++) {
            for (int col = 0; col < width; col++) {
                int index = row * width + col;
                long mixed = mix(seed, row - 64, col - 72);
                float roughness = ((mixed >>> 40) & 0xFFFF) / 65535.0f;
                float valley = Math.abs(col - width * 0.52f) * 3.2f;
                elevation[index] = 1_400.0f - row * 5.0f + valley + roughness * 18.0f;
                climate[index] = 9.0f;
                climate[cells + index] = 0.7f;
                climate[2 * cells + index] = 1_600.0f + roughness * 500.0f;
                climate[3 * cells + index] = 30.0f;
                biomes[index] = TerrainBiomeCatalog.PLAINS;
            }
        }

        String reference = DeterministicHash.riverResult(FluvialRiverNetwork.build(
                -64, -72, elevation, climate, biomes, height, width, 256.0f));
        ExecutorService workers = Executors.newFixedThreadPool(4);
        try {
            List<Future<String>> futures = new ArrayList<>();
            for (int run = 0; run < 8; run++) {
                futures.add(workers.submit(() -> DeterministicHash.riverResult(FluvialRiverNetwork.build(
                        -64, -72, elevation, climate, biomes, height, width, 256.0f))));
            }
            for (Future<String> future : futures) {
                String actual = future.get();
                require(reference.equals(actual),
                        "River network changed across concurrent runs for seed " + seed);
            }
        } finally {
            workers.shutdownNow();
        }
    }

    private static HydrologyProvider provider(long contentSeed, String name) {
        Path ignoredDiskRoot = Path.of("build", "determinism-cache", name + "-" + Long.toUnsignedString(contentSeed));
        return new HydrologyProvider(
                (coreI0, coreJ0, coreSize, halo) -> generatedTile(contentSeed, coreI0, coreJ0, coreSize),
                TILE_SIZE, HALO, 64, 64L * 1024L * 1024L, false, ignoredDiskRoot);
    }

    private static HydrologyProvider.HydrologyTile generatedTile(long seed, int originI, int originJ, int size) {
        int cells = size * size;
        short[] elevation = new short[cells];
        byte[] water = new byte[cells];
        short[] surface = new short[cells];
        short[] biomes = new short[cells];
        for (int row = 0; row < size; row++) {
            for (int col = 0; col < size; col++) {
                int index = row * size + col;
                int worldI = originI + row;
                int worldJ = originJ + col;
                long mixed = mix(seed, worldI, worldJ);
                int height = (int) Math.floorMod(mixed, 4_000L) - 1_000;
                elevation[index] = (short) height;
                boolean wet = (mixed & 15L) == 0L;
                water[index] = wet ? (byte) (1 + ((mixed >>> 8) & 63L)) : 0;
                surface[index] = wet ? (short) Math.min(Short.MAX_VALUE, height + 3) : Short.MIN_VALUE;
                biomes[index] = (short) Math.floorMod(mixed >>> 16, 64L);
            }
        }
        return new HydrologyProvider.HydrologyTile(
                originI, originJ, elevation, water, surface, biomes, size, size);
    }

    private static long mix(long seed, int i, int j) {
        long value = seed ^ (i * 0x9E3779B97F4A7C15L) ^ (j * 0xC2B2AE3D27D4EB4FL);
        value ^= value >>> 30;
        value *= 0xBF58476D1CE4E5B9L;
        value ^= value >>> 27;
        value *= 0x94D049BB133111EBL;
        return value ^ (value >>> 31);
    }

    private static List<Bounds> requestSet() {
        List<Bounds> requests = new ArrayList<>();
        requests.add(new Bounds(-63, -63, -7, -5));
        requests.add(new Bounds(-31, 11, 37, 71));
        requests.add(new Bounds(0, -48, 71, 16));
        requests.add(new Bounds(-50, -4, 22, 55));
        requests.add(new Bounds(17, 17, 67, 69));
        return requests;
    }

    private static String fullHash(HydrologyProvider provider, long seed) {
        return DeterministicHash.hydrologyRegion(provider.getNativeRegion(
                seed, REGION_START, REGION_START, REGION_END, REGION_END, true));
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private record Bounds(int i1, int j1, int i2, int j2) {
        private void read(HydrologyProvider provider, long seed) {
            provider.getNativeRegion(seed, i1, j1, i2, j2, true);
        }
    }
}
