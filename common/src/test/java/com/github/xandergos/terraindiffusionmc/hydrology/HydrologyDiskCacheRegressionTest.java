package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.performance.DeterministicHash;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.concurrent.atomic.AtomicInteger;

/** Dependency-free checks for persisted hydrology tile reuse and corruption recovery. */
public final class HydrologyDiskCacheRegressionTest {
    private static final int TILE_SIZE = 16;
    private static final int HALO = 2;
    private static final long SEED = 0x4D595DF4D0F33173L;

    private HydrologyDiskCacheRegressionTest() {
    }

    public static void main(String[] args) throws Exception {
        Path cacheRoot = Files.createTempDirectory("terrain-diffusion-hydrology-cache-test-");
        try {
            AtomicInteger initialGenerations = new AtomicInteger();
            HydrologyProvider initial = provider(cacheRoot, initialGenerations);
            String expectedHash = hash(initial);
            require(initialGenerations.get() == 1,
                    "Expected one initial tile generation, got " + initialGenerations.get());
            require(HydrologyProvider.awaitPendingDiskWrites(5_000L),
                    "Timed out while writing the hydrology cache");

            AtomicInteger warmGenerations = new AtomicInteger();
            HydrologyProvider warm = provider(cacheRoot, warmGenerations);
            String warmHash = hash(warm);
            require(expectedHash.equals(warmHash), "Persisted hydrology changed after reload");
            require(warmGenerations.get() == 0,
                    "Warm disk cache unexpectedly regenerated " + warmGenerations.get() + " tile(s)");

            Path cacheFile = findSingleCacheFile(cacheRoot);
            Files.write(cacheFile, new byte[] {0x00, 0x01, 0x02, 0x03});

            AtomicInteger recoveryGenerations = new AtomicInteger();
            HydrologyProvider recovered = provider(cacheRoot, recoveryGenerations);
            String recoveredHash = hash(recovered);
            require(expectedHash.equals(recoveredHash), "Hydrology changed after corrupt-cache recovery");
            require(recoveryGenerations.get() == 1,
                    "Corrupt cache should regenerate exactly one tile, got " + recoveryGenerations.get());
            require(HydrologyProvider.awaitPendingDiskWrites(5_000L),
                    "Timed out while replacing the invalid hydrology cache");
        } finally {
            deleteRecursively(cacheRoot);
        }
        System.out.println("Hydrology disk cache regression checks passed.");
    }

    private static HydrologyProvider provider(Path cacheRoot, AtomicInteger generations) {
        return new HydrologyProvider(
                (originI, originJ, size, halo) -> {
                    generations.incrementAndGet();
                    return generatedTile(originI, originJ, size);
                },
                TILE_SIZE,
                HALO,
                4,
                8L * 1024L * 1024L,
                true,
                64L * 1024L * 1024L,
                cacheRoot
        );
    }

    private static String hash(HydrologyProvider provider) {
        return DeterministicHash.hydrologyRegion(provider.getNativeRegion(
                SEED, -512, -512, -496, -496, true));
    }

    private static HydrologyProvider.HydrologyTile generatedTile(int originI, int originJ, int size) {
        int cells = Math.multiplyExact(size, size);
        short[] elevation = new short[cells];
        byte[] water = new byte[cells];
        short[] surface = new short[cells];
        short[] biomes = new short[cells];
        for (int row = 0; row < size; row++) {
            for (int col = 0; col < size; col++) {
                int index = row * size + col;
                long mixed = mix(SEED, originI + row, originJ + col);
                int terrainHeight = (int) Math.floorMod(mixed, 2_000L) - 500;
                elevation[index] = (short) terrainHeight;
                boolean wet = (mixed & 7L) == 0L;
                water[index] = wet ? (byte) (1 + ((mixed >>> 8) & 63L)) : 0;
                surface[index] = wet
                        ? (short) Math.min(Short.MAX_VALUE, terrainHeight + 2)
                        : HeightmapData.NO_FLUVIAL_WATER;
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

    private static Path findSingleCacheFile(Path cacheRoot) throws IOException {
        try (java.util.stream.Stream<Path> files = Files.walk(cacheRoot)) {
            return files.filter(path -> Files.isRegularFile(path)
                            && path.getFileName().toString().endsWith(".tdh"))
                    .findFirst()
                    .orElseThrow(() -> new AssertionError("No hydrology cache file was written"));
        }
    }

    private static void deleteRecursively(Path root) throws IOException {
        if (!Files.exists(root)) return;
        try (java.util.stream.Stream<Path> paths = Files.walk(root)) {
            for (Path path : paths.sorted(Comparator.reverseOrder()).toList()) {
                Files.deleteIfExists(path);
            }
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
