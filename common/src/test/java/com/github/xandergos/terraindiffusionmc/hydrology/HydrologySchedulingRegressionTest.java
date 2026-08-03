package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.performance.DeterministicHash;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/** Checks concurrent tile deduplication and bounded hydrology scheduling. */
public final class HydrologySchedulingRegressionTest {
    private HydrologySchedulingRegressionTest() {
    }

    public static void main(String[] args) throws Exception {
        Path root = Files.createTempDirectory("terrain-hydrology-scheduling");
        try {
            duplicateRequestsShareOneGeneration(root.resolve("dedup"));
            adjacentTilesOverlapWithinBudget(root.resolve("overlap"));
            System.out.println("Hydrology scheduling regression checks passed.");
        } finally {
            deleteRecursively(root);
        }
    }

    private static void duplicateRequestsShareOneGeneration(Path root) throws Exception {
        AtomicInteger generations = new AtomicInteger();
        HydrologyProvider provider = provider(root, generations, new AtomicInteger(), new AtomicInteger(), null);
        ExecutorService callers = Executors.newFixedThreadPool(4);
        CountDownLatch start = new CountDownLatch(1);
        List<Future<String>> futures = new ArrayList<>();
        for (int index = 0; index < 4; index++) {
            futures.add(callers.submit(() -> {
                start.await();
                return DeterministicHash.hydrologyRegion(
                        provider.getNativeRegion(77L, 1, 1, 10, 10, true));
            }));
        }
        start.countDown();
        String expected = futures.get(0).get();
        for (Future<String> future : futures) require(expected.equals(future.get()), "Concurrent results differ");
        callers.shutdownNow();
        require(generations.get() == 1, "Duplicate tile requests generated " + generations.get() + " times");
    }

    private static void adjacentTilesOverlapWithinBudget(Path root) {
        AtomicInteger generations = new AtomicInteger();
        AtomicInteger active = new AtomicInteger();
        AtomicInteger maximum = new AtomicInteger();
        HydrologyProvider provider = provider(root, generations, active, maximum, 80L);
        provider.getNativeRegion(91L, 0, 0, 128, 128, true);
        require(generations.get() == 4, "Expected four adjacent tile generations");
        require(maximum.get() >= 2, "Adjacent tiles did not overlap CPU work");
        require(maximum.get() <= 2, "Hydrology work exceeded the configured in-flight budget");
    }

    private static HydrologyProvider provider(Path root, AtomicInteger generations,
                                              AtomicInteger active, AtomicInteger maximum, Long sleepMillis) {
        return new HydrologyProvider((i0, j0, size, halo) -> {
            generations.incrementAndGet();
            int now = active.incrementAndGet();
            maximum.accumulateAndGet(now, Math::max);
            try {
                if (sleepMillis != null) Thread.sleep(sleepMillis);
                return generatedTile(i0, j0, size);
            } catch (InterruptedException exception) {
                Thread.currentThread().interrupt();
                throw new RuntimeException(exception);
            } finally {
                active.decrementAndGet();
            }
        }, 64, 8, 8, 64L * 64L * 16L, false, root);
    }

    private static HydrologyProvider.HydrologyTile generatedTile(int originI, int originJ, int size) {
        int cells = size * size;
        short[] elevation = new short[cells];
        byte[] water = new byte[cells];
        short[] surface = new short[cells];
        short[] biomes = new short[cells];
        for (int row = 0; row < size; row++) {
            for (int col = 0; col < size; col++) {
                int index = row * size + col;
                elevation[index] = (short) (originI + originJ + row - col);
                water[index] = (byte) ((row + col) & 0x7f);
                surface[index] = (short) (120 + row / 4);
                biomes[index] = (short) ((row * 3 + col * 5) & 31);
            }
        }
        return new HydrologyProvider.HydrologyTile(
                originI, originJ, elevation, water, surface, biomes, size, size);
    }

    private static void deleteRecursively(Path root) throws Exception {
        if (!Files.exists(root)) return;
        try (var paths = Files.walk(root)) {
            paths.sorted((a, b) -> b.compareTo(a)).forEach(path -> {
                try {
                    Files.deleteIfExists(path);
                } catch (Exception ignored) {
                }
            });
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
