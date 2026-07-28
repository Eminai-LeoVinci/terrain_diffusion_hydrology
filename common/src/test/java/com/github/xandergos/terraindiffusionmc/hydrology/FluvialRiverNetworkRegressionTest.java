package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeCatalog;

import java.util.Arrays;

/**
 * Dependency-free regression smoke test for the version-independent hydrology core.
 *
 * <p>Run with assertions enabled or invoke {@link #main(String[])} directly. Keeping this test free of Minecraft and
 * JUnit dependencies makes the drainage rules testable even when the Gradle/Minecraft toolchain is unavailable.</p>
 */
public final class FluvialRiverNetworkRegressionTest {
    private static final int HEIGHT = 96;
    private static final int WIDTH = 96;
    private static final int CELLS = HEIGHT * WIDTH;
    private static final float PIXEL_SIZE_METRES = 256.0f;

    private FluvialRiverNetworkRegressionTest() {
    }

    public static void main(String[] args) {
        flatlandHeadwatersAreClampedButWetlandsAreNot();
        desertsCannotStartRivers();
        establishedRiversCrossDeserts();
        desertLakeReductionKeepsLargeOutletLakes();
        System.out.println("FluvialRiverNetwork regression smoke test passed.");
    }

    private static void flatlandHeadwatersAreClampedButWetlandsAreNot() {
        float[] elevation = gentlePlane();
        short[] plains = filledBiomes(TerrainBiomeCatalog.PLAINS);
        short[] swamp = filledBiomes(TerrainBiomeCatalog.SWAMP);
        float[] climate = wetClimate(1_800.0f);

        FluvialRiverNetwork.RiverResult plainsResult = FluvialRiverNetwork.build(
                0, 0, elevation, climate, plains, HEIGHT, WIDTH, PIXEL_SIZE_METRES);
        FluvialRiverNetwork.RiverResult swampResult = FluvialRiverNetwork.build(
                0, 0, elevation, climate, swamp, HEIGHT, WIDTH, PIXEL_SIZE_METRES);

        int plainsWater = countVisibleRiver(plainsResult, null, (short) -1);
        int swampWater = countVisibleRiver(swampResult, null, (short) -1);
        require(plainsWater > 0, "Flatland clamping removed every valid river");
        require(plainsWater * 4 < swampWater,
                "Flatland clamping is not materially stronger than the wetland exception");
    }

    private static void desertsCannotStartRivers() {
        short[] desert = filledBiomes(TerrainBiomeCatalog.DESERT);
        FluvialRiverNetwork.RiverResult result = FluvialRiverNetwork.build(
                0, 0, gentlePlane(), wetClimate(1_800.0f), desert,
                HEIGHT, WIDTH, PIXEL_SIZE_METRES);
        require(countVisibleRiver(result, null, (short) -1) == 0,
                "A desert-only slope created a new river headwater");
    }

    private static void establishedRiversCrossDeserts() {
        float[] elevation = new float[CELLS];
        short[] biomes = new short[CELLS];
        for (int row = 0; row < HEIGHT; row++) {
            for (int col = 0; col < WIDTH; col++) {
                int index = row * WIDTH + col;
                elevation[index] = 1_200.0f - row * 4.0f + Math.abs(col - WIDTH / 2) * 7.0f;
                biomes[index] = row < 45 ? TerrainBiomeCatalog.PLAINS : TerrainBiomeCatalog.DESERT;
            }
        }

        FluvialRiverNetwork.RiverResult result = FluvialRiverNetwork.build(
                0, 0, elevation, wetClimate(2_200.0f), biomes,
                HEIGHT, WIDTH, PIXEL_SIZE_METRES);
        int desertRiver = countVisibleRiver(result, biomes, TerrainBiomeCatalog.DESERT);
        require(desertRiver > 0, "An established upland river stopped at the desert boundary");

        float maximumDepthMetres = 0.0f;
        for (int index = 0; index < CELLS; index++) {
            if (!Float.isFinite(result.waterSurface()[index]) || result.riverStrength()[index] < 0.8f) continue;
            maximumDepthMetres = Math.max(maximumDepthMetres,
                    result.waterSurface()[index] - result.adjustedElevation()[index]);
        }
        require(maximumDepthMetres >= PIXEL_SIZE_METRES * 2.0f,
                "Large channels do not carve a navigable centre bed");
    }

    private static void desertLakeReductionKeepsLargeOutletLakes() {
        short[] desert = filledBiomes(TerrainBiomeCatalog.DESERT);

        float[] smallBasin = new float[CELLS];
        Arrays.fill(smallBasin, 130.0f);
        for (int row = 44; row < 51; row++) {
            for (int col = 44; col < 51; col++) {
                smallBasin[row * WIDTH + col] = 118.0f;
            }
        }
        smallBasin[47 * WIDTH + 47] = 110.0f;
        FluvialRiverNetwork.RiverResult small = FluvialRiverNetwork.build(
                0, 0, smallBasin, wetClimate(2_200.0f), desert,
                HEIGHT, WIDTH, PIXEL_SIZE_METRES);
        require(countVisibleLake(small) == 0, "A small desert depression survived lake reduction");

        float[] largeBasin = new float[CELLS];
        Arrays.fill(largeBasin, 160.0f);
        for (int row = 1; row < HEIGHT - 1; row++) {
            for (int col = 1; col < WIDTH - 1; col++) {
                largeBasin[row * WIDTH + col] = 140.0f + row * 0.05f;
            }
        }
        for (int row = 25; row < 70; row++) {
            for (int col = 25; col < 70; col++) {
                float dr = row - 47.0f;
                float dc = col - 47.0f;
                if (dr * dr + dc * dc < 400.0f) {
                    largeBasin[row * WIDTH + col] = 105.0f
                            + (float) Math.sqrt(dr * dr + dc * dc) * 0.15f;
                }
            }
        }
        for (int step = 0; step < 48; step++) {
            int row = 47 + step;
            int col = 47 + step / 2;
            if (row < HEIGHT && col < WIDTH) {
                int index = row * WIDTH + col;
                largeBasin[index] = Math.min(largeBasin[index], 119.0f - step * 0.5f);
            }
        }

        FluvialRiverNetwork.RiverResult large = FluvialRiverNetwork.build(
                0, 0, largeBasin, wetClimate(2_200.0f), desert,
                HEIGHT, WIDTH, PIXEL_SIZE_METRES);
        require(countVisibleLake(large) > 0, "A large desert lake was incorrectly removed");
        require(countVisibleRiver(large, null, (short) -1) > 0,
                "A large desert lake with an outlet did not create an outlet channel");
    }

    private static float[] gentlePlane() {
        float[] elevation = new float[CELLS];
        for (int row = 0; row < HEIGHT; row++) {
            for (int col = 0; col < WIDTH; col++) {
                elevation[row * WIDTH + col] = 700.0f - row - col * 0.03f;
            }
        }
        return elevation;
    }

    private static float[] wetClimate(float precipitationMm) {
        float[] climate = new float[5 * CELLS];
        for (int index = 0; index < CELLS; index++) {
            climate[index] = 10.0f;
            climate[CELLS + index] = 0.8f;
            climate[2 * CELLS + index] = precipitationMm;
            climate[3 * CELLS + index] = 40.0f;
        }
        return climate;
    }

    private static short[] filledBiomes(short biome) {
        short[] biomes = new short[CELLS];
        Arrays.fill(biomes, biome);
        return biomes;
    }

    private static int countVisibleRiver(
            FluvialRiverNetwork.RiverResult result,
            short[] biomes,
            short requiredBiome) {
        int count = 0;
        for (int index = 0; index < CELLS; index++) {
            if (biomes != null && requiredBiome >= 0 && biomes[index] != requiredBiome) continue;
            if (result.riverStrength()[index] >= 0.018f) count++;
        }
        return count;
    }

    private static int countVisibleLake(FluvialRiverNetwork.RiverResult result) {
        int count = 0;
        for (float depth : result.lakeDepth()) {
            if (depth >= 0.75f) count++;
        }
        return count;
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
