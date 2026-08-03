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
        importedCatchmentsCrossDryLocalWindows();
        broadDownstreamChannelsRemainBroad();
        centerlineRemainsContinuousAndSmoothed();
        spillingLakeDoesNotBypassChannelThresholds();
        climateBalanceControlsLakeOutlets();
        warmClimateLossIsContinuous();
        connectedLakeUsesOneWaterPlane();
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

    private static void importedCatchmentsCrossDryLocalWindows() {
        float[] externalRunoff = new float[CELLS];
        externalRunoff[2 * WIDTH + WIDTH / 2] = 24.0f;
        byte[] desertClasses = new byte[CELLS];
        Arrays.fill(desertClasses, FluvialRiverNetwork.HYDROLOGY_CLASS_DESERT);
        FluvialRiverNetwork.RiverResult result = FluvialRiverNetwork.buildWithClasses(
                0, 0, gentlePlane(), climate(34.0f, 160.0f, 85.0f), desertClasses, externalRunoff,
                HEIGHT, WIDTH, PIXEL_SIZE_METRES);
        require(countVisibleRiver(result, null, (short) -1) > 0,
                "An established macro catchment disappeared inside a dry local window");
    }


    private static void broadDownstreamChannelsRemainBroad() {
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
        require(maximumVisibleRiverWidth(result) >= 20,
                "Large downstream channels lost their broad river profile");
    }

    private static void centerlineRemainsContinuousAndSmoothed() {
        float[] elevation = new float[CELLS];
        short[] biomes = filledBiomes(TerrainBiomeCatalog.JUNGLE);
        for (int row = 0; row < HEIGHT; row++) {
            for (int col = 0; col < WIDTH; col++) {
                elevation[row * WIDTH + col] = 1_250.0f - row * 4.2f
                        + Math.abs(col - WIDTH / 2) * 7.5f;
            }
        }
        FluvialRiverNetwork.RiverResult result = FluvialRiverNetwork.build(
                0, 0, elevation, wetClimate(2_300.0f), biomes,
                HEIGHT, WIDTH, PIXEL_SIZE_METRES);

        int longestRowRun = 0;
        int currentRowRun = 0;
        int smoothRows = 0;
        for (int row = 0; row < HEIGHT; row++) {
            float maximum = 0.0f;
            int distinctStrengths = 0;
            int[] strengthBits = new int[WIDTH];
            for (int col = 0; col < WIDTH; col++) {
                float strength = result.riverStrength()[row * WIDTH + col];
                maximum = Math.max(maximum, strength);
                if (strength < 0.018f) continue;
                int bits = Float.floatToIntBits(strength);
                boolean seen = false;
                for (int index = 0; index < distinctStrengths; index++) {
                    if (strengthBits[index] == bits) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) strengthBits[distinctStrengths++] = bits;
            }
            if (maximum >= 0.10f) {
                currentRowRun++;
                longestRowRun = Math.max(longestRowRun, currentRowRun);
            } else {
                currentRowRun = 0;
            }
            if (distinctStrengths >= 4) smoothRows++;
        }
        require(longestRowRun >= HEIGHT / 2,
                "The smoothed river centerline contains a long downstream gap");
        require(smoothRows >= 8,
                "River cross-sections lost their smooth center-to-bank gradient");
    }

    private static void spillingLakeDoesNotBypassChannelThresholds() {
        float[] basin = testBasin();
        short[] jungle = filledBiomes(TerrainBiomeCatalog.JUNGLE);
        FluvialRiverNetwork.RiverResult result = FluvialRiverNetwork.build(
                0, 0, basin, climate(24.0f, 2_200.0f, 20.0f), jungle,
                HEIGHT, WIDTH, 10.0f);
        require(countVisibleLake(result) > 0,
                "The low-runoff spillway fixture produced no visible lake");
        require(countVisibleRiver(result, null, (short) -1) == 0,
                "A spilling lake bypassed normal channel flow and length thresholds");
    }

    private static void connectedLakeUsesOneWaterPlane() {
        float[] basin = testBasin();
        short[] jungle = filledBiomes(TerrainBiomeCatalog.JUNGLE);
        FluvialRiverNetwork.RiverResult result = FluvialRiverNetwork.build(
                0, 0, basin, climate(28.0f, 2_200.0f, 30.0f), jungle,
                HEIGHT, WIDTH, PIXEL_SIZE_METRES);
        int expectedSurface = Integer.MIN_VALUE;
        int lakeCells = 0;
        for (int index = 0; index < CELLS; index++) {
            if (result.lakeDepth()[index] < 0.75f) continue;
            lakeCells++;
            int surface = Math.round(result.waterSurface()[index]);
            if (expectedSurface == Integer.MIN_VALUE) expectedSurface = surface;
            require(surface == expectedSurface,
                    "A connected lake was assigned more than one water plane");
        }
        require(lakeCells > 0, "The lake continuity fixture produced no lake");
    }

    private static void climateBalanceControlsLakeOutlets() {
        float[] basin = testBasin();

        short[] desert = filledBiomes(TerrainBiomeCatalog.DESERT);
        FluvialRiverNetwork.RiverResult arid = FluvialRiverNetwork.build(
                0, 0, basin, climate(35.0f, 180.0f, 90.0f), desert,
                HEIGHT, WIDTH, PIXEL_SIZE_METRES);
        int aridLakeCells = countVisibleLake(arid);
        require(aridLakeCells > 0, "A deep arid basin lost all retained water");
        require(countVisibleRiver(arid, null, (short) -1) == 0,
                "An endorheic arid lake forced a phantom outlet river");

        short[] jungle = filledBiomes(TerrainBiomeCatalog.JUNGLE);
        FluvialRiverNetwork.RiverResult humid = FluvialRiverNetwork.build(
                0, 0, basin, climate(28.0f, 2_200.0f, 30.0f), jungle,
                HEIGHT, WIDTH, PIXEL_SIZE_METRES);
        int humidLakeCells = countVisibleLake(humid);
        require(humidLakeCells > aridLakeCells * 2,
                "Warm arid and warm humid basins retain nearly the same lake area");
        require(countVisibleRiver(humid, null, (short) -1) > 0,
                "A humid lake reaching its spillway did not create an outlet channel");
    }

    private static void warmClimateLossIsContinuous() {
        float temperateRunoff = FluvialRiverNetwork.warmClimateRunoffRetention(
                12.0f, 900.0f, 35.0f);
        float humidTropicalRunoff = FluvialRiverNetwork.warmClimateRunoffRetention(
                34.0f, 2_200.0f, 30.0f);
        float aridTropicalRunoff = FluvialRiverNetwork.warmClimateRunoffRetention(
                34.0f, 180.0f, 90.0f);
        require(temperateRunoff == 1.0f,
                "Temperate runoff was reduced by the warm-climate policy");
        require(aridTropicalRunoff < humidTropicalRunoff,
                "Hot dry and hot humid catchments retain the same runoff");
        require(humidTropicalRunoff < temperateRunoff,
                "Hot humid catchments received no evaporative reduction");

        float coldDryLakeLoss = FluvialRiverNetwork.warmClimateLakeEvaporationLoss(
                4.0f, 180.0f, 90.0f);
        float hotDryLakeLoss = FluvialRiverNetwork.warmClimateLakeEvaporationLoss(
                34.0f, 180.0f, 90.0f);
        require(coldDryLakeLoss == 0.0f,
                "Cold dry basins were treated as hot evaporating lakes");
        require(hotDryLakeLoss > 0.75f,
                "Hot dry lake evaporation is still too weak");
    }


    private static float[] testBasin() {
        float[] basin = new float[CELLS];
        Arrays.fill(basin, 160.0f);
        for (int row = 1; row < HEIGHT - 1; row++) {
            for (int col = 1; col < WIDTH - 1; col++) {
                basin[row * WIDTH + col] = 140.0f + row * 0.05f;
            }
        }
        for (int row = 25; row < 70; row++) {
            for (int col = 25; col < 70; col++) {
                float dr = row - 47.0f;
                float dc = col - 47.0f;
                if (dr * dr + dc * dc < 400.0f) {
                    basin[row * WIDTH + col] = 105.0f
                            + (float) Math.sqrt(dr * dr + dc * dc) * 0.15f;
                }
            }
        }
        for (int step = 0; step < 48; step++) {
            int row = 47 + step;
            int col = 47 + step / 2;
            if (row < HEIGHT && col < WIDTH) {
                int index = row * WIDTH + col;
                basin[index] = Math.min(basin[index], 119.0f - step * 0.5f);
            }
        }
        return basin;
    }

    private static int maximumVisibleRiverWidth(FluvialRiverNetwork.RiverResult result) {
        int maximum = 0;
        for (int row = 0; row < HEIGHT; row++) {
            int run = 0;
            for (int col = 0; col < WIDTH; col++) {
                if (result.riverStrength()[row * WIDTH + col] >= 0.018f) {
                    maximum = Math.max(maximum, ++run);
                } else {
                    run = 0;
                }
            }
        }
        return maximum;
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
        return climate(10.0f, precipitationMm, 40.0f);
    }

    private static float[] climate(float temperatureC, float precipitationMm, float precipitationCv) {
        float[] climate = new float[5 * CELLS];
        for (int index = 0; index < CELLS; index++) {
            climate[index] = temperatureC;
            climate[CELLS + index] = 0.8f;
            climate[2 * CELLS + index] = precipitationMm;
            climate[3 * CELLS + index] = precipitationCv;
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
