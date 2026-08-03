package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeCatalog;
import com.github.xandergos.terraindiffusionmc.hydrology.FluvialRiverNetwork;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceStage;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceTelemetry;

import java.util.Arrays;

/**
 * Climate-based biome classifier.
 *
 * <p>The returned values are internal TerrainBiomeCatalog indexes. They are not
 * Minecraft registry IDs. Version-specific code resolves each catalog index to
 * the matching vanilla biome key, with fallbacks for older versions.</p>
 */
public final class BiomeClassifier {

    private static final int DETAIL_SHORELINE_PADDING = 24;

    // Fixed-seed noise instances (matching Python's module-level _TEMP_NOISE etc.)
    private static final FastNoiseLite TEMP_NOISE, TEMP_NOISE_FINE;
    private static final FastNoiseLite PRECIP_NOISE;
    private static final FastNoiseLite SNOW_NOISE, SNOW_NOISE_FINE;
    private static final FastNoiseLite BIOME_VARIANT_NOISE, CHERRY_GROVE_NOISE, PALE_GARDEN_NOISE;
    private static final FastNoiseLite FOREST_CLEARING_NOISE, FLOWER_PATCH_NOISE;

    static {
        TEMP_NOISE = makeFnl(12345, 1f/500f, 3, 2f, 0.5f);
        TEMP_NOISE_FINE = makeFnl(54321, 1f/128f, 2, 2f, 0.5f);
        PRECIP_NOISE = makeFnl(12345, 1f/500f, 5, 2f, 0.5f);
        SNOW_NOISE = makeFnl(12345, 1f/500f, 3, 2f, 0.5f);
        SNOW_NOISE_FINE = makeFnl(54321, 1f/128f, 2, 2f, 0.5f);
        BIOME_VARIANT_NOISE = makeFnl(24680, 1f/650f, 3, 2f, 0.55f);

        CHERRY_GROVE_NOISE = makeFnl(97531, 1f/320f, 3, 2f, 0.55f);
        PALE_GARDEN_NOISE = makeFnl(86420, 1f/280f, 3, 2f, 0.55f);

        FOREST_CLEARING_NOISE = makeFnl(112233, 1f/260f, 3, 2f, 0.54f);
        FLOWER_PATCH_NOISE = makeFnl(445566, 1f/220f, 3, 2f, 0.54f);
    }

    /** Extra elevation/climate pixels used by Explorer detail biome rendering. */
    public static int detailShorelinePadding() {
        return DETAIL_SHORELINE_PADDING;
    }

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

    /**
     * Classify biomes for a grid of pixels.
     *
     * @param elev       elevation in meters, (H, W) row-major
     * @param climate    climate data (5, H, W) row-major or null
     * @param i0         top-left row in world space (for noise sampling)
     * @param j0         top-left col in world space
     * @param elevPadded elevation with 1-pixel padding, (H+2, W+2) row-major
     * @param H          height
     * @param W          width
     * @param pixelSizeM physical size of one pixel in meters
     * @return short array (H, W) with TerrainBiomeCatalog indexes
     */
    public static short[] classify(float[] elev, float[] climate, int i0, int j0,
                                    float[] elevPadded, int H, int W, float pixelSizeM) {
        try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.BIOMES)) {
            int cells = Math.multiplyExact(H, W);
            short[] out = new short[cells];
            Arrays.fill(out, TerrainBiomeCatalog.PLAINS);

            if (climate == null || climate.length < 4 * cells) {
                return out;
            }

            float[] slopeRatio = computeSlopeRatio(elevPadded, H, W, pixelSizeM);
            CoastlineIntegral coastline = CoastlineIntegral.build(elev, H, W);
            MutableClimateSample sample = new MutableClimateSample();

            for (int r = 0; r < H; r++) {
                int rowOffset = r * W;
                float ny = i0 + r;
                for (int c = 0; c < W; c++) {
                    int idx = rowOffset + c;
                    float nx = j0 + c;
                    float tempNoise = 0.4f * TEMP_NOISE.GetNoise(nx, ny)
                            + 0.2f * TEMP_NOISE_FINE.GetNoise(nx, ny);
                    float precipNoiseFactor = 1.0f + 0.2f * PRECIP_NOISE.GetNoise(nx, ny);
                    float snowNoise = 3.0f * SNOW_NOISE.GetNoise(nx, ny)
                            + 2.0f * SNOW_NOISE_FINE.GetNoise(nx, ny);
                    float variantNoise = BIOME_VARIANT_NOISE.GetNoise(nx, ny);
                    float cherryNoise = CHERRY_GROVE_NOISE.GetNoise(nx, ny);
                    float paleNoise = PALE_GARDEN_NOISE.GetNoise(nx, ny);
                    float clearingNoise = FOREST_CLEARING_NOISE.GetNoise(nx, ny);
                    float flowerNoise = FLOWER_PATCH_NOISE.GetNoise(nx, ny);
                    boolean coastlineCandidate = coastline.isCandidate(
                            r, c, elev[idx], slopeRatio[idx]);
                    out[idx] = classifyPixel(elev[idx], climate, H, W, idx, tempNoise,
                            precipNoiseFactor, snowNoise, variantNoise, cherryNoise, paleNoise,
                            clearingNoise, flowerNoise, slopeRatio[idx], coastlineCandidate, sample);
                }
            }

            smoothIsolatedTransitions(out, H, W);
            smoothOrganicTransitions(out, H, W);
            return out;
        }
    }

    /**
     * Produces only the compact ecological classes required by drainage routing.
     * It deliberately skips shoreline detection and neighbourhood smoothing.
     */
    public static byte[] classifyHydrology(float[] elev, float[] climate, int i0, int j0,
                                           float[] elevPadded, int H, int W, float pixelSizeM) {
        int cells = Math.multiplyExact(H, W);
        byte[] out = new byte[cells];
        if (climate == null || climate.length < 4 * cells) {
            return out;
        }

        for (int r = 0; r < H; r++) {
            int rowOffset = r * W;
            float ny = i0 + r;
            for (int c = 0; c < W; c++) {
                int index = rowOffset + c;
                float elevation = elev[index];
                if (elevation <= 0.0f) continue;

                float nx = j0 + c;
                float temperature = climate[index]
                        + 0.4f * TEMP_NOISE.GetNoise(nx, ny)
                        + 0.2f * TEMP_NOISE_FINE.GetNoise(nx, ny);
                float precipitation = Math.max(0.0f, climate[2 * cells + index])
                        * (1.0f + 0.2f * PRECIP_NOISE.GetNoise(nx, ny));
                float temperatureSeasonality = climate[cells + index] / 100.0f;
                float precipitationCv = climate[3 * cells + index];

                float effectiveTemperature = Math.max(0.0f,
                        temperature + 0.5f * temperatureSeasonality);
                float potentialEvapotranspiration = Math.max(250.0f,
                        250.0f + 25.0f * effectiveTemperature
                                + 0.7f * effectiveTemperature * effectiveTemperature);
                float moisture = precipitation / Math.max(1.0f, potentialEvapotranspiration);
                moisture *= 1.0f - 0.35f * clamp01(precipitationCv / 100.0f);

                float amplitude = temperatureSeasonality * 1.414f;
                float growingSeason;
                if (amplitude < 0.1f) {
                    growingSeason = temperature > 5.0f ? 365.0f : 0.0f;
                } else {
                    float threshold = (5.0f - temperature) / amplitude;
                    if (threshold <= -1.0f) growingSeason = 365.0f;
                    else if (threshold >= 1.0f) growingSeason = 0.0f;
                    else growingSeason = 365.0f * (0.5f
                            - (float) Math.asin(clamp(threshold, -1.0f, 1.0f)) / (float) Math.PI);
                }
                float treeMoisture = moisture
                        * clamp01((growingSeason - 60.0f) / 90.0f);
                boolean highland = elevation > 900.0f;
                boolean mountains = elevation > 2500.0f;
                boolean warm = temperature >= 20.0f;
                boolean hot = temperature >= 26.0f;

                if (warm && treeMoisture < 0.20f && moisture < 0.18f
                        && precipitation < 220.0f && !highland) {
                    out[index] = FluvialRiverNetwork.HYDROLOGY_CLASS_DESERT;
                    continue;
                }

                boolean aridLowland = warm && treeMoisture < 0.50f
                        && (moisture < 0.32f || precipitation < 420.0f);
                boolean aridHighland = mountains && warm && treeMoisture >= 0.50f;
                if (aridLowland || aridHighland) {
                    out[index] = FluvialRiverNetwork.HYDROLOGY_CLASS_ARID;
                    continue;
                }

                boolean hotJungle = hot && treeMoisture >= 0.50f && moisture >= 0.45f;
                boolean warmWetland = warm && !highland && treeMoisture >= 0.80f
                        && moisture >= 0.75f && precipitation >= 650.0f;
                boolean warmRainforest = warm && treeMoisture >= 1.30f;
                if (hotJungle || warmWetland || warmRainforest) {
                    out[index] = FluvialRiverNetwork.HYDROLOGY_CLASS_WETLAND;
                }
            }
        }
        return out;
    }

    private static void smoothIsolatedTransitions(short[] biomes, int H, int W) {
        short[] src = biomes.clone();
        int[] counts = new int[TerrainBiomeCatalog.THE_VOID + 1];
        short[] touched = new short[9];
        for (int r = 1; r < H - 1; r++) {
            for (int c = 1; c < W - 1; c++) {
                int idx = r * W + c;
                short current = src[idx];
                if (isHardBoundaryBiome(current)) continue;

                int packed = dominantNeighbourhood(src, W, r, c, 1, current,
                        false, counts, touched);
                short best = (short) (packed & 0x7F);
                int bestCount = (packed >>> 7) & 0x1F;
                int currentCount = (packed >>> 12) & 0x1F;

                if (currentCount <= 2 && best != current && bestCount >= 5) {
                    biomes[idx] = best;
                }
            }
        }
    }

    private static void smoothOrganicTransitions(short[] biomes, int H, int W) {
        short[] src = biomes.clone();
        int[] counts = new int[TerrainBiomeCatalog.THE_VOID + 1];
        short[] touched = new short[25];

        for (int r = 1; r < H - 1; r++) {
            for (int c = 1; c < W - 1; c++) {
                int idx = r * W + c;
                short current = src[idx];
                if (!isBlendableLandBiome(current)) continue;

                int packed = dominantNeighbourhood(src, W, r, c, 1, current,
                        true, counts, touched);
                short best = (short) (packed & 0x7F);
                int bestCount = (packed >>> 7) & 0x1F;
                int currentCount = (packed >>> 12) & 0x1F;
                if (best != current && bestCount >= 6 && currentCount <= 3) {
                    biomes[idx] = best;
                }
            }
        }

        src = biomes.clone();
        for (int r = 2; r < H - 2; r++) {
            for (int c = 2; c < W - 2; c++) {
                int idx = r * W + c;
                short current = src[idx];
                if (!isBlendableLandBiome(current)) continue;

                int packed = dominantNeighbourhood(src, W, r, c, 2, current,
                        true, counts, touched);
                short best = (short) (packed & 0x7F);
                int bestCount = (packed >>> 7) & 0x1F;
                int currentCount = (packed >>> 12) & 0x1F;
                if (best != current && bestCount >= 15 && currentCount <= 7) {
                    biomes[idx] = best;
                }
            }
        }
    }

    /**
     * Counts each cell in the neighbourhood exactly once. The packed result stores
     * biome id, dominant count and current-biome count without allocating a helper object.
     */
    private static int dominantNeighbourhood(short[] src, int width, int row, int col, int radius,
                                             short current, boolean blendableOnly,
                                             int[] counts, short[] touched) {
        int touchedCount = 0;
        for (int dr = -radius; dr <= radius; dr++) {
            int offset = (row + dr) * width + col - radius;
            for (int dc = -radius; dc <= radius; dc++) {
                short candidate = src[offset + dc + radius];
                boolean accepted = blendableOnly
                        ? isBlendableLandBiome(candidate)
                        : !isHardBoundaryBiome(candidate);
                if (!accepted) continue;
                int biome = candidate & 0xFFFF;
                if (counts[biome]++ == 0) {
                    touched[touchedCount++] = candidate;
                }
            }
        }

        short best = current;
        int bestCount = 0;
        for (int index = 0; index < touchedCount; index++) {
            short candidate = touched[index];
            int count = counts[candidate & 0xFFFF];
            if (count > bestCount) {
                bestCount = count;
                best = candidate;
            }
        }
        int currentCount = counts[current & 0xFFFF];
        for (int index = 0; index < touchedCount; index++) {
            counts[touched[index] & 0xFFFF] = 0;
        }
        return (best & 0x7F) | (bestCount << 7) | (currentCount << 12);
    }

    private static boolean isBlendableLandBiome(short biome) {
        if (isHardBoundaryBiome(biome)) return false;
        return biome != TerrainBiomeCatalog.RIVER
                && biome != TerrainBiomeCatalog.FROZEN_RIVER
                && biome != TerrainBiomeCatalog.LUSH_CAVES
                && biome != TerrainBiomeCatalog.DRIPSTONE_CAVES
                && biome != TerrainBiomeCatalog.DEEP_DARK;
    }

    private static boolean isHardBoundaryBiome(short biome) {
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
                || biome == TerrainBiomeCatalog.STONY_SHORE
                || biome == TerrainBiomeCatalog.FROZEN_PEAKS
                || biome == TerrainBiomeCatalog.JAGGED_PEAKS
                || biome == TerrainBiomeCatalog.STONY_PEAKS;
    }

    private static short classifyPixel(float elevation, float[] climate, int H, int W, int idx,
                                       float tempNoise, float precipNoiseFactor, float snowNoise,
                                       float variantNoise, float cherryNoise, float paleNoise, float clearingNoise, float flowerNoise,
                                       float slope, boolean coastline, MutableClimateSample sample) {
        float altM = Math.max(0f, elevation);

        // Climate channels: [0]=temp, [1]=t_season, [2]=precip, [3]=p_cv
        float temp = climate[idx] + tempNoise;
        float tSeason = climate[H * W + idx];
        float precip = Math.max(0f, climate[2 * H * W + idx]) * precipNoiseFactor;
        float pCV = climate[3 * H * W + idx];

        float tStd = tSeason / 100f;
        float tEff = Math.max(0f, temp + 0.5f * tStd);
        float pet = Math.max(250f, 250f + 25f * tEff + 0.7f * tEff * tEff);
        float aridity = precip / Math.max(1f, pet);
        float seasonPenalty = 1f - 0.35f * clamp01(pCV / 100f);
        float treeMoisture = aridity * seasonPenalty;

        float amplitude = tStd * 1.414f;
        float growingSeason;
        if (amplitude < 0.1f) {
            growingSeason = temp > 5f ? 365f : 0f;
        } else {
            float x = (5f - temp) / amplitude;
            if (x <= -1f) growingSeason = 365f;
            else if (x >= 1f) growingSeason = 0f;
            else growingSeason = 365f * (0.5f - (float) Math.asin(clamp(x, -1f, 1f)) / (float) Math.PI);
        }

        float gsFactor = clamp01((growingSeason - 60f) / (150f - 60f));
        float effTreeMoisture = treeMoisture * gsFactor;

        float moistureFactor = clamp01((treeMoisture - 0.35f) / 0.45f);
        float bareThreshold = 0.7f + (1.19f - 0.7f) * moistureFactor;

        boolean treesNone = effTreeMoisture < 0.2f;
        boolean tooArid = treeMoisture < 0.05f;
        boolean tooCold = growingSeason < 60f;
        boolean barren = tooArid || tooCold;
        boolean treesSparse = !treesNone && effTreeMoisture < 0.5f;
        boolean treesForest = !treesNone && effTreeMoisture >= 0.5f && effTreeMoisture < 0.8f;
        boolean treesDense = !treesNone && effTreeMoisture >= 0.8f && effTreeMoisture < 1.3f;
        boolean treesRainforest = !treesNone && effTreeMoisture >= 1.3f;

        boolean slopeMedium = slope >= 0.62f && slope < bareThreshold;
        boolean slopeBare = slope >= bareThreshold;
        if (slopeMedium) {
            if (treesForest || treesDense || treesRainforest) treesSparse = true;
            treesForest = false;
            treesDense = false;
            treesRainforest = false;
        }
        if (slopeBare) {
            treesNone = true;
            treesSparse = false;
            treesForest = false;
            treesDense = false;
            treesRainforest = false;
        }

        float treeCoverage;
        if (treesRainforest) treeCoverage = 1.00f;
        else if (treesDense) treeCoverage = 0.85f;
        else if (treesForest) treeCoverage = 0.62f;
        else if (treesSparse) treeCoverage = 0.35f;
        else treeCoverage = 0.00f;
        float sparsity = clamp01(1.0f - treeCoverage);

        float snowTemp = temp + snowNoise;
        boolean isSteep = slope > 0.78f;

        boolean hasSnow = (snowTemp < -2f || (altM > 800f && snowTemp < -0.5f))
                && precip > 150f && !isSteep;

        boolean isOcean = elevation < 0f;
        boolean deepOcean = elevation < -250f;

        boolean beachBand = coastline;
        boolean mountains = altM > 2500f;
        boolean highland = altM > 900f;
        boolean lowland = altM < 200f;
        boolean frozen = temp < -5f;
        boolean cold = temp >= -5f && temp < 5f;
        boolean cool = temp >= 5f && temp < 12f;
        boolean temperate = temp >= 12f && temp < 20f;
        boolean warm = temp >= 20f && temp < 26f;
        boolean hot = temp >= 26f;

        sample.set(altM, temp, tSeason, precip, pCV,
                treeMoisture, aridity, treeMoisture, treeCoverage, sparsity, slope, growingSeason,
                isOcean, hasSnow, slopeBare, mountains, lowland);

        short biome;
        if (isOcean) {
            biome = selectOcean(temp, deepOcean);
        } else if (beachBand && !mountains) {
            biome = selectBeach(sample, frozen || hasSnow, slopeMedium);
        } else if (mountains) {
            biome = selectMountain(sample, frozen, cold, cool, warm, hot, barren,
                    treesNone, treesSparse, treesForest, treesDense, treesRainforest, variantNoise, cherryNoise);
        } else {
            biome = selectLowland(sample, frozen, cold, cool, temperate, warm, hot, barren,
                    treesNone, treesSparse, treesForest, treesDense, treesRainforest, highland, variantNoise, cherryNoise, paleNoise, clearingNoise, flowerNoise);
        }

        if (slopeBare && !isOcean && !mountains) {
            biome = hasSnow ? TerrainBiomeCatalog.FROZEN_PEAKS : TerrainBiomeCatalog.STONY_PEAKS;
        }

        return biome;
    }

    private static short selectOcean(float temp, boolean deep) {
        if (temp < -5f) return deep ? TerrainBiomeCatalog.DEEP_FROZEN_OCEAN : TerrainBiomeCatalog.FROZEN_OCEAN;
        if (temp < 5f) return deep ? TerrainBiomeCatalog.DEEP_COLD_OCEAN : TerrainBiomeCatalog.COLD_OCEAN;
        if (temp < 20f) return deep ? TerrainBiomeCatalog.DEEP_OCEAN : TerrainBiomeCatalog.OCEAN;
        if (temp < 26f) return deep ? TerrainBiomeCatalog.DEEP_LUKEWARM_OCEAN : TerrainBiomeCatalog.LUKEWARM_OCEAN;
        return TerrainBiomeCatalog.WARM_OCEAN;
    }

    private static short selectBeach(MutableClimateSample sample, boolean snowy, boolean stony) {
        if (stony || sample.slope() > 0.28f) return TerrainBiomeCatalog.STONY_SHORE;
        if (snowy || sample.temperatureC() < 1f) return TerrainBiomeCatalog.SNOWY_BEACH;
        return TerrainBiomeCatalog.BEACH;
    }

    private static short selectMountain(MutableClimateSample sample, boolean frozen, boolean cold, boolean cool,
                                        boolean warm, boolean hot, boolean barren, boolean treesNone,
                                        boolean treesSparse, boolean treesForest, boolean treesDense,
                                        boolean treesRainforest, float variantNoise, float cherryNoise) {
        if (sample.bareSlope()) {
            if (sample.snowy()) return sample.slope() > 1.1f || sample.elevationM() > 3300f
                    ? TerrainBiomeCatalog.JAGGED_PEAKS
                    : TerrainBiomeCatalog.FROZEN_PEAKS;
            return TerrainBiomeCatalog.STONY_PEAKS;
        }

        if (sample.snowy() || frozen) {
            if (treesNone || sample.sparsity() > 0.75f) return TerrainBiomeCatalog.SNOWY_SLOPES;
            if (treesSparse || treesForest) return TerrainBiomeCatalog.GROVE;
            return TerrainBiomeCatalog.SNOWY_TAIGA;
        }

        if (warm || hot) {
            if (sample.sparsity() > 0.55f) return sample.slope() > 0.45f
                    ? TerrainBiomeCatalog.WINDSWEPT_SAVANNA
                    : TerrainBiomeCatalog.SAVANNA_PLATEAU;
            return TerrainBiomeCatalog.WOODED_BADLANDS;
        }

        if (treesNone) {
            if (barren || sample.moisture() < 0.28f || sample.precipitationMm() < 300f) {
                return sample.slope() > 0.45f ? TerrainBiomeCatalog.WINDSWEPT_GRAVELLY_HILLS : TerrainBiomeCatalog.WINDSWEPT_HILLS;
            }
            return (cool || cold) ? TerrainBiomeCatalog.MEADOW : TerrainBiomeCatalog.PLAINS;
        }

        if (treesSparse || treesForest || sample.sparsity() > 0.50f) {
            if (sample.slope() > 0.38f) return TerrainBiomeCatalog.WINDSWEPT_FOREST;
            if (cool || cold) return TerrainBiomeCatalog.TAIGA;
            if (isCherryCandidate(sample, cherryNoise, true)) return TerrainBiomeCatalog.CHERRY_GROVE;
            return TerrainBiomeCatalog.MEADOW;
        }

        if (treesDense || treesRainforest) {
            if (cool || cold) return sample.moisture() > 0.95f ? TerrainBiomeCatalog.OLD_GROWTH_SPRUCE_TAIGA : TerrainBiomeCatalog.TAIGA;
            if (isCherryCandidate(sample, cherryNoise, true)) return TerrainBiomeCatalog.CHERRY_GROVE;
            return TerrainBiomeCatalog.FOREST;
        }

        return TerrainBiomeCatalog.MEADOW;
    }

    private static short selectLowland(MutableClimateSample sample, boolean frozen, boolean cold, boolean cool,
                                       boolean temperate, boolean warm, boolean hot, boolean barren,
                                       boolean treesNone, boolean treesSparse, boolean treesForest,
                                       boolean treesDense, boolean treesRainforest, boolean highland,
                                       float variantNoise, float cherryNoise, float paleNoise, float clearingNoise, float flowerNoise) {
        if (sample.snowy() && treesNone) {
            return (sample.sparsity() > 0.85f && variantNoise > 0.20f) ? TerrainBiomeCatalog.ICE_SPIKES : TerrainBiomeCatalog.SNOWY_PLAINS;
        }
        if (sample.snowy()) {
            return (treesSparse && sample.sparsity() > 0.70f) ? TerrainBiomeCatalog.SNOWY_PLAINS : TerrainBiomeCatalog.SNOWY_TAIGA;
        }

        if (treesNone) {
            if (temperate && !barren && sample.moisture() >= 0.36f && sample.moisture() <= 0.78f
                    && sample.precipitationMm() > 330f && sample.slope() < 0.36f) {
                // At the open/wooded boundary, add occasional wooded and flower
                // pockets so the transition is ecological rather than a hard
                // binary line.
                if (flowerNoise > 0.72f && variantNoise > 0.20f) return TerrainBiomeCatalog.SUNFLOWER_PLAINS;
                if (clearingNoise > 0.78f && variantNoise > 0.25f) return flowerNoise > 0.55f
                        ? TerrainBiomeCatalog.FLOWER_FOREST
                        : TerrainBiomeCatalog.FOREST;
            }
            if ((warm || hot) && sample.moisture() < 0.30f) {
                // Red sand is not a separate biome; modern Minecraft exposes it
                // through the badlands family. Make those variants reachable
                // instead of collapsing every hot arid cell to desert/savanna.
                if (sample.precipitationMm() < 180f && sample.moisture() < 0.16f && !highland) {
                    return TerrainBiomeCatalog.DESERT;
                }
                if (highland || sample.slope() > 0.22f || variantNoise > 0.18f) {
                    return (sample.slope() > 0.38f || variantNoise > 0.42f)
                            ? TerrainBiomeCatalog.WOODED_BADLANDS
                            : TerrainBiomeCatalog.BADLANDS;
                }
                return hot && sample.precipitationMm() < 420f ? TerrainBiomeCatalog.BADLANDS : TerrainBiomeCatalog.SAVANNA;
            }
            if (barren && (cold || cool || temperate)) {
                return highland ? TerrainBiomeCatalog.MEADOW : TerrainBiomeCatalog.PLAINS;
            }
            if (sample.moisture() < 0.35f || sample.precipitationMm() < 350f) {
                if (warm || hot) return TerrainBiomeCatalog.SAVANNA;
                return highland ? TerrainBiomeCatalog.MEADOW : TerrainBiomeCatalog.PLAINS;
            }
            if (temperate && variantNoise > 0.40f) return TerrainBiomeCatalog.SUNFLOWER_PLAINS;
            return TerrainBiomeCatalog.PLAINS;
        }

        if (treesSparse || treesForest) {
            if (hot) return sample.moisture() < 0.45f ? TerrainBiomeCatalog.BADLANDS : TerrainBiomeCatalog.SPARSE_JUNGLE;
            if (warm) {
                if (highland && sample.sparsity() > 0.50f && sample.moisture() < 0.75f) return TerrainBiomeCatalog.SAVANNA_PLATEAU;
                if (sample.sparsity() > 0.55f || sample.moisture() < 0.65f) return TerrainBiomeCatalog.SAVANNA;
                return TerrainBiomeCatalog.SPARSE_JUNGLE;
            }
            if (temperate) {
                if (isOpenClearingCandidate(sample, clearingNoise, false)) {
                    return selectOpenFlowerPatch(sample, highland, flowerNoise, variantNoise);
                }
                if (isPaleGardenCandidate(sample, paleNoise, false)) return TerrainBiomeCatalog.PALE_GARDEN;
                if (isCherryCandidate(sample, cherryNoise, highland)) return TerrainBiomeCatalog.CHERRY_GROVE;
                if (sample.sparsity() > 0.72f) return variantNoise > 0.22f ? TerrainBiomeCatalog.FLOWER_FOREST : TerrainBiomeCatalog.PLAINS;
                if (variantNoise > 0.48f && sample.moisture() > 0.58f) return TerrainBiomeCatalog.FLOWER_FOREST;
                if (flowerNoise > 0.66f && sample.moisture() > 0.58f && variantNoise > 0.10f) return TerrainBiomeCatalog.FLOWER_FOREST;
                if (variantNoise < -0.35f) return TerrainBiomeCatalog.BIRCH_FOREST;
                return sample.moisture() > 1.12f ? TerrainBiomeCatalog.DARK_FOREST : TerrainBiomeCatalog.FOREST;
            }
            return TerrainBiomeCatalog.TAIGA;
        }

        if (treesDense) {
            if (hot) return sample.moisture() > 1.45f && variantNoise > 0.15f ? TerrainBiomeCatalog.BAMBOO_JUNGLE : TerrainBiomeCatalog.JUNGLE;
            if (warm && sample.lowland()) return sample.moisture() > 1.35f ? TerrainBiomeCatalog.MANGROVE_SWAMP : TerrainBiomeCatalog.SWAMP;
            if (isOpenClearingCandidate(sample, clearingNoise, true)) {
                return selectOpenFlowerPatch(sample, highland, flowerNoise, variantNoise);
            }
            if (isPaleGardenCandidate(sample, paleNoise, true)) return TerrainBiomeCatalog.PALE_GARDEN;
            if (cool || cold) return sample.moisture() > 1.10f ? TerrainBiomeCatalog.OLD_GROWTH_PINE_TAIGA : TerrainBiomeCatalog.TAIGA;
            if (isCherryCandidate(sample, cherryNoise, highland)) return TerrainBiomeCatalog.CHERRY_GROVE;
            if (sample.moisture() > 1.15f && variantNoise > 0.10f) return TerrainBiomeCatalog.DARK_FOREST;
            if (variantNoise < -0.40f) return TerrainBiomeCatalog.BIRCH_FOREST;
            return TerrainBiomeCatalog.FOREST;
        }

        if (hot || (warm && sample.temperatureC() >= 18f && sample.temperatureSeasonality() / 100f < 5f)) {
            return sample.moisture() > 1.55f && variantNoise > 0.05f ? TerrainBiomeCatalog.BAMBOO_JUNGLE : TerrainBiomeCatalog.JUNGLE;
        }
        if (isOpenClearingCandidate(sample, clearingNoise, true)) {
            return selectOpenFlowerPatch(sample, highland, flowerNoise, variantNoise);
        }
        if (isPaleGardenCandidate(sample, paleNoise, true)) return TerrainBiomeCatalog.PALE_GARDEN;
        if (sample.lowland()) return warm ? TerrainBiomeCatalog.MANGROVE_SWAMP : TerrainBiomeCatalog.SWAMP;
        if (cool || cold) return sample.moisture() > 1.10f ? TerrainBiomeCatalog.OLD_GROWTH_SPRUCE_TAIGA : TerrainBiomeCatalog.TAIGA;
        if (isCherryCandidate(sample, cherryNoise, highland)) return TerrainBiomeCatalog.CHERRY_GROVE;
        if (sample.moisture() > 1.20f) return TerrainBiomeCatalog.DARK_FOREST;
        return TerrainBiomeCatalog.FOREST;
    }

    private static boolean isOpenClearingCandidate(MutableClimateSample sample, float clearingNoise, boolean denseContext) {
        if (sample.temperatureC() < 5f || sample.temperatureC() > 23f) return false;
        if (sample.moisture() < 0.52f || sample.moisture() > 1.35f) return false;
        if (sample.precipitationMm() < 380f || sample.slope() > 0.38f) return false;
        if (sample.snowy() || sample.bareSlope()) return false;

        float threshold = denseContext ? 0.82f : 0.60f;
        if (!denseContext && sample.sparsity() > 0.50f) threshold -= 0.05f;
        if (!denseContext && sample.sparsity() > 0.65f) threshold -= 0.04f;
        if (sample.moisture() > 1.12f) threshold += 0.07f;
        return clearingNoise > threshold;
    }

    private static short selectOpenFlowerPatch(MutableClimateSample sample, boolean highland, float flowerNoise, float variantNoise) {
        if (highland || sample.elevationM() > 850f) {
            return flowerNoise > 0.64f ? TerrainBiomeCatalog.FLOWER_FOREST : TerrainBiomeCatalog.MEADOW;
        }
        if (flowerNoise > 0.68f && variantNoise > 0.18f) {
            return TerrainBiomeCatalog.SUNFLOWER_PLAINS;
        }
        if (flowerNoise < -0.46f && variantNoise > 0.26f && sample.moisture() > 0.72f) {
            return TerrainBiomeCatalog.FLOWER_FOREST;
        }
        return TerrainBiomeCatalog.PLAINS;
    }

    private static boolean isCherryCandidate(MutableClimateSample sample, float cherryNoise, boolean highlandContext) {
        if (sample.temperatureC() < 6f || sample.temperatureC() > 18.5f) return false;
        if (sample.moisture() < 0.58f || sample.moisture() > 1.35f) return false;
        if (sample.precipitationMm() < 360f || sample.precipitationMm() > 2600f) return false;
        if (sample.slope() > 0.52f) return false;

        if (!highlandContext && sample.elevationM() < 560f && sample.slope() < 0.12f) return false;

        float threshold = (highlandContext || sample.elevationM() > 760f || sample.slope() > 0.17f) ? 0.18f : 0.32f;
        if (sample.moisture() > 0.90f) threshold -= 0.04f;
        if (sample.precipitationMm() > 1100f) threshold -= 0.03f;
        if (sample.elevationM() > 1000f) threshold -= 0.03f;
        return cherryNoise > threshold;
    }

    private static boolean isPaleGardenCandidate(MutableClimateSample sample, float paleNoise, boolean denseContext) {
        if (sample.temperatureC() < 5f || sample.temperatureC() > 20f) return false;
        if (sample.moisture() < 0.82f || sample.precipitationMm() < 620f) return false;
        if (sample.elevationM() > 720f) return false;
        if (sample.slope() > 0.48f || sample.sparsity() > 0.58f) return false;

        float threshold = denseContext ? 0.02f : 0.34f;
        if (sample.moisture() > 1.10f) threshold -= 0.04f;
        if (sample.precipitationMm() > 1000f) threshold -= 0.04f;
        if (sample.elevationM() < 250f) threshold -= 0.02f;
        return paleNoise > threshold;
    }

    private static final class MutableClimateSample {
        private float elevationM;
        private float temperatureC;
        private float temperatureSeasonality;
        private float precipitationMm;
        private float precipitationCv;
        private float moisture;
        private float aridity;
        private float treeMoisture;
        private float treeCoverage;
        private float sparsity;
        private float slope;
        private float growingSeasonDays;
        private boolean ocean;
        private boolean snowy;
        private boolean bareSlope;
        private boolean mountain;
        private boolean lowland;

        void set(float elevationM, float temperatureC, float temperatureSeasonality,
                 float precipitationMm, float precipitationCv, float moisture, float aridity,
                 float treeMoisture, float treeCoverage, float sparsity, float slope,
                 float growingSeasonDays, boolean ocean, boolean snowy, boolean bareSlope,
                 boolean mountain, boolean lowland) {
            this.elevationM = elevationM;
            this.temperatureC = temperatureC;
            this.temperatureSeasonality = temperatureSeasonality;
            this.precipitationMm = precipitationMm;
            this.precipitationCv = precipitationCv;
            this.moisture = moisture;
            this.aridity = aridity;
            this.treeMoisture = treeMoisture;
            this.treeCoverage = treeCoverage;
            this.sparsity = sparsity;
            this.slope = slope;
            this.growingSeasonDays = growingSeasonDays;
            this.ocean = ocean;
            this.snowy = snowy;
            this.bareSlope = bareSlope;
            this.mountain = mountain;
            this.lowland = lowland;
        }

        float elevationM() { return elevationM; }
        float temperatureC() { return temperatureC; }
        float temperatureSeasonality() { return temperatureSeasonality; }
        float precipitationMm() { return precipitationMm; }
        float precipitationCv() { return precipitationCv; }
        float moisture() { return moisture; }
        float aridity() { return aridity; }
        float treeMoisture() { return treeMoisture; }
        float treeCoverage() { return treeCoverage; }
        float sparsity() { return sparsity; }
        float slope() { return slope; }
        float growingSeasonDays() { return growingSeasonDays; }
        boolean ocean() { return ocean; }
        boolean snowy() { return snowy; }
        boolean bareSlope() { return bareSlope; }
        boolean mountain() { return mountain; }
        boolean lowland() { return lowland; }
    }

    private static final class CoastlineIntegral {
        private static final int RADIUS = 5;

        private final int height;
        private final int width;
        private final int stride;
        private final int[] water;
        private final int[] deepWater;
        private final int[] land;
        private final int[] higherLand;

        private CoastlineIntegral(int height, int width, int[] water, int[] deepWater,
                                  int[] land, int[] higherLand) {
            this.height = height;
            this.width = width;
            this.stride = width + 1;
            this.water = water;
            this.deepWater = deepWater;
            this.land = land;
            this.higherLand = higherLand;
        }

        static CoastlineIntegral build(float[] elevation, int height, int width) {
            int stride = width + 1;
            int size = Math.multiplyExact(height + 1, stride);
            int[] water = new int[size];
            int[] deepWater = new int[size];
            int[] land = new int[size];
            int[] higherLand = new int[size];

            for (int row = 1; row <= height; row++) {
                int sourceOffset = (row - 1) * width;
                int currentOffset = row * stride;
                int previousOffset = (row - 1) * stride;
                int waterRow = 0;
                int deepWaterRow = 0;
                int landRow = 0;
                int higherLandRow = 0;
                for (int col = 1; col <= width; col++) {
                    float value = elevation[sourceOffset + col - 1];
                    if (value < 0.0f) {
                        waterRow++;
                        if (value < -12.0f) deepWaterRow++;
                    } else {
                        landRow++;
                        if (value > 6.0f) higherLandRow++;
                    }
                    int index = currentOffset + col;
                    int above = previousOffset + col;
                    water[index] = water[above] + waterRow;
                    deepWater[index] = deepWater[above] + deepWaterRow;
                    land[index] = land[above] + landRow;
                    higherLand[index] = higherLand[above] + higherLandRow;
                }
            }
            return new CoastlineIntegral(height, width, water, deepWater, land, higherLand);
        }

        boolean isCandidate(int row, int col, float elevation, float slope) {
            if (elevation < 0.0f || elevation > 18.0f || slope > 0.35f) return false;

            int row0 = Math.max(0, row - RADIUS);
            int col0 = Math.max(0, col - RADIUS);
            int row1 = Math.min(height, row + RADIUS + 1);
            int col1 = Math.min(width, col + RADIUS + 1);
            int waterCount = sum(water, row0, col0, row1, col1);
            int deepWaterCount = sum(deepWater, row0, col0, row1, col1);
            int landCount = sum(land, row0, col0, row1, col1) - 1;
            int higherLandCount = sum(higherLand, row0, col0, row1, col1)
                    - (elevation > 6.0f ? 1 : 0);
            return waterCount >= 8 && landCount >= 8 && higherLandCount >= 3
                    && (deepWaterCount >= 2 || waterCount >= 18);
        }

        private int sum(int[] integral, int row0, int col0, int row1, int col1) {
            int bottomRight = integral[row1 * stride + col1];
            int topRight = integral[row0 * stride + col1];
            int bottomLeft = integral[row1 * stride + col0];
            int topLeft = integral[row0 * stride + col0];
            return bottomRight - topRight - bottomLeft + topLeft;
        }
    }

    private static float slopeRatioAt(float[] elevPadded, int paddedWidth,
                                      int row, int col, float pixelSizeM) {
        int top = row * paddedWidth + col;
        float topLeft = elevPadded[top];
        float topCenter = elevPadded[top + 1];
        float topRight = elevPadded[top + 2];
        int middle = top + paddedWidth;
        float middleLeft = elevPadded[middle];
        float middleRight = elevPadded[middle + 2];
        int bottom = middle + paddedWidth;
        float bottomLeft = elevPadded[bottom];
        float bottomCenter = elevPadded[bottom + 1];
        float bottomRight = elevPadded[bottom + 2];
        float dx = (-topLeft + topRight - 2.0f * middleLeft + 2.0f * middleRight
                - bottomLeft + bottomRight) / 8.0f;
        float dy = (-topLeft - 2.0f * topCenter - topRight + bottomLeft
                + 2.0f * bottomCenter + bottomRight) / 8.0f;
        return (float) Math.sqrt(dx * dx + dy * dy) / pixelSizeM;
    }

    private static float[] computeSlopeRatio(float[] elevPadded, int H, int W, float pixelSizeM) {
        float[] slope = new float[H * W];
        int paddedWidth = W + 2;
        for (int r = 0; r < H; r++) {
            int rowOffset = r * W;
            for (int c = 0; c < W; c++) {
                slope[rowOffset + c] = slopeRatioAt(elevPadded, paddedWidth, r, c, pixelSizeM);
            }
        }
        return slope;
    }

    private static float clamp01(float v) {
        return clamp(v, 0f, 1f);
    }

    private static float clamp(float v, float min, float max) {
        return Math.max(min, Math.min(max, v));
    }
}
