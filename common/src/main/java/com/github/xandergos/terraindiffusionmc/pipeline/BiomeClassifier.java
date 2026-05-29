package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;

import static com.github.xandergos.terraindiffusionmc.biome.BiomePalette.*;

/**
 * Rule-based biome classifier driven by the pipeline climate channels:
 * temperature, temperature seasonality, precipitation and precipitation variability. The optional
 * local lapse-rate beta channel is used only when enabled in Terrain Diffusion world settings.
 *
 * <p>Internal biome IDs are defined in {@code BiomePalette}; this class only decides which
 * ID to emit for each terrain pixel.</p>
 */
public final class BiomeClassifier {

    // Fixed-seed perturbations kept from the original classifier to avoid changing the broad
    // existing biome boundaries and especially the stony/frozen peak split.
    private static final FastNoiseLite TEMP_NOISE, TEMP_NOISE_FINE;
    private static final FastNoiseLite PRECIP_NOISE;
    private static final FastNoiseLite SNOW_NOISE, SNOW_NOISE_FINE;

    // Extra spatial masks used only near biome thresholds. These make transitions hachured and
    // granular instead of drawing hard contour lines from the raw climate values.
    private static final FastNoiseLite EDGE_NOISE, PATCH_NOISE;

    static {
        TEMP_NOISE = makeFnl(12345, 1f/500f, 3, 2f, 0.5f);
        TEMP_NOISE_FINE = makeFnl(54321, 1f/128f, 2, 2f, 0.5f);
        PRECIP_NOISE = makeFnl(12345, 1f/500f, 5, 2f, 0.5f);
        SNOW_NOISE = makeFnl(12345, 1f/500f, 3, 2f, 0.5f);
        SNOW_NOISE_FINE = makeFnl(54321, 1f/128f, 2, 2f, 0.5f);
        EDGE_NOISE = makeFnl(24680, 1f/96f, 3, 2f, 0.55f);
        PATCH_NOISE = makeFnl(13579, 1f/36f, 2, 2f, 0.60f);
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
     * @param climate    climate data, at least (4, H, W), optionally (5, H, W) with beta
     * @param i0         top-left row in world space (for noise sampling)
     * @param j0         top-left col in world space
     * @param elevPadded elevation with 1-pixel padding, (H+2, W+2) row-major
     * @param H          height
     * @param W          width
     * @param pixelSizeM physical size of one pixel in meters
     * @return short array (H, W) with internal biome IDs from {@code BiomePalette}
     */
    public static short[] classify(float[] elev, float[] climate, int i0, int j0,
                                    float[] elevPadded, int H, int W, float pixelSizeM) {
        return classify(elev, climate, i0, j0, elevPadded, H, W, pixelSizeM,
                WorldScaleManager.isClimateBetaEnabled());
    }

    public static short[] classify(float[] elev, float[] climate, int i0, int j0,
                                    float[] elevPadded, int H, int W, float pixelSizeM,
                                    boolean useClimateBeta) {
        int area = H * W;
        short[] out = new short[area];
        for (int i = 0; i < area; i++) out[i] = PLAINS;

        if (climate == null || climate.length < 4 * area) {
            return out;
        }

        int climateChannels = climate.length / area;
        boolean hasBetaChannel = climateChannels >= 5;
        boolean hasLapseRate = useClimateBeta && hasBetaChannel;

        // Generate small perturbations from the original classifier plus threshold masks.
        float[] tempNoise = new float[area];
        float[] precipNoiseFact = new float[area];
        float[] snowNoise = new float[area];
        float[] edgeNoise = new float[area];
        float[] patchNoise = new float[area];

        for (int r = 0; r < H; r++) {
            for (int c = 0; c < W; c++) {
                int idx = r * W + c;
                float nx = j0 + c, ny = i0 + r;
                float tnc = TEMP_NOISE.GetNoise(nx, ny);
                float tnf = TEMP_NOISE_FINE.GetNoise(nx, ny);
                tempNoise[idx] = 0.4f * tnc + 0.2f * tnf;

                float pn = PRECIP_NOISE.GetNoise(nx, ny);
                precipNoiseFact[idx] = 1.0f + 0.2f * pn;

                float snc = SNOW_NOISE.GetNoise(nx, ny);
                float snf = SNOW_NOISE_FINE.GetNoise(nx, ny);
                snowNoise[idx] = 3.0f * snc + 2.0f * snf;

                edgeNoise[idx] = EDGE_NOISE.GetNoise(nx, ny);
                patchNoise[idx] = PATCH_NOISE.GetNoise(nx, ny);
            }
        }

        // Compute slope from padded elevation using Sobel (divide by pixelSizeM for ratio)
        float[] slopeRatio = computeSlopeRatio(elevPadded, H, W, pixelSizeM);

        // Process per-pixel
        for (int r = 0; r < H; r++) {
            for (int c = 0; c < W; c++) {
                int idx = r * W + c;
                float elevVal   = elev[idx];
                float altM      = Math.max(0f, elevVal);
                float slope     = slopeRatio[idx];

                // Climate channels: [0]=temp, [1]=t_season, [2]=precip, [3]=p_cv, [4]=beta/lapse-rate.
                float tempRaw  = climate[idx];
                float temp     = tempRaw + tempNoise[idx];
                float tSeason  = climate[area + idx];
                float precipRaw = Math.max(0f, climate[2 * area + idx]);
                float precip   = precipRaw * precipNoiseFact[idx];
                float pCV      = climate[3 * area + idx];
                float betaRaw  = hasBetaChannel ? climate[4 * area + idx] : 0.0f;
                float beta     = hasLapseRate ? betaRaw : 0.0f;

                // The base temperature channel already follows the historic classifier behavior.
                // When the beta option is enabled, apply an additional local lapse-rate correction
                // in high terrain so the toggle produces a visible biome-distribution change without
                // perturbing existing beta-off worlds.
                float betaCooling = 0.0f;
                if (hasLapseRate && altM > 300f) {
                    float betaStrengthForTemp = clamp01((-betaRaw - 0.0020f) / 0.0045f);
                    float heightFactorForTemp = clamp01((altM - 450f) / 1700f);
                    betaCooling = 4.5f * betaStrengthForTemp * heightFactorForTemp;
                    temp -= betaCooling;
                }

                float edgePattern = clamp01(0.5f + 0.5f * edgeNoise[idx]);
                float finePattern = clamp01(0.5f + 0.5f * patchNoise[idx]);

                // Derived climate variables
                float tStd     = tSeason / 100f;
                float tEff     = Math.max(0f, temp + 0.5f * tStd);
                float pet      = Math.max(250f, 250f + 25f * tEff + 0.7f * tEff * tEff);
                float aridity  = precip / Math.max(1f, pet);
                float seasonPenalty = 1f - 0.35f * Math.min(1f, pCV / 100f);
                float treeMoisture = aridity * seasonPenalty;

                // Growing season
                float amplitude = tStd * 1.414f;
                float growingSeason;
                if (amplitude < 0.1f) {
                    growingSeason = temp > 5f ? 365f : 0f;
                } else {
                    float x = (5f - temp) / amplitude;
                    if (x <= -1f) growingSeason = 365f;
                    else if (x >= 1f) growingSeason = 0f;
                    else growingSeason = 365f * (0.5f - (float) Math.asin(Math.max(-1f, Math.min(1f, x))) / (float) Math.PI);
                }

                float gsFactor = Math.max(0f, Math.min(1f, (growingSeason - 60f) / (150f - 60f)));
                float effTreeMoisture = treeMoisture * gsFactor;

                // Slope-dependent bare threshold. Do not change: this controls the existing stony_peak distribution.
                float moistureFactor = Math.max(0f, Math.min(1f, (treeMoisture - 0.35f) / 0.45f));
                float bareThreshold = 0.7f + (1.19f - 0.7f) * moistureFactor;

                // Tree coverage classification
                boolean treesNone = effTreeMoisture < 0.2f;
                boolean tooArid   = treeMoisture < 0.05f;
                boolean tooCold   = growingSeason < 60f;
                boolean barren    = tooArid || tooCold;
                boolean treesSparse    = !treesNone && effTreeMoisture < 0.5f;
                boolean treesForest    = !treesNone && effTreeMoisture >= 0.5f && effTreeMoisture < 0.8f;
                boolean treesDense     = !treesNone && effTreeMoisture >= 0.8f && effTreeMoisture < 1.3f;
                boolean treesRainforest = !treesNone && effTreeMoisture >= 1.3f;

                // Keep the pre-slope vegetation state so jagged_peaks are only injected in true
                // high-cold ice_spikes desert zones, not in every steep cold cliff where trees were
                // stripped by the slope override below.
                boolean naturalTreesNone = treesNone;

                // Slope overrides. Do not change: this feeds the existing stony_peak distribution.
                boolean slopeMedium = slope >= 0.62f && slope < bareThreshold;
                boolean slopeBare   = slope >= bareThreshold;
                if (slopeMedium) {
                    if (treesForest || treesDense || treesRainforest) { treesSparse = true; }
                    treesForest = false; treesDense = false; treesRainforest = false;
                }
                if (slopeBare) {
                    treesNone = true; treesSparse = false; treesForest = false;
                    treesDense = false; treesRainforest = false;
                }

                // Snow classification. Do not change: this also feeds the existing stony/frozen peak split.
                float snowTemp = temp + snowNoise[idx];
                boolean isSteep = slope > 0.78f;
                boolean hasSnow = snowTemp < 0f && precip > 150f && !isSteep;

                // Elevation/temp bands
                boolean isOcean   = elevVal < 0f;
                boolean deepOcean = elevVal < -220f;
                boolean mountains = altM > 2500f;
                boolean highland  = altM > 900f;
                boolean upland    = altM > 300f;
                boolean lowland   = altM < 200f;
                boolean frozen    = temp < -5f;
                boolean cold      = temp >= -5f && temp < 5f;
                boolean cool      = temp >= 5f  && temp < 12f;
                boolean temperate = temp >= 12f && temp < 20f;
                boolean warm      = temp >= 20f && temp < 26f;
                boolean hot       = temp >= 26f;

                // Climate refinements from the pipeline values.
                boolean veryDry = treeMoisture < 0.12f || precip < 180f;
                boolean dry = treeMoisture < 0.35f || precip < 350f;
                boolean semiDry = treeMoisture < 0.55f || precip < 520f;
                boolean moist = treeMoisture >= 0.75f || precip > 800f;
                boolean veryMoist = treeMoisture >= 1.15f || precip > 1250f;
                boolean saturated = treeMoisture >= 1.45f || precip > 1650f;
                boolean seasonalPrecip = pCV > 80f;
                // Tuning-1: widened from 45 → 60 to broaden Cherry Grove / Bamboo Jungle /
                // Old-Growth Birch Forest / Flower Forest / Dark Forest territory. The local
                // override in diversifyOpenPlainBiome stays at 55 so plains diversity is unchanged.
                boolean stablePrecip = pCV < 60f;
                boolean highlySeasonalTemp = tSeason > 1800f;
                boolean stableTemp = tSeason < 900f;

                // Beta is the pipeline's local lapse rate: negative values mean strong cooling with altitude.
                // It is deliberately world-togglable: when disabled, beta is zero and alpinePressure stays at zero.
                float lapseStrength = hasLapseRate ? clamp01((-beta - 0.0020f) / 0.0045f) : 0.0f;
                float alpinePressure = clamp01((altM - 350f) / 1100f) * lapseStrength;
                float slopePressure = clamp01((slope - 0.48f) / 0.55f);
                float forestShare = clamp01((effTreeMoisture - 0.45f) / 0.35f);

                // Cold elevated dry/barren areas used to become broad empty grove bands.
                // Keep snowy_slope selection untouched: these flags are only consumed when !hasSnow.
                boolean coldElevated = altM > 1050f && temp < 6f;
                boolean coldElevatedIceSpikesDesert = coldElevated && !hasSnow && naturalTreesNone
                        && (barren || dry || (altM > 1550f && semiDry && temp < 3f));

                // Hot/warm dry cliffs should remain in the badlands family instead of being
                // converted to stony_peaks by the generic bare-slope rule. That keeps mesa-like
                // surface behavior for badland terrain while preserving stony peaks elsewhere.
                boolean badlandsClimate = (warm || hot)
                        && (veryDry || semiDry || (dry && highland))
                        && precip < 650f
                        && treeMoisture < 0.70f;

                short biome = PLAINS;

                if (isOcean) {
                    if (frozen) biome = deepOcean ? DEEP_FROZEN_OCEAN : FROZEN_OCEAN;
                    else if (cold) biome = deepOcean ? DEEP_COLD_OCEAN : COLD_OCEAN;
                    else if (temperate || cool) biome = deepOcean ? DEEP_OCEAN : OCEAN;
                    else if (warm && !hot) biome = deepOcean ? DEEP_LUKEWARM_OCEAN : LUKEWARM_OCEAN;
                    else biome = WARM_OCEAN;
                } else if (mountains) {
                    if (slopeBare) {
                        if (coldElevated) {
                            biome = chooseColdElevatedPeak(altM, temp, slope, snowNoise[idx], tempNoise[idx], coldElevatedIceSpikesDesert);
                        } else if (badlandsClimate) {
                            biome = chooseMesaBiome(altM, slope, treeMoisture, precip, seasonalPrecip, edgePattern);
                        } else {
                            biome = hasSnow ? FROZEN_PEAKS : STONY_PEAKS;
                        }
                    } else if (hasSnow) {
                        if (treesNone) {
                            biome = SNOWY_SLOPES;
                        } else if (treesSparse || treesForest) {
                            float groveShare = clamp01((treeMoisture - 0.35f) / 0.65f)
                                    * clamp01((8f - temp) / 14f)
                                    * clamp01((altM - 1400f) / 1100f);
                            biome = mix(SNOWY_TAIGA, GROVE, groveShare, finePattern);
                        } else {
                            biome = SNOWY_TAIGA;
                        }
                    } else if (treesNone) {
                        if (coldElevatedIceSpikesDesert) {
                            float iceShare = 0.18f + 0.30f * clamp01((altM - 1500f) / 1400f) + 0.20f * clamp01((0.22f - treeMoisture) / 0.22f);
                            biome = mix(SNOWY_PLAINS, ICE_SPIKES, iceShare, finePattern);
                        } else if (badlandsClimate) {
                            biome = chooseMesaBiome(altM, slope, treeMoisture, precip, seasonalPrecip, edgePattern);
                        } else if ((warm || hot) && (veryDry || dry || semiDry)) {
                            biome = chooseWarmDryOpenTransition(altM, temp, precip, treeMoisture, slope,
                                    edgePattern, finePattern, seasonalPrecip);
                        } else if ((cool || cold) && (dry || semiDry) && treeMoisture < 0.38f) {
                            biome = hasSnow ? SNOWY_PLAINS : PLAINS;
                        } else {
                            biome = MEADOW;
                        }
                    } else if (treesSparse || treesForest) {
                        if (cool && moist && stablePrecip) {
                            // Tuning-4: dissolve cherry grove into taiga at its edges (patchy).
                            float cherryShare = clamp01((60f - pCV) / 20f);
                            biome = mix(TAIGA, CHERRY_GROVE, cherryShare, finePattern);
                        }
                        else if ((cold || cool) && (dry || alpinePressure > 0.45f)) {
                            biome = mix(MEADOW, TAIGA, clamp01((treeMoisture - 0.28f) / 0.50f), edgePattern);
                        } else biome = mix(PLAINS, TAIGA, clamp01((effTreeMoisture - 0.20f) / 0.45f), edgePattern);
                    } else {
                        biome = moist ? OLD_GROWTH_SPRUCE_TAIGA : TAIGA;
                    }
                } else {
                    // Lowland/midland. Broad tree classes stay stable; subtype selection is finer and
                    // uses threshold masks so adjacent climate classes interleave instead of snapping.
                    if (hasSnow && treesNone) {
                        if (frozen && lowland && precip > 250f && !slopeMedium) biome = ICE_SPIKES;
                        else if (!lowland || alpinePressure > 0.20f) {
                            biome = mix(SNOWY_PLAINS, SNOWY_SLOPES,
                                    0.18f * clamp01((altM - 650f) / 1200f) * (0.35f + 0.50f * alpinePressure), edgePattern);
                        } else biome = SNOWY_PLAINS;
                    } else if (hasSnow) {
                        if (treesDense && moist) biome = SNOWY_TAIGA;
                        else if (alpinePressure > 0.35f && (treesSparse || treesForest)) {
                            biome = mix(SNOWY_SLOPES, SNOWY_TAIGA,
                                    clamp01((treeMoisture - 0.30f) / 0.55f), edgePattern);
                        } else biome = (treesSparse || treesForest)
                                ? mix(SNOWY_PLAINS, SNOWY_TAIGA, clamp01((effTreeMoisture - 0.22f) / 0.50f), edgePattern)
                                : SNOWY_TAIGA;
                    } else if (treesNone) {
                        if (coldElevatedIceSpikesDesert) {
                            float iceShare = 0.12f + 0.25f * clamp01((altM - 1200f) / 1300f) + 0.20f * clamp01((0.18f - treeMoisture) / 0.18f);
                            biome = mix(SNOWY_PLAINS, ICE_SPIKES, iceShare, finePattern);
                        } else if ((warm || hot) && veryDry) {
                            if (hot && upland && precip > 90f && precip < 320f && treeMoisture > 0.04f) {
                                biome = mix(SAVANNA, BADLANDS, 0.65f, edgePattern);
                            } else {
                                float savannaFringe = 0.10f * clamp01((precip - 120f) / 220f) + 0.10f * clamp01((treeMoisture - 0.06f) / 0.16f);
                                biome = mix(DESERT, SAVANNA, savannaFringe, finePattern);
                            }
                        } else if ((warm || hot) && semiDry) {
                            if (slopeMedium && highland) biome = ERODED_BADLANDS;
                            else if (semiDry && highland && !seasonalPrecip) {
                                biome = mix(BADLANDS, WOODED_BADLANDS, 0.25f + 0.20f * slopePressure, edgePattern);
                            } else {
                                float savannaShare = clamp01((treeMoisture - 0.25f) / 0.35f) + (seasonalPrecip ? 0.20f : 0f);
                                biome = mix(BADLANDS, SAVANNA, savannaShare, edgePattern);
                            }
                        } else if (barren && !lowland && (cold || cool || temperate)) {
                            biome = (hasSnow || temp < 2f) ? SNOWY_PLAINS : PLAINS;
                        } else if (dry) {
                            if (warm || hot) biome = mix(DESERT, SAVANNA, 0.22f * clamp01((treeMoisture - 0.16f) / 0.22f), edgePattern);
                            else if ((cool || cold || highland || alpinePressure > 0.25f) && precip > 430f && treeMoisture > 0.32f) biome = MEADOW;
                            else if (hasSnow || (cold && highland)) biome = SNOWY_PLAINS;
                            else biome = PLAINS;
                        } else if (cool && moist && upland && stablePrecip && precip > 650f) {
                            biome = MEADOW;
                        } else {
                            short openBase = stablePrecip && temperate ? SUNFLOWER_PLAINS : PLAINS;
                            biome = mix(openBase, FOREST, 0.06f * clamp01((effTreeMoisture - 0.18f) / 0.20f), edgePattern);
                        }
                    } else if (treesSparse || treesForest) {
                        if (hot) {
                            if (semiDry) biome = SAVANNA;
                            else {
                                // Tuning-4: feather bamboo <-> sparse jungle (patchy). Bamboo stays lowland-gated.
                                float bambooShare = lowland
                                        ? Math.max(clamp01((treeMoisture - 1.30f) / 0.30f),
                                                clamp01((precip - 1500f) / 300f)) * clamp01((70f - pCV) / 20f)
                                        : 0f;
                                biome = mix(SPARSE_JUNGLE, BAMBOO_JUNGLE, bambooShare, finePattern);
                            }
                        } else if (warm) {
                            if (semiDry && highland && !slopeMedium && !seasonalPrecip) biome = WOODED_BADLANDS;
                            else if (semiDry && seasonalPrecip) biome = chooseWarmDryOpenTransition(altM, temp, precip,
                                    treeMoisture, slope, edgePattern, finePattern, true);
                            else if (lowland && (treeMoisture >= 1.05f || precip > 1150f)) {
                                // Tuning-4: granular mangrove edge instead of a hard veryMoist insert.
                                // Dither mangrove into the would-be savanna/forest across the veryMoist boundary.
                                float mangroveShare = Math.max(clamp01((treeMoisture - 1.05f) / 0.20f),
                                        clamp01((precip - 1150f) / 200f));
                                short warmAlt = (treesForest && !slopeMedium)
                                        ? mix(SAVANNA, FOREST, forestShare, edgePattern) : SAVANNA;
                                biome = mix(warmAlt, MANGROVE_SWAMP, mangroveShare, finePattern);
                            }
                            // Tuning-6/7: narrow dither band (no measles) + domain warp. Adding edge noise
                            // (1/96, 3-octave) into the share weaves the savanna<->forest macro boundary into
                            // terrain-like fingers/peninsulas instead of a smooth climate contour; finePattern
                            // still textures the fine edge. 0.50f is the "how jagged" amplitude knob. (Image-5 pair.)
                            else if (treesForest && !slopeMedium) {
                                float fsShare = (effTreeMoisture - 0.525f) / 0.20f + 0.50f * edgeNoise[idx];
                                biome = mix(SAVANNA, FOREST, fsShare, finePattern);
                            }
                            else biome = SAVANNA;
                        } else if (temperate) {
                            if (slopeMedium) biome = WINDSWEPT_FOREST;
                            else if (moist && stablePrecip) {
                                // Tuning-4: feather old-growth-birch (upland) <-> flower forest across ~300m.
                                float ogShare = clamp01((altM - 250f) / 100f);
                                biome = mix(FLOWER_FOREST, OLD_GROWTH_BIRCH_FOREST, ogShare, edgePattern);
                            }
                            else if (stableTemp && !veryMoist) {
                                // Tuning-4: feather birch forest in (patchy) as forest cover rises past ~0.72.
                                short base = mix(PLAINS, FOREST, 0.20f + 0.55f * forestShare, edgePattern);
                                float birchShare = clamp01((forestShare - 0.60f) / 0.24f);
                                biome = mix(base, BIRCH_FOREST, birchShare, finePattern);
                            }
                            else biome = mix(PLAINS, FOREST, 0.20f + 0.55f * forestShare, edgePattern);
                        } else if (cool || cold) {
                            if (moist && stablePrecip && upland && cool) {
                                // Tuning-4: dissolve cherry grove into taiga at its edges (patchy) instead of a
                                // hard pCV/upland cut. Fades toward pCV 60 and the 300m upland edge.
                                float cherryShare = clamp01((60f - pCV) / 20f) * clamp01((altM - 250f) / 150f);
                                biome = mix(TAIGA, CHERRY_GROVE, cherryShare, finePattern);
                            }
                            else if (dry || alpinePressure > 0.45f) {
                                short openCool = (hasSnow || temp < 2f || (highland && temp < 5f)) ? SNOWY_PLAINS : PLAINS;
                                biome = mix(openCool, TAIGA, clamp01((treeMoisture - 0.30f) / 0.48f), edgePattern);
                            } else biome = mix(PLAINS, TAIGA, clamp01((effTreeMoisture - 0.20f) / 0.45f), edgePattern);
                        } else {
                            biome = TAIGA;
                        }
                    } else if (treesDense) {
                        if (hot) {
                            // Tuning-4: dissolve bamboo into jungle in patches (finePattern) instead of a
                            // hard saturated/pCV cut. Share ramps on saturation (treeMoisture/precip) AND pCV.
                            float bambooShare = Math.max(clamp01((treeMoisture - 1.30f) / 0.30f),
                                    clamp01((precip - 1500f) / 300f)) * clamp01((70f - pCV) / 20f);
                            biome = mix(JUNGLE, BAMBOO_JUNGLE, bambooShare, finePattern);
                        } else if (warm && lowland) {
                            // Tuning-4: feather mangrove <-> swamp across the veryMoist boundary (patchy).
                            float mangroveShare = Math.max(clamp01((treeMoisture - 1.05f) / 0.20f),
                                    clamp01((precip - 1150f) / 200f));
                            biome = mix(SWAMP, MANGROVE_SWAMP, mangroveShare, finePattern);
                        } else if (warm && semiDry && seasonalPrecip) {
                            biome = SAVANNA;
                        } else if (temperate) {
                            if (slopeMedium) biome = WINDSWEPT_FOREST;
                            else if (veryMoist && stableTemp) {
                                // Tuning-3..9 chased a noisy/jagged pale<->dark edge, but pCV (the field that
                                // separates them) is the one climate channel read raw - too flat to dither without
                                // either a smooth-on-flat line (weak warp) or cow-spots (finePattern / strong warp).
                                // Tuning-10: per user pref, revert to a clean curvy line - smooth edgePattern (coarse
                                // 1/96), no fine noise, no warp. Band pCV 52..68; mix clamps.
                                float paleShare = clamp01((pCV - 52f) / 16f);
                                biome = mix(DARK_FOREST, PALE_GARDEN, paleShare, edgePattern);
                            }
                            else if (veryMoist && stablePrecip) biome = DARK_FOREST;
                            else if (moist && stableTemp) {
                                // Tuning-4: feather old-growth-birch (upland) <-> flower forest across ~300m,
                                // and finger dark forest in from the veryMoist side so the dark-oak edge is
                                // granular instead of a smooth contour (the image-2 seam).
                                float ogShare = clamp01((altM - 250f) / 100f);
                                short birchFlower = mix(FLOWER_FOREST, OLD_GROWTH_BIRCH_FOREST, ogShare, edgePattern);
                                float darkShare = Math.max(clamp01((treeMoisture - 1.05f) / 0.20f),
                                        clamp01((precip - 1150f) / 200f));
                                biome = mix(birchFlower, DARK_FOREST, darkShare, finePattern);
                            }
                            else biome = mix(PLAINS, FOREST, clamp01((effTreeMoisture - 0.70f) / 0.60f), edgePattern);
                        } else if (cool || cold) {
                            if (moist) {
                                // Tuning-4: feather spruce (very moist) <-> pine taiga across the veryMoist edge.
                                float spruceShare = highlySeasonalTemp ? 0f
                                        : Math.max(clamp01((treeMoisture - 1.05f) / 0.20f),
                                                clamp01((precip - 1150f) / 200f));
                                biome = mix(OLD_GROWTH_PINE_TAIGA, OLD_GROWTH_SPRUCE_TAIGA, spruceShare, edgePattern);
                            }
                            else biome = mix(PLAINS, TAIGA, clamp01((effTreeMoisture - 0.70f) / 0.60f), edgePattern);
                        } else {
                            biome = FOREST;
                        }
                    } else { // rainforest
                        // Tuning-11: the bamboo/jungle <-> pale/dark seam here is a temperature CLASS flip
                        // (temperate <20C -> warm/hot >=20C), not a mix - so it drew a hard ~straight line.
                        // Warp the threshold with edgeNoise (smooth 1/96 wave, same curve as the pale<->dark
                        // seam; no fine noise so it stays a clean line, not spots) -> the boundary weaves +-2.5C.
                        float jungleTemp = temp + 2.5f * edgeNoise[idx];
                        if (jungleTemp >= 26f || (jungleTemp >= 20f && tStd < 5f)) {
                            // Tuning-4: feather bamboo <-> jungle (patchy) instead of a hard saturated/pCV cut.
                            float bambooShare = Math.max(clamp01((treeMoisture - 1.30f) / 0.30f),
                                    clamp01((precip - 1500f) / 300f)) * clamp01((70f - pCV) / 20f);
                            biome = mix(JUNGLE, BAMBOO_JUNGLE, bambooShare, finePattern);
                        } else if (lowland) {
                            // Tuning-4: feather mangrove <-> swamp across the warm boundary (patchy).
                            float mangroveShare = clamp01((temp - 18f) / 4f);
                            biome = mix(SWAMP, MANGROVE_SWAMP, mangroveShare, finePattern);
                        } else if (cool || cold) {
                            // Tuning-4: feather spruce taiga <-> taiga across the veryMoist edge.
                            float spruceShare = Math.max(clamp01((treeMoisture - 1.05f) / 0.20f),
                                    clamp01((precip - 1150f) / 200f));
                            biome = mix(TAIGA, OLD_GROWTH_SPRUCE_TAIGA, spruceShare, edgePattern);
                        } else {
                            if (veryMoist) {
                                // Tuning-3..10: pale<->dark reverted to a clean curvy line (see temperate path);
                                // smooth edgePattern, no fine noise, no warp - pCV too flat to dither cleanly.
                                float paleShare = clamp01((pCV - 52f) / 16f);
                                biome = mix(DARK_FOREST, PALE_GARDEN, paleShare, edgePattern);
                            } else biome = FOREST;
                        }
                    }
                }

                // Bare slope override for lowland/non-mountain cliffs.
                // Cold elevated cliffs blend stony/frozen peaks; jagged peaks are only mixed in
                // when the surrounding high-cold dry zone would classify as an ice_spikes desert.
                if (slopeBare && !isOcean && !mountains) {
                    if (coldElevated) {
                        biome = chooseColdElevatedPeak(altM, temp, slope, snowNoise[idx], tempNoise[idx], coldElevatedIceSpikesDesert);
                    } else if (badlandsClimate || isBadlandsFamily(biome)) {
                        biome = chooseMesaBiome(altM, slope, treeMoisture, precip, seasonalPrecip, edgePattern);
                    } else {
                        biome = hasSnow ? FROZEN_PEAKS : STONY_PEAKS;
                    }
                }

                biome = adjustColdHighlandBiome(biome, altM, temp, precip, slope, hasSnow, alpinePressure);
                biome = diversifyOpenPlainBiome(biome, altM, temp, precip, treeMoisture, effTreeMoisture,
                        pCV, tSeason, slope, hasSnow, edgePattern, finePattern, alpinePressure);
                biome = softenWarmDryHillTransitions(biome, altM, temp, precip, treeMoisture, slope,
                        edgePattern, finePattern, pCV);

                // Coastal beach pass (tuning-1). The classifier never emits BEACH / SNOWY_BEACH /
                // STONY_SHORE on its own despite the PR title mentioning beach transitions; vanilla
                // SurfaceRules only paint sand on biomes already declared coastal. This pass uses
                // the 1-pixel elevPadded halo to detect ocean-adjacent land and downgrade the
                // biome to the appropriate vanilla shore variant.
                if (!isOcean && !isShoreOrInlandWaterBiome(biome)) {
                    int PW = W + 2;
                    int prr = r + 1, pcc = c + 1;
                    boolean adjacentToOcean =
                            elevPadded[(prr - 1) * PW + pcc] < 0f
                                    || elevPadded[(prr + 1) * PW + pcc] < 0f
                                    || elevPadded[prr * PW + (pcc - 1)] < 0f
                                    || elevPadded[prr * PW + (pcc + 1)] < 0f;
                    if (adjacentToOcean) {
                        biome = chooseShoreBiome(biome, temp, slope, hasSnow);
                    }
                }

                out[idx] = biome;
            }
        }
        return out;
    }


    private static short chooseWarmDryOpenTransition(float altM, float temp, float precip,
                                                     float treeMoisture, float slope,
                                                     float edgePattern, float finePattern,
                                                     boolean seasonalPrecip) {
        // Use vanilla hilly transition biomes instead of promoting every warm/dry upland to
        // savanna_plateau. Keep stony_peaks/frozen_peaks untouched: this helper is only called
        // for warm/dry open terrain after the peak logic has already run.
        boolean hilly = altM > 520f || slope > 0.30f;
        boolean steepHilly = slope > 0.40f;
        boolean highRolling = altM > 720f && slope > 0.16f && slope < 0.42f;
        boolean marginalTemperate = temp < 20.5f && precip > 430f && treeMoisture > 0.34f;

        if (!hilly) {
            return SAVANNA;
        }

        if (marginalTemperate && slope > 0.34f && edgePattern < 0.48f) {
            return WINDSWEPT_FOREST;
        }

        if (steepHilly || (seasonalPrecip && slope > 0.28f)) {
            return edgePattern < 0.76f ? WINDSWEPT_SAVANNA : SAVANNA;
        }

        // Plateaus still exist, but only as caps on true rolling warm uplands, not as the default
        // replacement for every former plains pixel with a bit of altitude.
        float plateauShare = 0.16f
                + 0.22f * clamp01((altM - 720f) / 900f)
                + 0.10f * clamp01((0.62f - treeMoisture) / 0.42f);
        if (highRolling && finePattern < Math.min(0.42f, plateauShare)) {
            return SAVANNA_PLATEAU;
        }

        if (edgePattern < 0.22f + 0.22f * clamp01((slope - 0.24f) / 0.22f)) {
            return WINDSWEPT_SAVANNA;
        }

        return SAVANNA;
    }

    private static short softenWarmDryHillTransitions(short biome, float altM, float temp, float precip,
                                                       float treeMoisture, float slope,
                                                       float edgePattern, float finePattern, float pCV) {
        // Final pass for warm/dry hills. This deliberately avoids windswept_hills and
        // windswept_gravelly_hills because they read as stone/gravel fallbacks in-game.
        if (biome != SAVANNA && biome != SAVANNA_PLATEAU) {
            return biome;
        }
        if (temp < 15.5f || precip > 1050f || treeMoisture > 0.95f) {
            return biome;
        }

        boolean seasonalPrecip = pCV > 80f;
        boolean truePlateau = altM > 720f && slope > 0.16f && slope < 0.40f;
        boolean steepTransition = slope > 0.38f || seasonalPrecip && slope > 0.30f;
        boolean marginalTemperate = temp < 20.5f && precip > 430f && treeMoisture > 0.34f;

        if (biome == SAVANNA_PLATEAU) {
            if (marginalTemperate && slope > 0.30f && edgePattern < 0.55f) {
                return WINDSWEPT_FOREST;
            }
            if (steepTransition) {
                return WINDSWEPT_SAVANNA;
            }
            if (!truePlateau) {
                return SAVANNA;
            }

            float keepPlateau = 0.30f
                    + 0.24f * clamp01((altM - 800f) / 850f)
                    - 0.14f * clamp01((treeMoisture - 0.52f) / 0.34f);
            if (finePattern > Math.max(0.18f, keepPlateau)) {
                return slope > 0.26f ? WINDSWEPT_SAVANNA : SAVANNA;
            }
            return SAVANNA_PLATEAU;
        }

        if ((altM > 640f || slope > 0.34f) && edgePattern < 0.28f + 0.24f * clamp01((slope - 0.30f) / 0.24f)) {
            return marginalTemperate ? WINDSWEPT_FOREST : WINDSWEPT_SAVANNA;
        }

        return biome;
    }


    private static short diversifyOpenPlainBiome(short biome, float altM, float temp, float precip,
                                                   float treeMoisture, float effTreeMoisture, float pCV,
                                                   float tSeason, float slope, boolean hasSnow,
                                                   float edgePattern, float finePattern, float alpinePressure) {
        // Plains should mean genuinely open, low-to-mid, temperate terrain. The first classifier
        // pass is intentionally conservative; this final pass breaks broad vanilla plains sheets
        // into nearby vanilla climate families without adding custom biomes or stony/gravelly hill fallbacks.
        if (biome != PLAINS && biome != SUNFLOWER_PLAINS && biome != MEADOW) {
            return biome;
        }

        boolean upland = altM > 260f || slope > 0.28f;
        boolean highland = altM > 850f || alpinePressure > 0.32f;
        boolean stablePrecip = pCV < 55f;
        boolean seasonalPrecip = pCV > 80f;
        boolean stableTemp = tSeason < 1000f;
        boolean cool = temp >= 5f && temp < 12f;
        boolean cold = temp < 5f;
        boolean temperate = temp >= 12f && temp < 20f;
        boolean warm = temp >= 20f && temp < 26f;
        boolean hot = temp >= 26f;

        // Tuning-2: the broad plains-to-snow override was the biggest cause of the
        // "snow goes on for miles before the first mountain" effect. `cold` (temp<5)
        // alone — with no elevation requirement — used to flip PLAINS to SNOWY_PLAINS
        // across vast cold-lowland sheets, and the highland-temp gate at 6.5 swept
        // most of the mid-altitude band into snow too. Now: ground snow still wins,
        // cold must come with at least upland (altM>260) to count, and the highland
        // gate drops from 6.5 to 4.5 so only genuinely cold highlands auto-snow.
        if (hasSnow || (cold && upland) || (highland && temp < 4.5f)) {
            if (treeMoisture > 0.42f || effTreeMoisture > 0.28f || precip > 420f) {
                float taigaShare = clamp01((treeMoisture - 0.30f) / 0.55f)
                        + 0.18f * clamp01((precip - 420f) / 520f);
                short snowyOpen = (slope > 0.62f && altM > 1100f) ? SNOWY_SLOPES : SNOWY_PLAINS;
                return mix(snowyOpen, SNOWY_TAIGA, Math.min(0.72f, taigaShare), edgePattern);
            }
            return (slope > 0.70f && altM > 1200f) ? SNOWY_SLOPES : SNOWY_PLAINS;
        }

        // Meadows are kept, but only in cool/moist uplands. Near dry or warm biomes they were
        // acting like another green filler, which looked wrong beside desert and badlands.
        if (biome == MEADOW) {
            boolean validMeadow = cool && upland && precip > 620f && treeMoisture > 0.58f && slope < 0.55f;
            if (validMeadow) {
                return MEADOW;
            }
            if ((warm || hot || temp > 17f) && (precip < 760f || treeMoisture < 0.72f || seasonalPrecip)) {
                return chooseWarmDryOpenTransition(altM, temp, precip, treeMoisture, slope,
                        edgePattern, finePattern, seasonalPrecip);
            }
            return treeMoisture > 0.55f ? FOREST : PLAINS;
        }

        // Warm semi-dry open land should usually be savanna, not plains. This absorbs a large
        // part of the over-broad plains bands without touching mesa or peak behavior.
        if ((warm || hot) && (precip < 820f || treeMoisture < 0.76f || seasonalPrecip)) {
            float savannaShare = 0.45f
                    + 0.25f * clamp01((24f - Math.abs(temp - 24f)) / 12f)
                    + 0.22f * clamp01((820f - precip) / 620f)
                    + 0.18f * clamp01((0.76f - treeMoisture) / 0.56f);
            if (hot && precip < 330f && treeMoisture < 0.30f && finePattern < 0.42f) {
                return DESERT;
            }
            if (edgePattern < Math.min(0.92f, savannaShare)) {
                return chooseWarmDryOpenTransition(altM, temp, precip, treeMoisture, slope,
                        edgePattern, finePattern, seasonalPrecip);
            }
            return biome == SUNFLOWER_PLAINS ? PLAINS : biome;
        }

        // The dry side of temperate plains should move toward vanilla savanna/desert instead
        // of staying as generic green plains over flat terrain.
        if (temperate && (precip < 540f || treeMoisture < 0.42f || seasonalPrecip)) {
            float dryOpenShare = 0.28f
                    + 0.28f * clamp01((18.5f - Math.abs(temp - 18.5f)) / 9f)
                    + 0.22f * clamp01((540f - precip) / 360f)
                    + 0.18f * clamp01((0.42f - treeMoisture) / 0.30f);
            if (temp >= 16f && edgePattern < Math.min(0.78f, dryOpenShare)) {
                return chooseWarmDryOpenTransition(altM, temp, precip, treeMoisture, slope,
                        edgePattern, finePattern, seasonalPrecip);
            }
            if (temp >= 17f && precip < 260f && treeMoisture < 0.22f && finePattern < 0.30f) {
                return DESERT;
            }
            return biome == SUNFLOWER_PLAINS ? PLAINS : biome;
        }

        // Cool open land with enough moisture should drift into taiga patches rather than endless
        // plains. Beta-on worlds get a little more of this through alpinePressure.
        if (cool && (treeMoisture > 0.38f || precip > 460f || highland)) {
            float taigaShare = 0.16f
                    + 0.34f * clamp01((treeMoisture - 0.34f) / 0.56f)
                    + 0.22f * clamp01((precip - 460f) / 620f)
                    + 0.22f * clamp01((altM - 250f) / 900f)
                    + 0.22f * alpinePressure;
            if (edgePattern < Math.min(0.78f, taigaShare)) {
                return TAIGA;
            }
            if (upland && precip > 650f && treeMoisture > 0.58f && finePattern < 0.24f) {
                return MEADOW;
            }
            return biome == SUNFLOWER_PLAINS ? PLAINS : biome;
        }

        // Temperate plains get vanilla forest/flower/sunflower patches. This is deliberately
        // climate-gated so plains remain possible, just not dominant everywhere.
        if (temperate) {
            if (treeMoisture > 0.92f || precip > 980f) {
                float forestShare = 0.30f
                        + 0.36f * clamp01((treeMoisture - 0.80f) / 0.70f)
                        + 0.22f * clamp01((precip - 850f) / 700f);
                if (edgePattern < Math.min(0.82f, forestShare)) {
                    if (stablePrecip && stableTemp && finePattern > 0.82f) {
                        return FLOWER_FOREST;
                    }
                    if (stableTemp && finePattern < 0.22f) {
                        return BIRCH_FOREST;
                    }
                    return FOREST;
                }
            } else if (treeMoisture > 0.62f || precip > 700f) {
                float forestShare = 0.12f
                        + 0.24f * clamp01((treeMoisture - 0.58f) / 0.44f)
                        + 0.14f * clamp01((precip - 700f) / 480f);
                if (finePattern < Math.min(0.46f, forestShare)) {
                    return stableTemp && edgePattern > 0.62f ? BIRCH_FOREST : FOREST;
                }
            }

            if (stablePrecip && stableTemp && precip > 500f && precip < 930f
                    && treeMoisture > 0.42f && treeMoisture < 0.92f
                    && slope < 0.28f && altM < 520f) {
                float sunflowerShare = 0.10f + 0.12f * clamp01((760f - Math.abs(precip - 640f)) / 760f);
                if (edgePattern < sunflowerShare || (biome == SUNFLOWER_PLAINS && edgePattern < 0.58f)) {
                    return SUNFLOWER_PLAINS;
                }
            }
        }

        // Dry/cool or dry/temperate uplands should not remain flat green plains forever. Use
        // vanilla open transitions, not windswept hills.
        if ((precip < 430f || treeMoisture < 0.34f) && upland) {
            if (temp > 15f && finePattern < 0.45f) {
                return SAVANNA;
            }
            if (temp < 8f) {
                return SNOWY_PLAINS;
            }
        }

        return biome;
    }

    private static short adjustColdHighlandBiome(short biome, float altM, float temp, float precip,
                                                 float slope, boolean hasSnow, float alpinePressure) {
        // High open areas near cold climates should not stay as ordinary plains. This is a final
        // safety pass, not a fallback: it only upgrades already-selected open/forest biomes when
        // altitude and local lapse-rate make the biome visibly alpine/cold.
        // Tuning-2: pull the temp threshold from 6.5 to 5.0 and the altM threshold
        // from 900 to 1100 so forests/taigas only flip to snowy variants in genuinely
        // cold high zones, not across broad mid-altitude bands. hasSnow still forces
        // conversion wherever the ground is actually snowy.
        boolean coldHighland = temp < 5.0f && precip > 90f
                && (altM > 1100f || alpinePressure > 0.40f || hasSnow);
        if (!coldHighland) {
            return biome;
        }

        if (biome == PLAINS || biome == SUNFLOWER_PLAINS || biome == MEADOW) {
            return (slope > 0.72f && altM > 1300f) ? SNOWY_SLOPES : SNOWY_PLAINS;
        }

        if (biome == FOREST || biome == BIRCH_FOREST || biome == FLOWER_FOREST
                || biome == OLD_GROWTH_BIRCH_FOREST) {
            // Tuning-2: was temp<4.5 || altM>1250 — prefer TAIGA over SNOWY_TAIGA
            // more often so the cold-forest band reads as taiga, not snowy taiga.
            return temp < 3.0f || altM > 1500f ? SNOWY_TAIGA : TAIGA;
        }

        if ((biome == TAIGA || biome == OLD_GROWTH_PINE_TAIGA || biome == OLD_GROWTH_SPRUCE_TAIGA)
                && (temp < 1.5f || altM > 1500f || hasSnow)) {
            // Tuning-2: was temp<2.5 || altM>1250 — keep mid-altitude cold taigas
            // as their pine/spruce variants instead of folding into snowy_taiga.
            return SNOWY_TAIGA;
        }

        if (biome == SAVANNA || biome == SAVANNA_PLATEAU) {
            return SNOWY_PLAINS;
        }

        return biome;
    }

    private static short chooseColdElevatedPeak(float altM, float temp, float slope,
                                                 float snowNoiseValue, float rockNoiseValue,
                                                 boolean mixJaggedIntoRock) {
        // Frozen peaks become more common with altitude, without moving the snowy_slope branch.
        // Tuning-1: widen ramp and lower frozen share so stony_peaks remain visible on tall peaks.
        // Was (altM - 1800f) / 2200f, 0.08 + 0.55*alt + 0.20*cold, cap 0.82.
        float altitudeFactor = clamp01((altM - 2400f) / 3000f);
        float coldFactor = clamp01((4f - temp) / 12f);
        float frozenShare = clamp01(0.05f + 0.30f * altitudeFactor + 0.15f * coldFactor);
        frozenShare = Math.min(0.55f, frozenShare);

        // SNOW_NOISE is already sampled for this pixel; reuse it so the blend is spatial, not random per tick.
        float pattern = clamp01(0.5f + snowNoiseValue / 10f);
        if (pattern < frozenShare) {
            return FROZEN_PEAKS;
        }

        if (mixJaggedIntoRock) {
            float steepFactor = clamp01((slope - 0.78f) / 0.70f);
            float jaggedShare = clamp01(0.08f + 0.06f * altitudeFactor + 0.08f * steepFactor);
            float rockPattern = clamp01(0.42f - rockNoiseValue / 1.4f - 0.10f * altitudeFactor - 0.05f * steepFactor);
            if (rockPattern < jaggedShare) {
                return JAGGED_PEAKS;
            }
        }

        return STONY_PEAKS;
    }

    private static short chooseMesaBiome(float altM, float slope, float treeMoisture,
                                         float precip, boolean seasonalPrecip, float pattern) {
        float dryErodedShare = clamp01((0.34f - treeMoisture) / 0.34f);
        float steepShare = clamp01((slope - 0.72f) / 0.35f);
        if (pattern < Math.max(0.30f * dryErodedShare, 0.55f * steepShare)) {
            return ERODED_BADLANDS;
        }

        float woodedShare = clamp01((treeMoisture - 0.28f) / 0.34f)
                * clamp01((precip - 160f) / 340f)
                * clamp01((altM - 350f) / 900f)
                * (seasonalPrecip ? 0.55f : 1.0f);
        return mix(BADLANDS, WOODED_BADLANDS, 0.35f * woodedShare, pattern);
    }

    private static boolean isBadlandsFamily(short biome) {
        return biome == BADLANDS || biome == ERODED_BADLANDS || biome == WOODED_BADLANDS;
    }

    private static short mix(short first, short second, float secondShare, float pattern) {
        return pattern < clamp01(secondShare) ? second : first;
    }

    private static boolean isShoreOrInlandWaterBiome(short biome) {
        // Biomes that should never be re-classified by the coastal pass: existing shores,
        // rivers (they merge with ocean naturally), and mushroom_fields (vanilla preserves
        // mushroom coastline as part of its identity).
        return biome == BEACH || biome == SNOWY_BEACH || biome == STONY_SHORE
                || biome == RIVER || biome == FROZEN_RIVER
                || biome == MUSHROOM_FIELDS;
    }

    private static short chooseShoreBiome(short biome, float temp, float slope, boolean hasSnow) {
        // Rocky / windswept / peak biomes should meet the ocean as a stony shore so the
        // transition reads as a cliff rather than a sand strip.
        if (biome == STONY_PEAKS || biome == FROZEN_PEAKS || biome == JAGGED_PEAKS
                || biome == SNOWY_SLOPES || biome == WINDSWEPT_HILLS
                || biome == WINDSWEPT_GRAVELLY_HILLS || biome == WINDSWEPT_FOREST
                || biome == WINDSWEPT_SAVANNA) {
            return STONY_SHORE;
        }
        // Steep cool coasts also resolve to stony shore even when the upland biome was forest/etc.
        if (slope > 0.40f && temp >= 2f) {
            return STONY_SHORE;
        }
        // Cold or snowy coasts get the snowy beach variant.
        if (hasSnow || temp < 2f) {
            return SNOWY_BEACH;
        }
        // Default: sandy beach for temperate / warm coasts (incl. jungle, badlands, etc).
        return BEACH;
    }

    private static float clamp01(float value) {
        if (value < 0f) return 0f;
        if (value > 1f) return 1f;
        return value;
    }

    private static float[] computeSlopeRatio(float[] elevPadded, int H, int W, float pixelSizeM) {
        // Sobel kernels / 8 applied to (H+2, W+2) padded array → (H, W) output
        float[] slope = new float[H * W];
        int PW = W + 2;
        float[] sx = {-1,0,1, -2,0,2, -1,0,1};
        float[] sy = {-1,-2,-1, 0,0,0, 1,2,1};
        for (int r = 0; r < H; r++) {
            for (int c = 0; c < W; c++) {
                float dx = 0, dy = 0;
                for (int kr = 0; kr < 3; kr++)
                    for (int kc = 0; kc < 3; kc++) {
                        float v = elevPadded[(r + kr) * PW + (c + kc)];
                        dx += v * sx[kr * 3 + kc];
                        dy += v * sy[kr * 3 + kc];
                    }
                dx /= 8f; dy /= 8f;
                slope[r * W + c] = (float) Math.sqrt(dx * dx + dy * dy) / pixelSizeM;
            }
        }
        return slope;
    }
}
