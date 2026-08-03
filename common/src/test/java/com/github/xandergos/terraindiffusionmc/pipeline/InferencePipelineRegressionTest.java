package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;

import java.util.Arrays;

/** Dependency-free checks for batching policy and flat deterministic noise. */
public final class InferencePipelineRegressionTest {
    private InferencePipelineRegressionTest() {
    }

    public static void main(String[] args) {
        flatNoiseMatchesNestedNoise();
        decoderBatchPolicyIsBounded();
        sessionProfilesSelectExpectedModels();
        System.out.println("Inference pipeline regression checks passed.");
    }

    private static void flatNoiseMatchesNestedNoise() {
        verifyNoise(420L, -317, 211, 73, 91, 5, 64, 80);
        verifyNoise(-17L, -512, -513, 256, 256, 1, 256, 256);
        verifyNoise(Long.MIN_VALUE + 5, 13, -29, 31, 47, 6, 19, 23);
    }

    private static void verifyNoise(long seed, int y0, int x0, int height, int width,
                                    int channels, int tileHeight, int tileWidth) {
        float[][][] nested = GaussianNoisePatch.generate(
                seed, y0, x0, height, width, channels, tileHeight, tileWidth);
        float[] flat = GaussianNoisePatch.generateFlat(
                seed, y0, x0, height, width, channels, tileHeight, tileWidth);
        float[] expected = new float[flat.length];
        int offset = 0;
        for (float[][] channel : nested) {
            for (float[] row : channel) {
                System.arraycopy(row, 0, expected, offset, row.length);
                offset += row.length;
            }
        }
        require(Arrays.equals(expected, flat), "Flat Gaussian noise changed deterministic values");
    }

    private static void decoderBatchPolicyIsBounded() {
        require(InferencePolicy.decoderBatchSize(0, "CUDA", "unknown", "gpu") == 8,
                "CUDA automatic batch should be 8");
        require(InferencePolicy.decoderBatchSize(0, "DirectML", "unknown", "gpu") == 4,
                "DirectML automatic batch should be 4");
        require(InferencePolicy.decoderBatchSize(0, "CoreML", "unknown", "gpu") == 2,
                "CoreML automatic batch should be 2");
        require(InferencePolicy.decoderBatchSize(0, "CPU", "unknown", "cpu") == 2,
                "CPU automatic batch should be 2");
        require(InferencePolicy.decoderBatchSize(1, "CUDA", "cuda", "gpu") == 1,
                "Explicit batch 1 must disable batching");
        require(InferencePolicy.decoderBatchSize(99, "CUDA", "cuda", "gpu") == 8,
                "Explicit batch must be capped at 8");
    }

    private static void sessionProfilesSelectExpectedModels() {
        require(!InferencePolicy.keepResident(TerrainDiffusionConfig.SessionProfile.LOW_VRAM, "decoder"),
                "Low VRAM profile must offload decoder");
        require(!InferencePolicy.keepResident(TerrainDiffusionConfig.SessionProfile.BALANCED, "coarse"),
                "Balanced profile must offload coarse");
        require(InferencePolicy.keepResident(TerrainDiffusionConfig.SessionProfile.BALANCED, "base"),
                "Balanced profile must retain base");
        require(InferencePolicy.keepResident(TerrainDiffusionConfig.SessionProfile.BALANCED, "decoder"),
                "Balanced profile must retain decoder");
        require(InferencePolicy.keepResident(TerrainDiffusionConfig.SessionProfile.FAST, "coarse"),
                "Fast profile must retain all models");
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
