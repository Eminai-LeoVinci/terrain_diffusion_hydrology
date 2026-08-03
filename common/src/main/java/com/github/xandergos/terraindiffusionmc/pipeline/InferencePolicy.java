package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;

import java.util.Locale;

/** Provider-specific inference choices kept independent from model execution. */
public final class InferencePolicy {
    private InferencePolicy() {
    }

    public static int decoderBatchSize() {
        return decoderBatchSize(
                TerrainDiffusionConfig.decoderBatchSize(),
                OnnxModel.getResolvedInferenceProvider(),
                TerrainDiffusionConfig.buildVariant(),
                TerrainDiffusionConfig.inferenceDevice());
    }

    static int decoderBatchSize(int configured, String provider, String buildVariant, String device) {
        if (configured > 0) return Math.max(1, Math.min(8, configured));
        String normalizedProvider = normalize(provider);
        String normalizedVariant = normalize(buildVariant);
        String normalizedDevice = normalize(device);
        if (normalizedProvider.contains("cuda") || normalizedVariant.contains("cuda")) return 8;
        if (normalizedProvider.contains("directml") || normalizedProvider.equals("dml")
                || normalizedVariant.contains("directml") || normalizedVariant.contains("dml")) return 4;
        if (normalizedProvider.contains("coreml") || normalizedVariant.contains("coreml")) return 2;
        if (normalizedProvider.contains("cpu") || normalizedVariant.equals("cpu")
                || normalizedDevice.equals("cpu")) return 2;
        return 4;
    }

    public static boolean keepResident(TerrainDiffusionConfig.SessionProfile profile, String modelName) {
        return switch (profile) {
            case LOW_VRAM -> false;
            case BALANCED -> "base".equals(modelName) || "decoder".equals(modelName);
            case FAST -> true;
        };
    }

    private static String normalize(String value) {
        return value == null ? "" : value.trim().toLowerCase(Locale.ROOT);
    }
}
