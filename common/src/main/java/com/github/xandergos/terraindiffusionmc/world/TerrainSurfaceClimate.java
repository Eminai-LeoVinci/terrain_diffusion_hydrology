package com.github.xandergos.terraindiffusionmc.world;

/** Surface precipitation policy based on biome climate rather than scaled Minecraft altitude. */
public final class TerrainSurfaceClimate {
    public static final float VANILLA_FREEZE_THRESHOLD = 0.15F;

    private TerrainSurfaceClimate() {
    }

    public static boolean isColdBiome(float baseTemperature) {
        return baseTemperature < VANILLA_FREEZE_THRESHOLD;
    }
}
