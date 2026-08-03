package com.github.xandergos.terraindiffusionmc.world;

/** Binary terrain density used to keep vanilla aquifers from flooding carved caves below oceans. */
public final class SolidTerrainDensity {
    private SolidTerrainDensity() {
    }

    public static double sample(int surfaceY, int blockY) {
        return blockY < surfaceY ? 1.0 : -1.0;
    }
}
