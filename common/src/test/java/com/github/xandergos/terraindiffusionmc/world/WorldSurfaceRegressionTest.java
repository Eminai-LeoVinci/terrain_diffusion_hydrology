package com.github.xandergos.terraindiffusionmc.world;

/** Dependency-free checks for terrain solidity and scaled surface climate policy. */
public final class WorldSurfaceRegressionTest {
    private WorldSurfaceRegressionTest() {
    }

    public static void main(String[] args) {
        require(SolidTerrainDensity.sample(63, -32) == 1.0,
                "Sub-ocean terrain must stay fully solid");
        require(SolidTerrainDensity.sample(63, 62) == 1.0,
                "Block below the surface must be solid");
        require(SolidTerrainDensity.sample(63, 63) == -1.0,
                "Surface boundary must be empty");
        require(SolidTerrainDensity.sample(63, 120) == -1.0,
                "Block above the surface must be empty");

        require(TerrainSurfaceClimate.isColdBiome(0.0F),
                "Frozen biome was not considered cold");
        require(!TerrainSurfaceClimate.isColdBiome(0.15F),
                "Warm biome crossed the freeze threshold");
        require(!TerrainSurfaceClimate.isColdBiome(0.8F),
                "Warm biome was considered cold");
        System.out.println("World surface regression smoke test passed.");
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
