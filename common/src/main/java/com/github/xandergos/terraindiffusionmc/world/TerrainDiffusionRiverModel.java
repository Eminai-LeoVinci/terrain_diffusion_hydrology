package com.github.xandergos.terraindiffusionmc.world;

import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeCatalog;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;

/**
 * Shared interpretation of the fluvial raster produced by {@code FluvialRiverNetwork}.
 *
 * <p>The explorer, the biome source and the chunk water placer must all read the same
 * river mask in the same way. Keeping the threshold, vertical water column and river-biome
 * selection here prevents the common failure mode where the preview shows a river but the
 * generated world samples a different approximation.</p>
 */
public final class TerrainDiffusionRiverModel {
    /** Any non-zero mask value is part of the rendered river/lake network. */
    public static final int MIN_RIVER_MASK = 1;

    /** Extra vertical biome margin below the carved bed for Minecraft's 4x4x4 biome cells. */
    private static final int BIOME_MARGIN_BELOW_BED = 4;

    /** Extra vertical biome margin above the water surface for banks, fog/color sampling and quart cells. */
    private static final int BIOME_MARGIN_ABOVE_SURFACE = 7;

    /** Drop routed river and lake beds/surfaces by exactly one Minecraft block for better terrain integration. */
    public static final int RIVER_LAKE_VERTICAL_INSET_BLOCKS = 1;

    private TerrainDiffusionRiverModel() {
    }

    public static boolean hasRiverColumn(HeightmapData data, int localX, int localZ) {
        return rawRiverMask(data, localX, localZ) >= MIN_RIVER_MASK
                && rawWaterSurfaceMeters(data, localX, localZ) != Short.MIN_VALUE;
    }

    public static short riverBiomeIndexFor(HeightmapData data, int localX, int localZ, int blockY, short baseBiomeIndex) {
        WaterColumn column = waterColumn(data, localX, localZ, Integer.MIN_VALUE / 4, Integer.MAX_VALUE / 4);
        if (column == null) {
            return baseBiomeIndex;
        }

        int quartCellMinY = blockY;
        int quartCellMaxY = blockY + 3;
        if (quartCellMaxY < column.biomeMinY || quartCellMinY > column.biomeMaxY) {
            return baseBiomeIndex;
        }

        return isFrozenRiverBase(baseBiomeIndex) ? TerrainBiomeCatalog.FROZEN_RIVER : TerrainBiomeCatalog.RIVER;
    }

    public static WaterColumn waterColumn(HeightmapData data, int localX, int localZ,
                                          int minBuildY, int maxBuildYInclusive) {
        if (data == null || data.heightmap == null || data.riverWater == null || data.riverWaterSurface == null) {
            return null;
        }
        if (localZ < 0 || localZ >= data.height || localX < 0 || localX >= data.width) {
            return null;
        }

        int waterMask = rawRiverMask(data, localX, localZ);
        if (waterMask < MIN_RIVER_MASK) {
            return null;
        }

        short surfaceMeters = rawWaterSurfaceMeters(data, localX, localZ);
        if (surfaceMeters == Short.MIN_VALUE) {
            return null;
        }

        int baseCarvedBedY = HeightConverter.convertToMinecraftHeight(data.heightmap[localZ][localX]);
        int baseWaterSurfaceY = HeightConverter.convertToMinecraftHeight(surfaceMeters);

        // Use the same depth rule as the visual mask: a tiny rill remains shallow,
        // a high-accumulation trunk river gets a deeper water column.
        int minWaterDepth = 1 + Math.min(6, waterMask / 42);
        int baseTargetBedY = Math.min(baseCarvedBedY, baseWaterSurfaceY - minWaterDepth);
        if (baseWaterSurfaceY <= baseTargetBedY) {
            baseWaterSurfaceY = baseTargetBedY + 1;
        }

        int carvedBedY = baseCarvedBedY - RIVER_LAKE_VERTICAL_INSET_BLOCKS;
        int waterSurfaceY = baseWaterSurfaceY - RIVER_LAKE_VERTICAL_INSET_BLOCKS;
        int targetBedY = baseTargetBedY - RIVER_LAKE_VERTICAL_INSET_BLOCKS;

        int fillMinY = Math.max(minBuildY, targetBedY + 1);
        int fillMaxY = Math.min(maxBuildYInclusive, waterSurfaceY);
        if (fillMinY > fillMaxY) {
            return null;
        }

        int biomeMinY = targetBedY - BIOME_MARGIN_BELOW_BED;
        int biomeMaxY = waterSurfaceY + BIOME_MARGIN_ABOVE_SURFACE;
        return new WaterColumn(waterMask, targetBedY, carvedBedY, waterSurfaceY, fillMinY, fillMaxY, biomeMinY, biomeMaxY);
    }

    private static int rawRiverMask(HeightmapData data, int localX, int localZ) {
        if (data == null || data.riverWater == null || localZ < 0 || localZ >= data.height || localX < 0 || localX >= data.width) {
            return 0;
        }
        return data.riverWater[localZ][localX] & 0xFFFF;
    }

    private static short rawWaterSurfaceMeters(HeightmapData data, int localX, int localZ) {
        if (data == null || data.riverWaterSurface == null || localZ < 0 || localZ >= data.height || localX < 0 || localX >= data.width) {
            return Short.MIN_VALUE;
        }
        return data.riverWaterSurface[localZ][localX];
    }

    private static boolean isFrozenRiverBase(short baseBiomeIndex) {
        return switch (baseBiomeIndex) {
            case TerrainBiomeCatalog.SNOWY_PLAINS,
                    TerrainBiomeCatalog.ICE_SPIKES,
                    TerrainBiomeCatalog.SNOWY_TAIGA,
                    TerrainBiomeCatalog.GROVE,
                    TerrainBiomeCatalog.SNOWY_SLOPES,
                    TerrainBiomeCatalog.FROZEN_PEAKS,
                    TerrainBiomeCatalog.JAGGED_PEAKS,
                    TerrainBiomeCatalog.SNOWY_BEACH,
                    TerrainBiomeCatalog.COLD_OCEAN,
                    TerrainBiomeCatalog.DEEP_COLD_OCEAN,
                    TerrainBiomeCatalog.FROZEN_OCEAN,
                    TerrainBiomeCatalog.DEEP_FROZEN_OCEAN,
                    TerrainBiomeCatalog.FROZEN_RIVER -> true;
            default -> false;
        };
    }

    public static final class WaterColumn {
        public final int waterMask;
        public final int targetBedY;
        public final int carvedBedY;
        public final int waterSurfaceY;
        public final int fillMinY;
        public final int fillMaxY;
        public final int biomeMinY;
        public final int biomeMaxY;

        private WaterColumn(int waterMask, int targetBedY, int carvedBedY, int waterSurfaceY,
                            int fillMinY, int fillMaxY, int biomeMinY, int biomeMaxY) {
            this.waterMask = waterMask;
            this.targetBedY = targetBedY;
            this.carvedBedY = carvedBedY;
            this.waterSurfaceY = waterSurfaceY;
            this.fillMinY = fillMinY;
            this.fillMaxY = fillMaxY;
            this.biomeMinY = biomeMinY;
            this.biomeMaxY = biomeMaxY;
        }
    }
}
