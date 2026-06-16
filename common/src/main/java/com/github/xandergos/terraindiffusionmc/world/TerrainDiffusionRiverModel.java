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

    /** Drop routed river and lake beds/surfaces by two Minecraft blocks for stronger terrain integration. */
    public static final int RIVER_LAKE_VERTICAL_INSET_BLOCKS = 2;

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

        RawWaterGeometry raw = rawWaterGeometry(data, localX, localZ);
        if (raw == null) {
            return null;
        }

        int carvedBedY = raw.carvedBedY - RIVER_LAKE_VERTICAL_INSET_BLOCKS;
        int waterSurfaceY = raw.waterSurfaceY - RIVER_LAKE_VERTICAL_INSET_BLOCKS;
        int targetBedY = smoothedTargetBedY(data, localX, localZ, raw) - RIVER_LAKE_VERTICAL_INSET_BLOCKS;
        if (waterSurfaceY <= targetBedY) {
            targetBedY = waterSurfaceY - 1;
        }

        int fillMinY = Math.max(minBuildY, targetBedY + 1);
        int fillMaxY = Math.min(maxBuildYInclusive, waterSurfaceY);
        if (fillMinY > fillMaxY) {
            return null;
        }

        int biomeMinY = targetBedY - BIOME_MARGIN_BELOW_BED;
        int biomeMaxY = waterSurfaceY + BIOME_MARGIN_ABOVE_SURFACE;
        return new WaterColumn(waterMask, targetBedY, carvedBedY, waterSurfaceY, fillMinY, fillMaxY, biomeMinY, biomeMaxY);
    }


    private static RawWaterGeometry rawWaterGeometry(HeightmapData data, int localX, int localZ) {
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

        // Use the same depth rule as the visual mask, but bias upward from the old 1-block
        // rill.  Narrow streams get a real navigable slot instead of intermittent puddles;
        // high-accumulation trunks still deepen progressively downstream.
        int minWaterDepth = 2 + Math.min(7, waterMask / 36);
        int baseTargetBedY = Math.min(baseCarvedBedY, baseWaterSurfaceY - minWaterDepth);
        if (baseWaterSurfaceY <= baseTargetBedY) {
            baseWaterSurfaceY = baseTargetBedY + 1;
        }
        return new RawWaterGeometry(waterMask, baseTargetBedY, baseCarvedBedY, baseWaterSurfaceY, minWaterDepth);
    }

    private static int smoothedTargetBedY(HeightmapData data, int localX, int localZ, RawWaterGeometry center) {
        int radius = center.waterMask >= 190 ? 3 : center.waterMask >= 80 ? 2 : 1;
        double weightedSum = center.targetBedY * 4.0;
        double weightSum = 4.0;

        for (int dz = -radius; dz <= radius; dz++) {
            int z = localZ + dz;
            if (z < 0 || z >= data.height) continue;
            for (int dx = -radius; dx <= radius; dx++) {
                int x = localX + dx;
                if (x < 0 || x >= data.width || (dx == 0 && dz == 0)) continue;
                RawWaterGeometry neighbour = rawWaterGeometry(data, x, z);
                if (neighbour == null) continue;
                double distance = Math.sqrt(dx * dx + dz * dz);
                if (distance > radius + 0.25) continue;
                double w = (1.0 / (1.0 + distance)) * (0.35 + 0.65 * Math.min(1.0, neighbour.waterMask / 255.0));
                weightedSum += neighbour.targetBedY * w;
                weightSum += w;
            }
        }

        int averaged = (int) Math.round(weightedSum / Math.max(0.0001, weightSum));
        int blended = (int) Math.round(center.targetBedY * 0.45 + averaged * 0.55);
        return Math.min(blended, center.waterSurfaceY - center.minWaterDepth);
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

    private static final class RawWaterGeometry {
        final int waterMask;
        final int targetBedY;
        final int carvedBedY;
        final int waterSurfaceY;
        final int minWaterDepth;

        RawWaterGeometry(int waterMask, int targetBedY, int carvedBedY, int waterSurfaceY, int minWaterDepth) {
            this.waterMask = waterMask;
            this.targetBedY = targetBedY;
            this.carvedBedY = carvedBedY;
            this.waterSurfaceY = waterSurfaceY;
            this.minWaterDepth = minWaterDepth;
        }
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
