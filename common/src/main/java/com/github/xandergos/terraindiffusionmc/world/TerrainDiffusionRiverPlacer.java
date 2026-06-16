package com.github.xandergos.terraindiffusionmc.world;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.WorldGenLevel;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.ChunkPos;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Materialises the fluvial post-process as actual source-water blocks during chunk generation.
 *
 * <p>The terrain density function carves the river/lake beds from the same fluvial raster. This
 * pass makes the raster physical: it seals the bed after cave carving, fills the water column,
 * clears headroom above the water, and paints soft underwater clay margins on the wetted edge.</p>
 */
public final class TerrainDiffusionRiverPlacer {
    private static final Logger LOG = LoggerFactory.getLogger(TerrainDiffusionRiverPlacer.class);

    private static final int CHUNK_SIZE = 16;
    private static final int WATER_SET_FLAGS = 2;
    private static final int BANK_RADIUS_BLOCKS = 2;

    private static final BlockState WATER = Blocks.WATER.defaultBlockState();
    private static final BlockState AIR = Blocks.AIR.defaultBlockState();
    private static final BlockState GRAVEL = Blocks.GRAVEL.defaultBlockState();
    private static final BlockState CLAY = Blocks.CLAY.defaultBlockState();
    private static final BlockState DIRT = Blocks.DIRT.defaultBlockState();

    private TerrainDiffusionRiverPlacer() {}

    public static void placeRiverWater(WorldGenLevel level, ChunkAccess chunk) {
        try {
            placeRiverWaterUnsafe(level, chunk);
        } catch (Throwable t) {
            LOG.warn("Terrain Diffusion river water placement failed for chunk {}", chunk.getPos(), t);
        }
    }

    private static void placeRiverWaterUnsafe(WorldGenLevel level, ChunkAccess chunk) {
        int tileSize = TerrainDiffusionConfig.tileSize();
        if (tileSize <= 0 || Integer.bitCount(tileSize) != 1) {
            LOG.warn("Terrain Diffusion river placement skipped: tileSize={} is not a positive power of two", tileSize);
            return;
        }

        ChunkPos chunkPos = chunk.getPos();
        int chunkStartX = chunkPos.getMinBlockX();
        int chunkStartZ = chunkPos.getMinBlockZ();

        int tileShift = Integer.numberOfTrailingZeros(tileSize);
        int tileX = chunkStartX >> tileShift;
        int tileZ = chunkStartZ >> tileShift;
        int blockStartX = tileX << tileShift;
        int blockStartZ = tileZ << tileShift;
        int blockEndX = blockStartX + tileSize;
        int blockEndZ = blockStartZ + tileSize;

        HeightmapData data = LocalTerrainProvider.getInstance().fetchHeightmap(blockStartZ, blockStartX, blockEndZ, blockEndX);
        if (data == null || data.heightmap == null || data.riverWater == null || data.riverWaterSurface == null) {
            return;
        }

        int minY = minBuildHeight(chunk);
        int maxY = maxBuildHeightExclusive(chunk, minY) - 1;
        BlockPos.MutableBlockPos mutable = new BlockPos.MutableBlockPos();

        for (int dz = 0; dz < CHUNK_SIZE; dz++) {
            int worldZ = chunkStartZ + dz;
            int localZ = worldZ - blockStartZ;
            if (localZ < 0 || localZ >= data.height) continue;

            for (int dx = 0; dx < CHUNK_SIZE; dx++) {
                int worldX = chunkStartX + dx;
                int localX = worldX - blockStartX;
                if (localX < 0 || localX >= data.width) continue;

                TerrainDiffusionRiverModel.WaterColumn column = TerrainDiffusionRiverModel.waterColumn(data, localX, localZ, minY, maxY);
                if (column == null) continue;

                placeSealedBed(level, mutable, data, localX, localZ, worldX, worldZ, column, minY, maxY);

                for (int y = column.fillMinY; y <= column.fillMaxY; y++) {
                    mutable.set(worldX, y, worldZ);
                    if (level.ensureCanWrite(mutable)) {
                        level.setBlock(mutable, WATER, WATER_SET_FLAGS);
                    }
                }

                int clearMaxY = Math.min(maxY, Math.max(column.waterSurfaceY + 3, column.carvedBedY + 2));
                for (int y = column.fillMaxY + 1; y <= clearMaxY; y++) {
                    mutable.set(worldX, y, worldZ);
                    if (level.ensureCanWrite(mutable)) {
                        level.setBlock(mutable, AIR, WATER_SET_FLAGS);
                    }
                }
            }
        }
    }

    private static void placeSealedBed(WorldGenLevel level, BlockPos.MutableBlockPos mutable,
                                       HeightmapData data, int localX, int localZ,
                                       int worldX, int worldZ,
                                       TerrainDiffusionRiverModel.WaterColumn column,
                                       int minY, int maxY) {
        int bedY = clamp(column.targetBedY, minY, maxY);
        BlockState bedState = underwaterMarginMaterial(data, localX, localZ, worldX, worldZ, column, minY, maxY);
        for (int y = Math.max(minY, bedY - 1); y <= bedY; y++) {
            mutable.set(worldX, y, worldZ);
            if (level.ensureCanWrite(mutable)) {
                level.setBlock(mutable, y == bedY ? bedState : DIRT, WATER_SET_FLAGS);
            }
        }
    }

    private static BlockState underwaterMarginMaterial(HeightmapData data, int localX, int localZ,
                                                       int worldX, int worldZ,
                                                       TerrainDiffusionRiverModel.WaterColumn column,
                                                       int minY, int maxY) {
        int nearestDryDistance = nearestDryDistance(data, localX, localZ, minY, maxY);
        if (nearestDryDistance < 0) {
            return GRAVEL;
        }

        int waterDepth = column.fillMaxY - column.targetBedY + 1;
        if (waterDepth <= 0) {
            return GRAVEL;
        }

        if (nearestDryDistance <= 1) {
            return shouldPaintClay(worldX, worldZ, column.waterMask, nearestDryDistance) ? CLAY : GRAVEL;
        }

        if (nearestDryDistance <= BANK_RADIUS_BLOCKS && waterDepth <= 3) {
            return shouldPaintClay(worldX, worldZ, column.waterMask, nearestDryDistance) ? CLAY : GRAVEL;
        }

        return GRAVEL;
    }

    private static int nearestDryDistance(HeightmapData data, int localX, int localZ, int minY, int maxY) {
        int best = Integer.MAX_VALUE;
        for (int dz = -BANK_RADIUS_BLOCKS; dz <= BANK_RADIUS_BLOCKS; dz++) {
            int z = localZ + dz;
            if (z < 0 || z >= data.height) continue;
            for (int dx = -BANK_RADIUS_BLOCKS; dx <= BANK_RADIUS_BLOCKS; dx++) {
                if (dx == 0 && dz == 0) continue;
                int x = localX + dx;
                if (x < 0 || x >= data.width) continue;

                int distance = Math.abs(dx) + Math.abs(dz);
                if (distance == 0 || distance > BANK_RADIUS_BLOCKS + 1 || distance >= best) continue;

                TerrainDiffusionRiverModel.WaterColumn neighbour = TerrainDiffusionRiverModel.waterColumn(data, x, z, minY, maxY);
                if (neighbour == null) {
                    best = distance;
                }
            }
        }
        return best == Integer.MAX_VALUE ? -1 : best;
    }

    private static boolean shouldPaintClay(int worldX, int worldZ, int waterMask, int distance) {
        int h = coordinateHash(worldX, worldZ);
        int threshold = distance <= 1 ? 112 : 72;
        threshold += Math.min(12, waterMask / 24);
        return (h & 127) < threshold;
    }

    private static int coordinateHash(int x, int z) {
        int h = x * 0x1f1f1f1f ^ z * 0x5f356495;
        h ^= h >>> 16;
        h *= 0x45d9f3b;
        h ^= h >>> 16;
        return h & 0x7fffffff;
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    private static int minBuildHeight(Object heightAccessor) {
        Integer minY = invokeInt(heightAccessor, "getMinY");
        if (minY != null) return minY;

        Integer minBuildHeight = invokeInt(heightAccessor, "getMinBuildHeight");
        if (minBuildHeight != null) return minBuildHeight;

        return -64;
    }

    private static int maxBuildHeightExclusive(Object heightAccessor, int minY) {
        Integer maxY = invokeInt(heightAccessor, "getMaxY");
        if (maxY != null) return maxY;

        Integer maxBuildHeight = invokeInt(heightAccessor, "getMaxBuildHeight");
        if (maxBuildHeight != null) return maxBuildHeight;

        Integer height = invokeInt(heightAccessor, "getHeight");
        if (height != null) return minY + height;

        return 320;
    }

    private static Integer invokeInt(Object target, String methodName) {
        try {
            return ((Number) target.getClass().getMethod(methodName).invoke(target)).intValue();
        } catch (ReflectiveOperationException | RuntimeException ignored) {
            return null;
        }
    }
}
