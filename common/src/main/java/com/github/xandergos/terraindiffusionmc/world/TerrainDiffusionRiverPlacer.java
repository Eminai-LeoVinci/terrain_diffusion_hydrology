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
 * Materialises the fluvial post-process as actual source-water blocks during chunk decoration.
 *
 * <p>The terrain density function already carves the river/lake beds because it consumes the
 * adjusted heightmap. This pass fills the air column between that carved bed and the routed
 * water-surface elevation produced by the same cached tile.</p>
 */
public final class TerrainDiffusionRiverPlacer {
    private static final Logger LOG = LoggerFactory.getLogger(TerrainDiffusionRiverPlacer.class);

    private static final int CHUNK_SIZE = 16;
    private static final int WATER_SET_FLAGS = 2;
    private static final BlockState WATER = Blocks.WATER.defaultBlockState();
    private static final BlockState AIR = Blocks.AIR.defaultBlockState();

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
