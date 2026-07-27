package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;
import com.github.xandergos.terraindiffusionmc.world.HeightConverter;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.Heightmap;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Integrates canonical fluvial data into Minecraft's block terrain.
 *
 * <p>The hydrology provider computes rivers and lakes once on the canonical native grid, then projects those fields
 * directly into block space. This class never samples or rasterizes the explorer detail map. It reads the projected
 * block-resolution beds and water surfaces used by the density function and fills the exact river/lake columns before
 * surface rules run.</p>
 */
public final class FluvialWaterIntegrator {
    private static final Logger LOG = LoggerFactory.getLogger(FluvialWaterIntegrator.class);
    private static final BlockState WATER = Blocks.WATER.defaultBlockState();
    /** Weak projected fringes shape the bank but must not force a full block of water. */
    private static final int MIN_FORCED_WATER_FIELD = 14;
    private static final int LAKE_SURFACE_LOWERING_BLOCKS = 0;

    private FluvialWaterIntegrator() {
    }

    /**
     * Resolve the first air block above the generated terrain for one column.
     *
     * <p>Hydrology elevations are stored in metres and Minecraft terrain is vertically quantized. A shallow channel
     * can therefore have its bed and water surface collapse to the same Minecraft Y. Only the interior of a water
     * body may force one full block; a weak projected fringe remains part of the bank.</p>
     */
    public static int terrainSurfaceY(HeightmapData data, int localZ, int localX) {
        short bedMetres = data.heightmap[localZ][localX];
        int terrainY = HeightConverter.convertToMinecraftHeight(bedMetres);

        if (!hasFluvialWater(data, localZ, localX)) {
            return terrainY;
        }

        short waterMetres = data.riverWaterSurface[localZ][localX];
        if (waterMetres < bedMetres) {
            return terrainY;
        }

        int waterY = projectedWaterY(data, localZ, localX, waterMetres);
        if (waterY > terrainY || waterField(data, localZ, localX) < MIN_FORCED_WATER_FIELD) {
            return terrainY;
        }
        return waterY - 1;
    }

    /** Returns the exclusive top Y of a fluvial water column, or {@link Integer#MIN_VALUE} when absent. */
    public static int waterSurfaceY(HeightmapData data, int localZ, int localX) {
        if (!hasFluvialWater(data, localZ, localX)) {
            return Integer.MIN_VALUE;
        }
        short bedMetres = data.heightmap[localZ][localX];
        short waterMetres = data.riverWaterSurface[localZ][localX];
        if (waterMetres < bedMetres) {
            return Integer.MIN_VALUE;
        }
        int terrainY = HeightConverter.convertToMinecraftHeight(bedMetres);
        int waterY = projectedWaterY(data, localZ, localX, waterMetres);
        if (waterY <= terrainY && waterField(data, localZ, localX) < MIN_FORCED_WATER_FIELD) {
            return Integer.MIN_VALUE;
        }
        return waterY;
    }

    /**
     * Fill canonical river/lake water in one completed noise chunk.
     *
     * <p>This method is called from the noise-generator future before the SURFACE stage. Surface rules and later
     * freezing features therefore see actual water blocks, while structures and non-air terrain remain untouched.</p>
     */
    public static ChunkAccess applyToNoiseChunk(
            ChunkAccess chunk,
            int minBuildY,
            int maxBuildYExclusive,
            BlockStateSetter blockStateSetter
    ) {
        try {
            apply(chunk, minBuildY, maxBuildYExclusive, blockStateSetter);
        } catch (RuntimeException exception) {
            LOG.error("Failed to integrate fluvial water in chunk {}", chunk.getPos(), exception);
        }
        return chunk;
    }

    private static void apply(
            ChunkAccess chunk,
            int minBuildY,
            int maxBuildYExclusive,
            BlockStateSetter blockStateSetter
    ) {
        int tileSize = com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig.tileSize();
        int tileShift = Integer.numberOfTrailingZeros(tileSize);
        int chunkMinX = chunk.getPos().getMinBlockX();
        int chunkMinZ = chunk.getPos().getMinBlockZ();

        int tileX = chunkMinX >> tileShift;
        int tileZ = chunkMinZ >> tileShift;
        int blockStartX = tileX << tileShift;
        int blockStartZ = tileZ << tileShift;
        int blockEndX = blockStartX + tileSize;
        int blockEndZ = blockStartZ + tileSize;

        HeightmapData data = LocalTerrainProvider.getInstance()
                .fetchHeightmap(blockStartZ, blockStartX, blockEndZ, blockEndX);
        if (data == null || data.heightmap == null || data.riverWaterSurface == null) {
            return;
        }

        if (maxBuildYExclusive <= minBuildY) {
            return;
        }

        Heightmap worldSurface = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.WORLD_SURFACE_WG);
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();

        for (int localChunkZ = 0; localChunkZ < 16; localChunkZ++) {
            int worldZ = chunkMinZ + localChunkZ;
            int localDataZ = worldZ - blockStartZ;
            if (localDataZ < 0 || localDataZ >= data.height) continue;

            for (int localChunkX = 0; localChunkX < 16; localChunkX++) {
                int worldX = chunkMinX + localChunkX;
                int localDataX = worldX - blockStartX;
                if (localDataX < 0 || localDataX >= data.width) continue;

                int waterTopExclusive = waterSurfaceY(data, localDataZ, localDataX);
                if (waterTopExclusive == Integer.MIN_VALUE) continue;

                int bedTopExclusive = terrainSurfaceY(data, localDataZ, localDataX);
                int firstWaterY = Math.max(minBuildY, bedTopExclusive);
                int lastWaterY = Math.min(maxBuildYExclusive - 1, waterTopExclusive - 1);
                if (firstWaterY > lastWaterY) continue;

                boolean shoreline = isShoreline(data, localDataZ, localDataX);
                for (int y = firstWaterY; y <= lastWaterY; y++) {
                    pos.set(worldX, y, worldZ);
                    BlockState current = chunk.getBlockState(pos);
                    if (current.isAir()) {
                        blockStateSetter.setBlockState(chunk, pos, WATER);
                        worldSurface.update(localChunkX, y, localChunkZ, WATER);
                        if (shoreline || y == lastWaterY) {
                            chunk.markPosForPostprocessing(pos);
                        }
                    }
                }
            }
        }
    }

    /** Version adapter for the ChunkAccess#setBlockState signature. */
    @FunctionalInterface
    public interface BlockStateSetter {
        void setBlockState(ChunkAccess chunk, BlockPos pos, BlockState state);
    }

    private static boolean hasFluvialWater(HeightmapData data, int localZ, int localX) {
        if (data.riverWaterSurface == null) return false;
        if (data.riverWaterSurface[localZ][localX] == HeightmapData.NO_FLUVIAL_WATER) return false;
        return data.riverWater == null || data.riverWater[localZ][localX] > 0;
    }

    private static int waterField(HeightmapData data, int localZ, int localX) {
        if (data.riverWater == null) return 127;
        return data.riverWater[localZ][localX] & 0x7F;
    }

    private static int projectedWaterY(
            HeightmapData data,
            int localZ,
            int localX,
            short waterMetres) {
        int waterY = HeightConverter.convertToMinecraftHeight(waterMetres);
        if (isLake(data, localZ, localX)) {
            waterY -= LAKE_SURFACE_LOWERING_BLOCKS;
        }
        return waterY;
    }

    private static boolean isLake(HeightmapData data, int localZ, int localX) {
        return data.riverWater != null
                && (data.riverWater[localZ][localX] & 0x80) != 0;
    }

    private static boolean isShoreline(HeightmapData data, int localZ, int localX) {
        return !hasFluvialWaterSafe(data, localZ - 1, localX)
                || !hasFluvialWaterSafe(data, localZ + 1, localX)
                || !hasFluvialWaterSafe(data, localZ, localX - 1)
                || !hasFluvialWaterSafe(data, localZ, localX + 1);
    }

    private static boolean hasFluvialWaterSafe(HeightmapData data, int localZ, int localX) {
        return localZ >= 0 && localZ < data.height
                && localX >= 0 && localX < data.width
                && hasFluvialWater(data, localZ, localX);
    }
}
