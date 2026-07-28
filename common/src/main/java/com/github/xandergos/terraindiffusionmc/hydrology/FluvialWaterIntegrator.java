package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeCatalog;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;
import com.github.xandergos.terraindiffusionmc.world.HeightConverter;
import net.minecraft.core.BlockPos;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.Heightmap;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Integrates canonical fluvial data into Minecraft's finished surface terrain.
 *
 * <p>The native hydrology grid supplies drainage topology and stable water levels. The detailed terrain provider
 * carves the actual block-space cross-section, then this class replaces only natural terrain in those columns. It is
 * deliberately invoked after surface rules and before carvers/features: grass cannot survive below the waterline,
 * frozen surfaces are continuous, and later biome decoration sees the completed river or lake.</p>
 */
public final class FluvialWaterIntegrator {
    private static final Logger LOG = LoggerFactory.getLogger(FluvialWaterIntegrator.class);
    private static final BlockState WATER = Blocks.WATER.defaultBlockState();
    /** Weak projected fringes shape the bank but must not force a full block of water. */
    private static final int MIN_FORCED_WATER_FIELD = 14;
    private static final int LAKE_SURFACE_LOWERING_BLOCKS = 0;

    private FluvialWaterIntegrator() {
    }

    /** Resolve the first block above the generated river/lake bed for one column. */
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
     * Complete river/lake columns after surface rules and before carvers and biome features.
     *
     * <p>Only air, fluids, plants and natural terrain are replaced. This keeps non-terrain blocks intact while still
     * removing grass, dirt shelves and one-block obstructions from the navigable channel.</p>
     */
    public static void applyAfterSurface(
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
    }

    /** Kept for binary/source compatibility with older version adapters. */
    @Deprecated
    public static ChunkAccess applyToNoiseChunk(
            ChunkAccess chunk,
            int minBuildY,
            int maxBuildYExclusive,
            BlockStateSetter blockStateSetter
    ) {
        applyAfterSurface(chunk, minBuildY, maxBuildYExclusive, blockStateSetter);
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
        Heightmap oceanFloor = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.OCEAN_FLOOR_WG);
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

                short biomeIndex = biomeIndex(data, localDataZ, localDataX);
                boolean frozen = biomeIndex == TerrainBiomeCatalog.FROZEN_RIVER;
                boolean lake = isLake(data, localDataZ, localDataX);
                boolean shoreline = isShoreline(data, localDataZ, localDataX);

                // Surface rules may have put grass/dirt directly below the projected water. Replace the top part of the
                // bed with stable fluvial material, but never overwrite a non-natural structure block.
                int bedY = firstWaterY - 1;
                BlockState bedState = riverbedState(worldX, worldZ, biomeIndex, lake);
                for (int depth = 0; depth < 3; depth++) {
                    int y = bedY - depth;
                    if (y < minBuildY || y >= maxBuildYExclusive) continue;
                    pos.set(worldX, y, worldZ);
                    BlockState current = chunk.getBlockState(pos);
                    if (!isReplaceableRiverbed(current)) break;
                    blockStateSetter.setBlockState(chunk, pos, bedState);
                    oceanFloor.update(localChunkX, y, localChunkZ, bedState);
                    worldSurface.update(localChunkX, y, localChunkZ, bedState);
                }

                for (int y = firstWaterY; y <= lastWaterY; y++) {
                    pos.set(worldX, y, worldZ);
                    BlockState current = chunk.getBlockState(pos);
                    if (!isReplaceableByWater(current)) continue;

                    BlockState state = frozen && y == lastWaterY
                            ? frozenSurfaceState(worldX, y, worldZ)
                            : WATER;
                    blockStateSetter.setBlockState(chunk, pos, state);
                    worldSurface.update(localChunkX, y, localChunkZ, state);
                    oceanFloor.update(localChunkX, y, localChunkZ, state);
                    if (y == lastWaterY || shoreline) {
                        chunk.markPosForPostprocessing(pos);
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

    private static short biomeIndex(HeightmapData data, int localZ, int localX) {
        if (data.biomeIndexes == null) return TerrainBiomeCatalog.RIVER;
        return data.biomeIndexes[localZ][localX];
    }

    private static BlockState riverbedState(int worldX, int worldZ, short biomeIndex, boolean lake) {
        if (biomeIndex == TerrainBiomeCatalog.DESERT) {
            return Blocks.SAND.defaultBlockState();
        }
        if (biomeIndex == TerrainBiomeCatalog.BADLANDS
                || biomeIndex == TerrainBiomeCatalog.ERODED_BADLANDS
                || biomeIndex == TerrainBiomeCatalog.WOODED_BADLANDS) {
            return Blocks.RED_SAND.defaultBlockState();
        }

        int variation = Math.floorMod(coordinateHash(worldX, 0, worldZ), 16);
        if (lake) {
            return variation < 6 ? Blocks.CLAY.defaultBlockState() : Blocks.GRAVEL.defaultBlockState();
        }
        if (variation < 10) return Blocks.GRAVEL.defaultBlockState();
        if (variation < 14) return Blocks.SAND.defaultBlockState();
        return Blocks.CLAY.defaultBlockState();
    }

    private static BlockState frozenSurfaceState(int worldX, int y, int worldZ) {
        int variation = Math.floorMod(coordinateHash(worldX, y, worldZ), 100);
        if (variation < 5) return Blocks.BLUE_ICE.defaultBlockState();
        if (variation < 26) return Blocks.PACKED_ICE.defaultBlockState();
        return Blocks.ICE.defaultBlockState();
    }

    private static boolean isReplaceableByWater(BlockState state) {
        return state.isAir()
                || state.getFluidState().is(FluidTags.WATER)
                || isNaturalTerrain(state)
                || state.is(Blocks.SNOW)
                || state.is(Blocks.ICE)
                || state.is(Blocks.PACKED_ICE)
                || state.is(Blocks.BLUE_ICE)
                || state.is(Blocks.SEAGRASS)
                || state.is(Blocks.TALL_SEAGRASS)
                || state.is(Blocks.KELP)
                || state.is(Blocks.KELP_PLANT);
    }

    private static boolean isReplaceableRiverbed(BlockState state) {
        return isNaturalTerrain(state)
                || state.is(Blocks.GRASS_BLOCK)
                || state.is(Blocks.MYCELIUM)
                || state.is(Blocks.PODZOL)
                || state.is(Blocks.MOSS_BLOCK);
    }

    private static boolean isNaturalTerrain(BlockState state) {
        return state.is(BlockTags.DIRT)
                || state.is(BlockTags.BASE_STONE_OVERWORLD)
                || state.is(BlockTags.TERRACOTTA)
                || state.is(Blocks.GRASS_BLOCK)
                || state.is(Blocks.MYCELIUM)
                || state.is(Blocks.PODZOL)
                || state.is(Blocks.MOSS_BLOCK)
                || state.is(Blocks.MUD)
                || state.is(Blocks.PACKED_MUD)
                || state.is(Blocks.CLAY)
                || state.is(Blocks.GRAVEL)
                || state.is(Blocks.SAND)
                || state.is(Blocks.RED_SAND)
                || state.is(Blocks.SANDSTONE)
                || state.is(Blocks.RED_SANDSTONE)
                || state.is(Blocks.SNOW_BLOCK);
    }

    private static int coordinateHash(int x, int y, int z) {
        int hash = x * 0x1f1f1f1f ^ z * 0x5f356495 ^ y * 0x6c8e9cf5;
        hash ^= hash >>> 16;
        hash *= 0x7feb352d;
        hash ^= hash >>> 15;
        hash *= 0x846ca68b;
        return hash ^ (hash >>> 16);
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

    private static int projectedWaterY(HeightmapData data, int localZ, int localX, short waterMetres) {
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
