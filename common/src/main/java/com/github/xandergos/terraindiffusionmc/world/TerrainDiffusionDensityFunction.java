package com.github.xandergos.terraindiffusionmc.world;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.hydrology.FluvialWaterIntegrator;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;
import com.mojang.serialization.MapCodec;
import net.minecraft.util.KeyDispatchDataCodec;
import net.minecraft.world.level.levelgen.DensityFunction;

public class TerrainDiffusionDensityFunction implements DensityFunction {
    private static final ThreadLocal<FillContext> LAST_TILE = ThreadLocal.withInitial(FillContext::new);

    public static final MapCodec<TerrainDiffusionDensityFunction> CODEC =
            MapCodec.unit(TerrainDiffusionDensityFunction::new);
    public static final KeyDispatchDataCodec<TerrainDiffusionDensityFunction> CODEC_HOLDER =
            KeyDispatchDataCodec.of(CODEC);

    @Override
    public double compute(DensityFunction.FunctionContext context) {
        int x = context.blockX();
        int z = context.blockZ();
        FillContext tile = LAST_TILE.get();
        tile.update(x, z);
        HeightmapData data = tile.data;
        if (data == null || data.heightmap == null) return 1.0;

        int localX = clamp(x - tile.blockStartX, data.width);
        int localZ = clamp(z - tile.blockStartZ, data.height);
        return terrainSignedDensity(FluvialWaterIntegrator.terrainSurfaceY(data, localZ, localX), context.blockY());
    }

    private static int clamp(int coordinate, int size) {
        if (coordinate < 0) return 0;
        if (coordinate >= size) return size - 1;
        return coordinate;
    }

    private static double terrainSignedDensity(int targetHeight, int y) {
        return SolidTerrainDensity.sample(targetHeight, y);
    }

    private static final class FillContext {
        int blockStartX;
        int blockStartZ;
        int blockEndX;
        int blockEndZ;
        long cacheEpoch = Long.MIN_VALUE;
        boolean initialized;
        HeightmapData data;

        void update(int x, int z) {
            long currentEpoch = LocalTerrainProvider.cacheEpoch();
            if (!initialized || cacheEpoch != currentEpoch
                    || x < blockStartX || x >= blockEndX
                    || z < blockStartZ || z >= blockEndZ) {
                init(x, z, currentEpoch);
            }
        }

        void init(int x, int z, long currentEpoch) {
            int tileSize = TerrainDiffusionConfig.tileSize();
            int tileShift = TerrainDiffusionConfig.tileShift();
            int tileX = x >> tileShift;
            int tileZ = z >> tileShift;
            blockStartX = tileX << tileShift;
            blockStartZ = tileZ << tileShift;
            blockEndX = blockStartX + tileSize;
            blockEndZ = blockStartZ + tileSize;
            data = LocalTerrainProvider.getInstance()
                    .fetchHeightmap(blockStartZ, blockStartX, blockEndZ, blockEndX);
            cacheEpoch = currentEpoch;
            initialized = true;
        }
    }

    @Override
    public void fillArray(double[] densities, DensityFunction.ContextProvider applier) {
        if (densities.length == 0) return;
        FillContext tile = LAST_TILE.get();
        for (int index = 0; index < densities.length; index++) {
            DensityFunction.FunctionContext position = applier.forIndex(index);
            int x = position.blockX();
            int z = position.blockZ();
            tile.update(x, z);
            HeightmapData data = tile.data;
            if (data == null || data.heightmap == null) {
                densities[index] = 1.0;
                continue;
            }
            int localX = clamp(x - tile.blockStartX, data.width);
            int localZ = clamp(z - tile.blockStartZ, data.height);
            densities[index] = terrainSignedDensity(
                    FluvialWaterIntegrator.terrainSurfaceY(data, localZ, localX), position.blockY());
        }
    }

    @Override
    public DensityFunction mapAll(DensityFunction.Visitor visitor) {
        return visitor.apply(this);
    }

    @Override
    public double minValue() {
        return -1;
    }

    @Override
    public double maxValue() {
        return 1;
    }

    @Override
    public KeyDispatchDataCodec<? extends DensityFunction> codec() {
        return CODEC_HOLDER;
    }
}
