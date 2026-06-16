package com.github.xandergos.terraindiffusionmc.mixin;

import com.github.xandergos.terraindiffusionmc.world.TerrainDiffusionBiomeSource;
import com.github.xandergos.terraindiffusionmc.world.TerrainDiffusionRiverPlacer;
import net.minecraft.world.level.WorldGenLevel;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkGenerator;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(ChunkGenerator.class)
public abstract class ChunkGeneratorRiverMixin {
    /**
     * Final safety pass before biome decoration.  This is intentionally the only injection
     * kept on ChunkGenerator itself: applyCarvers is abstract on this class in 1.21.x, so
     * injecting there crashes Mixin during bootstrap.
     */
    @Inject(method = "applyBiomeDecoration", at = @At("HEAD"), require = 1)
    private void terrainDiffusionMc$placeRiverWaterBeforeDecoration(WorldGenLevel level, ChunkAccess chunk,
                                                                    StructureManager structureManager, CallbackInfo ci) {
        placeIfTerrainDiffusion(level, chunk);
    }

    private void placeIfTerrainDiffusion(WorldGenLevel level, ChunkAccess chunk) {
        ChunkGenerator self = (ChunkGenerator) (Object) this;
        if (!(self.getBiomeSource() instanceof TerrainDiffusionBiomeSource)) {
            return;
        }
        TerrainDiffusionRiverPlacer.placeRiverWater(level, chunk);
    }
}
