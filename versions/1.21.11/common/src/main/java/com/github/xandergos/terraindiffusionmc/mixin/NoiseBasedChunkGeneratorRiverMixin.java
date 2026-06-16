package com.github.xandergos.terraindiffusionmc.mixin;

import com.github.xandergos.terraindiffusionmc.world.TerrainDiffusionBiomeSource;
import com.github.xandergos.terraindiffusionmc.world.TerrainDiffusionRiverPlacer;
import net.minecraft.server.level.WorldGenRegion;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.biome.BiomeManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.RandomState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(NoiseBasedChunkGenerator.class)
public abstract class NoiseBasedChunkGeneratorRiverMixin {
    /**
     * 1.21.11 concrete pre-carver river pass.
     *
     * <p>Do not inject this into ChunkGenerator: the base method is abstract in 1.21.11.
     * NoiseBasedChunkGenerator owns the real bytecode, so HEAD injection is valid here.</p>
     */
    @Inject(method = "applyCarvers", at = @At("HEAD"), require = 1)
    private void terrainDiffusionMc$placeRiverWaterBeforeCarvers(WorldGenRegion level, long seed, RandomState randomState,
                                                                 BiomeManager biomeManager, StructureManager structureManager,
                                                                 ChunkAccess chunk, CallbackInfo ci) {
        placeIfTerrainDiffusion(level, chunk);
    }

    private void placeIfTerrainDiffusion(WorldGenRegion level, ChunkAccess chunk) {
        ChunkGenerator self = (ChunkGenerator) (Object) this;
        if (!(self.getBiomeSource() instanceof TerrainDiffusionBiomeSource)) {
            return;
        }
        TerrainDiffusionRiverPlacer.placeRiverWater(level, chunk);
    }
}
