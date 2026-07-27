package com.github.xandergos.terraindiffusionmc.mixin;

import com.github.xandergos.terraindiffusionmc.hydrology.FluvialWaterIntegrator;
import com.github.xandergos.terraindiffusionmc.world.TerrainDiffusionBiomeSource;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;

/** Places canonical river/lake water after NOISE and before the SURFACE generation stage. */
@Mixin(NoiseBasedChunkGenerator.class)
public abstract class NoiseBasedChunkGeneratorMixin {
    @Inject(method = "fillFromNoise", at = @At("RETURN"), cancellable = true)
    private void terrainDiffusion$integrateFluvialWater(
            Executor executor,
            Blender blender,
            RandomState randomState,
            StructureManager structureManager,
            ChunkAccess chunk,
            CallbackInfoReturnable<CompletableFuture<ChunkAccess>> cir) {
        NoiseBasedChunkGenerator generator = (NoiseBasedChunkGenerator) (Object) this;
        if (!(generator.getBiomeSource() instanceof TerrainDiffusionBiomeSource)) {
            return;
        }

        CompletableFuture<ChunkAccess> noiseFuture = cir.getReturnValue();
        cir.setReturnValue(noiseFuture.thenApply(completedChunk ->
                FluvialWaterIntegrator.applyToNoiseChunk(
                        completedChunk,
                        completedChunk.getMinBuildHeight(),
                        completedChunk.getMaxBuildHeight(),
                        (target, pos, state) -> target.setBlockState(pos, state, false)
                )
        ));
    }
}
