package com.github.xandergos.terraindiffusionmc.mixin;

import com.github.xandergos.terraindiffusionmc.world.TerrainDiffusionBiomeSource;
import com.github.xandergos.terraindiffusionmc.world.TerrainSurfaceClimate;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.WorldGenRegion;
import net.minecraft.world.level.LevelReader;
import net.minecraft.world.level.biome.Biome;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(Biome.class)
public abstract class BiomeMixin {

    @Shadow
    public abstract float getBaseTemperature();

    @Inject(
            method = "shouldFreeze(Lnet/minecraft/world/level/LevelReader;Lnet/minecraft/core/BlockPos;Z)Z",
            at = @At("HEAD"),
            cancellable = true)
    private void terrainDiffusion$preventScaledAltitudeIce(
            LevelReader level,
            BlockPos pos,
            boolean waterCheck,
            CallbackInfoReturnable<Boolean> cir) {
        if (terrainDiffusion$isTerrainWorld(level) && !TerrainSurfaceClimate.isColdBiome(this.getBaseTemperature())) {
            cir.setReturnValue(false);
        }
    }

    @Inject(
            method = "shouldSnow(Lnet/minecraft/world/level/LevelReader;Lnet/minecraft/core/BlockPos;)Z",
            at = @At("HEAD"),
            cancellable = true)
    private void terrainDiffusion$preventScaledAltitudeSnow(
            LevelReader level,
            BlockPos pos,
            CallbackInfoReturnable<Boolean> cir) {
        if (terrainDiffusion$isTerrainWorld(level) && !TerrainSurfaceClimate.isColdBiome(this.getBaseTemperature())) {
            cir.setReturnValue(false);
        }
    }

    private static boolean terrainDiffusion$isTerrainWorld(LevelReader level) {
        ServerLevel serverLevel;
        if (level instanceof ServerLevel direct) {
            serverLevel = direct;
        } else if (level instanceof WorldGenRegion region) {
            serverLevel = region.getLevel();
        } else {
            return false;
        }
        return serverLevel.getChunkSource().getGenerator().getBiomeSource()
                instanceof TerrainDiffusionBiomeSource;
    }

}
