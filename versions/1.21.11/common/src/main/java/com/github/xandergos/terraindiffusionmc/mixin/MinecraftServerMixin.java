package com.github.xandergos.terraindiffusionmc.mixin;

import com.github.xandergos.terraindiffusionmc.pipeline.SpawnSelector;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceTelemetry;
import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.progress.LevelLoadListener;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.storage.LevelData;
import net.minecraft.world.level.storage.ServerLevelData;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.function.BooleanSupplier;

@Mixin(MinecraftServer.class)
public class MinecraftServerMixin {

    @Unique
    private long terrainDiffusion$tickStartNanos;

    @Inject(method = "tickServer", at = @At("HEAD"), require = 0)
    private void terrainDiffusion$startTickTiming(BooleanSupplier hasTimeLeft, CallbackInfo ci) {
        terrainDiffusion$tickStartNanos = System.nanoTime();
    }

    @Inject(method = "tickServer", at = @At("RETURN"), require = 0)
    private void terrainDiffusion$finishTickTiming(BooleanSupplier hasTimeLeft, CallbackInfo ci) {
        long started = terrainDiffusion$tickStartNanos;
        if (started != 0L) {
            PerformanceTelemetry.recordServerTick(System.nanoTime() - started);
        }
    }

    @Inject(method = "setInitialSpawn", at = @At("HEAD"), cancellable = true)
    private static void overrideWorldSpawn(ServerLevel world, ServerLevelData worldProperties,
                                           boolean bonusChest, boolean debugWorld,
                                           LevelLoadListener loadProgress, CallbackInfo ci) {
        if (!world.dimension().equals(Level.OVERWORLD)) {
            return;
        }

        BlockPos spawnPos = SpawnSelector.findSpawnBlockPos();
        worldProperties.setSpawn(LevelData.RespawnData.of(Level.OVERWORLD, spawnPos, 0f, 0f));
        ci.cancel();
    }
}
