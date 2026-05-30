package com.github.xandergos.terraindiffusionmc.mixin;

import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import com.github.xandergos.terraindiffusionmc.world.river.RiverProvider;
import com.github.xandergos.terraindiffusionmc.world.river.Rivers;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.chunk.CarvingMask;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.carver.CanyonWorldCarver;
import net.minecraft.world.level.levelgen.carver.CarvingContext;
import net.minecraft.world.level.levelgen.carver.ConfiguredWorldCarver;
import net.minecraft.world.level.levelgen.carver.WorldCarver;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.function.Function;

/**
 * Gives Terrain Diffusion rivers priority over vanilla ravines.
 *
 * <p>Rivers carve via a density function (before carvers run); the canyon carver runs afterwards and
 * knows nothing about rivers, so a ravine can hollow out the ground beneath a river channel and
 * leave the water floating over the void. This mixin skips the canyon carver for any chunk a river
 * runs through, so the ground under a river stays solid and the ravine simply doesn't generate
 * where a river already is.</p>
 *
 * <p>Only the canyon carver is affected — cave carvers run normally. Only active when the Rivers
 * toggle is on: the river provider is installed on every overworld load (for the explorer overlay)
 * even when rivers are off, so this mirrors {@link WorldScaleManager#isRiversEnabled()} exactly as
 * {@code RiverCarvingDensityFunction} does, to avoid suppressing ravines in a rivers-off world.</p>
 */
@Mixin(ConfiguredWorldCarver.class)
public abstract class ConfiguredWorldCarverMixin {
    @Shadow
    public abstract WorldCarver<?> worldCarver();

    @Inject(method = "carve", at = @At("HEAD"), cancellable = true)
    private void terrainDiffusion$riverPriorityOverRavines(CarvingContext context,
                                                           ChunkAccess chunk,
                                                           Function<BlockPos, Holder<Biome>> biomeAccessor,
                                                           RandomSource random,
                                                           Aquifer aquifer,
                                                           ChunkPos chunkPos,
                                                           CarvingMask carvingMask,
                                                           CallbackInfoReturnable<Boolean> cir) {
        if (!WorldScaleManager.isRiversEnabled()) {
            return;
        }
        if (!(this.worldCarver() instanceof CanyonWorldCarver)) {
            return;
        }
        RiverProvider provider = Rivers.provider();
        if (provider == null) {
            return;
        }
        // Probe the chunk being carved on a 5-block grid (covers both edges; catches any channel
        // >= ~5 wide). A river anywhere in this chunk drops the ravine for the whole chunk.
        int baseX = chunk.getPos().getMinBlockX();
        int baseZ = chunk.getPos().getMinBlockZ();
        for (int dz = 0; dz <= 15; dz += 5) {
            for (int dx = 0; dx <= 15; dx += 5) {
                if (provider.sample(baseX + dx, baseZ + dz) != null) {
                    cir.setReturnValue(false);
                    return;
                }
            }
        }
    }
}
