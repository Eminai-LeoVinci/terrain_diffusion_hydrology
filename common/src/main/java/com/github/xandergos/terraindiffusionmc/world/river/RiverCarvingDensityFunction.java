package com.github.xandergos.terraindiffusionmc.world.river;

import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import com.mojang.serialization.MapCodec;
import net.minecraft.util.KeyDispatchDataCodec;
import net.minecraft.world.level.levelgen.DensityFunction;

/**
 * Density function ("terrain-diffusion-mc:river") that carves river channels into the terrain.
 *
 * <p>It is {@code min}'d into the final density (see
 * {@code terrain_diffusion_caves_rivers.json}). Inside a river column it returns
 * {@code (bedY - y) / scale}, which crosses zero at the channel bed — so {@code min} lowers the
 * surface down to the bed there. Outside any channel, or when the Rivers toggle is off, it returns
 * a large no-carve value that {@code min} ignores, leaving terrain and caves untouched.</p>
 */
public final class RiverCarvingDensityFunction implements DensityFunction {
    public static final RiverCarvingDensityFunction INSTANCE = new RiverCarvingDensityFunction();
    public static final MapCodec<RiverCarvingDensityFunction> CODEC = MapCodec.unit(INSTANCE);
    public static final KeyDispatchDataCodec<RiverCarvingDensityFunction> CODEC_HOLDER = KeyDispatchDataCodec.of(CODEC);

    private static final double GRADIENT_SCALE = 32.0;
    /** Returned where no carving applies; comfortably above any caves-density value so min() ignores it. */
    private static final double NO_CARVE = 64.0;
    private static final double MIN_VALUE = -4.0;

    private RiverCarvingDensityFunction() {}

    @Override
    public double compute(DensityFunction.FunctionContext ctx) {
        return carve(ctx.blockX(), ctx.blockY(), ctx.blockZ());
    }

    private static double carve(int x, int y, int z) {
        if (!WorldScaleManager.isRiversEnabled()) {
            return NO_CARVE;
        }
        RiverProvider.RiverColumn rc = Rivers.provider().sample(x, z);
        if (rc == null) {
            return NO_CARVE;
        }
        // River CAVE roof: above the channel ceiling keep the terrain solid (the mountain the river
        // bores through), so the river runs through a tunnel rather than an open canyon. Open rivers
        // use ceilY == OPEN_SKY (Integer.MAX_VALUE), so this never triggers and carving is unchanged.
        if (y > rc.ceilY) {
            return NO_CARVE;
        }
        // (bedY - y)/scale: > 0 below the bed (solid), < 0 above it (carved to air up to the ceiling).
        double d = (rc.bedY - y) / GRADIENT_SCALE;
        if (d < MIN_VALUE) return MIN_VALUE;
        if (d > NO_CARVE) return NO_CARVE;
        return d;
    }

    @Override
    public void fillArray(double[] densities, DensityFunction.ContextProvider applier) {
        for (int i = 0; i < densities.length; i++) {
            DensityFunction.FunctionContext c = applier.forIndex(i);
            densities[i] = carve(c.blockX(), c.blockY(), c.blockZ());
        }
    }

    @Override
    public DensityFunction mapAll(DensityFunction.Visitor visitor) {
        return visitor.apply(this);
    }

    @Override
    public double minValue() {
        return MIN_VALUE;
    }

    @Override
    public double maxValue() {
        return NO_CARVE;
    }

    @Override
    public KeyDispatchDataCodec<? extends DensityFunction> codec() {
        return CODEC_HOLDER;
    }
}
