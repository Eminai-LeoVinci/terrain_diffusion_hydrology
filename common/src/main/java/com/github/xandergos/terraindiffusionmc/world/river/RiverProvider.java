package com.github.xandergos.terraindiffusionmc.world.river;

/**
 * Supplies per-column river geometry to the carving density function and the fluid picker.
 *
 * <p>Implementations decide how the underlying river network is sourced — e.g. from a cached,
 * coarse sampling of Terrain Diffusion's heightmap. Keeping this behind an interface lets the
 * carving + hydrology integration be written and compiled independently of that decision; the
 * default {@link Rivers#provider() provider} yields no rivers.</p>
 */
public interface RiverProvider {
    /**
     * @return river geometry at this column, or {@code null} if the column is not inside a river
     *         channel (or the network is unavailable here).
     */
    RiverColumn sample(int blockX, int blockZ);

    /** Per-column river geometry, in Minecraft block-Y units. */
    final class RiverColumn {
        /** Block Y the river water fills up to. */
        public final int waterSurfaceY;
        /** Block Y of the carved channel floor (always &lt; {@link #waterSurfaceY}). */
        public final int bedY;

        public RiverColumn(int waterSurfaceY, int bedY) {
            this.waterSurfaceY = waterSurfaceY;
            this.bedY = bedY;
        }
    }
}
