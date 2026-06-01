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
        /** Sentinel {@link #ceilY}: open channel -- the carve opens the column all the way to the surface. */
        public static final int OPEN_SKY = Integer.MAX_VALUE;

        /** Block Y the river water fills up to. */
        public final int waterSurfaceY;
        /** Block Y of the carved channel floor (always &lt; {@link #waterSurfaceY} in the wet channel). */
        public final int bedY;
        /**
         * Block Y of the channel CEILING. {@link #OPEN_SKY} for an ordinary open river (carve opens to
         * the surface). Finite for a river CAVE boring through a mountain: the carve stops here and
         * leaves the rock above intact as a roof, so the river runs through a tunnel, not a canyon.
         */
        public final int ceilY;
        /**
         * True iff this column belongs to a CAVE river (the high-mountain gradient-dive network); false
         * for an ordinary surface river. Deliberately independent of {@link #ceilY}: a cave river is
         * roofed ({@code ceilY} finite) where it runs under high terrain but OPEN
         * ({@code ceilY == OPEN_SKY}) where its dive has daylighted, so the two cannot be told apart by
         * {@code ceilY} alone. The carve ignores this flag (it reads only the three Y values); it exists
         * so the explorer overlay can tint the whole cave network a distinct colour. Defaults false.
         */
        public final boolean isCave;
        /**
         * True iff this column is part of a LUSH cave feature (currently the domed source-cavity lake), so the
         * post-gen foundation pass skins its bed + shore green (moss / azalea) instead of bare cave rock. The
         * carve and the explorer overlay ignore it; it only steers the skinning. Defaults false.
         */
        public final boolean isLush;

        public RiverColumn(int waterSurfaceY, int bedY) {
            this(waterSurfaceY, bedY, OPEN_SKY, false, false);
        }

        public RiverColumn(int waterSurfaceY, int bedY, int ceilY) {
            this(waterSurfaceY, bedY, ceilY, false, false);
        }

        public RiverColumn(int waterSurfaceY, int bedY, int ceilY, boolean isCave) {
            this(waterSurfaceY, bedY, ceilY, isCave, false);
        }

        public RiverColumn(int waterSurfaceY, int bedY, int ceilY, boolean isCave, boolean isLush) {
            this.waterSurfaceY = waterSurfaceY;
            this.bedY = bedY;
            this.ceilY = ceilY;
            this.isCave = isCave;
            this.isLush = isLush;
        }
    }
}
