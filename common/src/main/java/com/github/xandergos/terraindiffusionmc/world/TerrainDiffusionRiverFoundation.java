package com.github.xandergos.terraindiffusionmc.world;

import com.github.xandergos.terraindiffusionmc.biome.BiomePalette;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;
import com.github.xandergos.terraindiffusionmc.world.river.RiverProvider;
import com.github.xandergos.terraindiffusionmc.world.river.Rivers;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;

/**
 * Gives native rivers a real, biome-appropriate FOUNDATION and stops them ever hanging in the air.
 *
 * <p>The river carve is {@code min}'d into the density, so it can only remove terrain — where a vanilla
 * cave happens to undercut a river bed it punches a hole, and where the coarse routing runs a channel
 * across a large cavity the carved tube floats. This post-generation pass (run right after the cave
 * surface cleaner, so water and surface blocks already exist) walks every column of the chunk and, for
 * the WET part of a river channel:</p>
 * <ol>
 *   <li><b>Paints the bed</b> with a biome-appropriate substrate — red sand / terracotta in badlands,
 *       sand / sandstone in deserts, clay / moss / tuff / mossy cobble in river caves, gravel / dirt /
 *       clay elsewhere — so the channel floor reads as ground, not generic stone.</li>
 *   <li><b>Fills any void directly under the bed</b> (a cave mouth the channel crossed) so the water
 *       always has a floor — no holes, and the "guard rail" has something to sit on when terrain dips.</li>
 *   <li><b>Drops a solid support embankment</b> down to the first real ground wherever the bed is
 *       suspended over a cavity, so a cave river sits in carved rock instead of a floating half-tube.</li>
 * </ol>
 *
 * <p>It never overwrites fluids and only touches air / natural-ground cells at or below the bed, so it
 * leaves the open water, the banks, and the surface rules' work untouched.</p>
 */
public final class TerrainDiffusionRiverFoundation {
    /** Biome substrate band thickness at the bed top, in blocks. */
    private static final int SUBSTRATE_DEPTH = 3;
    /** If no solid ground is found within this many blocks below the bed, the bed is treated as holed. */
    private static final int VOID_TRIGGER_DEPTH = 3;
    /** Cap on how far a support embankment is filled down toward a cavity floor, in blocks. */
    private static final int PILLAR_MAX_DROP = 40;

    private TerrainDiffusionRiverFoundation() {}

    public static void apply(ChunkAccess chunk) {
        if (!WorldScaleManager.isRiversEnabled()) {
            return;
        }
        ChunkPos pos = chunk.getPos();
        int minX = pos.getMinBlockX();
        int minZ = pos.getMinBlockZ();
        int minY = chunk.getMinY();
        int maxY = minY + chunk.getHeight() - 1;

        BlockPos.MutableBlockPos mutable = new BlockPos.MutableBlockPos();
        BiomeTile tile = new BiomeTile();

        for (int localZ = 0; localZ < 16; localZ++) {
            int z = minZ + localZ;
            for (int localX = 0; localX < 16; localX++) {
                int x = minX + localX;

                RiverProvider.RiverColumn rc = Rivers.provider().sample(x, z);
                if (rc == null) {
                    continue;
                }
                // Only the WET channel gets a foundation; dry banks / dry cave rims are left to the
                // ordinary surface so we don't recolour or re-cut undisturbed land.
                if (rc.bedY >= rc.waterSurfaceY) {
                    continue;
                }
                int bedY = rc.bedY;
                if (bedY - 1 < minY || bedY - 1 > maxY) {
                    continue;
                }
                boolean cave = rc.ceilY != RiverProvider.RiverColumn.OPEN_SKY;
                short biome = tile.biomeAt(x, z);

                // 1. Find the existing solid bed top just below the channel (water sits above it). If
                //    nothing solid is within VOID_TRIGGER_DEPTH, a cave holed the bed — rebuild it.
                int bedTop = Integer.MIN_VALUE;
                int searchLow = Math.max(minY, bedY - VOID_TRIGGER_DEPTH);
                for (int y = Math.min(bedY, maxY); y >= searchLow; y--) {
                    mutable.set(x, y, z);
                    if (isSolidGround(chunk.getBlockState(mutable))) {
                        bedTop = y;
                        break;
                    }
                }
                if (bedTop == Integer.MIN_VALUE) {
                    bedTop = Math.min(bedY - 1, maxY); // build a fresh floor just under the channel
                }

                // 2. Paint biome substrate down from the bed top (filling air repairs a holed bed).
                for (int k = 0; k < SUBSTRATE_DEPTH; k++) {
                    int y = bedTop - k;
                    if (y < minY) {
                        break;
                    }
                    mutable.set(x, y, z);
                    BlockState st = chunk.getBlockState(mutable);
                    if (st.isAir() || isSolidGround(st)) {
                        chunk.setBlockState(mutable, substrate(biome, cave, k, x, y, z), 0);
                    }
                }

                // 3. Support embankment: below the substrate band, fill any void down to the first real
                //    ground (or the cap) so the channel can never float over a cavity.
                int y = bedTop - SUBSTRATE_DEPTH;
                int dropped = 0;
                while (y >= minY && dropped < PILLAR_MAX_DROP) {
                    mutable.set(x, y, z);
                    BlockState st = chunk.getBlockState(mutable);
                    if (isSolidGround(st)) {
                        break; // reached real ground -> supported
                    }
                    if (!st.isAir()) {
                        break; // fluid / other -> stop, never punch through water
                    }
                    chunk.setBlockState(mutable, deepFill(cave, y, x, z), 0);
                    dropped++;
                    y--;
                }
            }
        }
    }

    /** Natural terrain/substrate (anything solid that isn't a fluid). Features aren't placed yet here. */
    private static boolean isSolidGround(BlockState st) {
        return !st.isAir() && st.getFluidState().isEmpty();
    }

    /** Biome-appropriate riverbed substrate for the band cell at {@code depth} blocks below the bed top. */
    private static BlockState substrate(short biome, boolean cave, int depth, int x, int y, int z) {
        double r = noise(x, z, 0x5151_00 + depth);
        if (cave) {
            // River-cave chamber bed: a lush-leaning mix (clay/moss up top, tuff/mossy cobble deeper).
            if (depth == 0) {
                if (r < 0.40) return Blocks.CLAY.defaultBlockState();
                if (r < 0.65) return Blocks.MOSS_BLOCK.defaultBlockState();
                if (r < 0.85) return Blocks.GRAVEL.defaultBlockState();
                return Blocks.MOSSY_COBBLESTONE.defaultBlockState();
            }
            if (r < 0.45) return Blocks.TUFF.defaultBlockState();
            if (r < 0.70) return Blocks.MOSSY_COBBLESTONE.defaultBlockState();
            if (r < 0.85) return Blocks.CLAY.defaultBlockState();
            return Blocks.GRAVEL.defaultBlockState();
        }
        switch (biome) {
            case BiomePalette.BADLANDS, BiomePalette.ERODED_BADLANDS, BiomePalette.WOODED_BADLANDS:
                if (depth == 0) return r < 0.6 ? Blocks.RED_SAND.defaultBlockState() : Blocks.TERRACOTTA.defaultBlockState();
                if (r < 0.40) return Blocks.TERRACOTTA.defaultBlockState();
                if (r < 0.70) return Blocks.RED_SANDSTONE.defaultBlockState();
                if (r < 0.85) return Blocks.ORANGE_TERRACOTTA.defaultBlockState();
                return Blocks.RED_SAND.defaultBlockState();
            case BiomePalette.DESERT, BiomePalette.BEACH, BiomePalette.SNOWY_BEACH:
                if (depth == 0) return r < 0.7 ? Blocks.SAND.defaultBlockState() : Blocks.SANDSTONE.defaultBlockState();
                return r < 0.5 ? Blocks.SANDSTONE.defaultBlockState() : Blocks.SAND.defaultBlockState();
            case BiomePalette.WINDSWEPT_HILLS, BiomePalette.WINDSWEPT_GRAVELLY_HILLS, BiomePalette.WINDSWEPT_FOREST,
                 BiomePalette.STONY_SHORE, BiomePalette.STONY_PEAKS, BiomePalette.JAGGED_PEAKS,
                 BiomePalette.FROZEN_PEAKS, BiomePalette.SNOWY_SLOPES, BiomePalette.GROVE:
                if (depth == 0) return r < 0.7 ? Blocks.GRAVEL.defaultBlockState() : Blocks.COBBLESTONE.defaultBlockState();
                return r < 0.5 ? Blocks.STONE.defaultBlockState() : Blocks.GRAVEL.defaultBlockState();
            default:
                // Generic natural riverbed: gravel/sand on top, dirt/clay underneath.
                if (depth == 0) {
                    if (r < 0.55) return Blocks.GRAVEL.defaultBlockState();
                    if (r < 0.80) return Blocks.SAND.defaultBlockState();
                    return Blocks.DIRT.defaultBlockState();
                }
                if (r < 0.40) return Blocks.DIRT.defaultBlockState();
                if (r < 0.65) return Blocks.CLAY.defaultBlockState();
                if (r < 0.85) return Blocks.GRAVEL.defaultBlockState();
                return Blocks.COARSE_DIRT.defaultBlockState();
        }
    }

    /** Block used to backfill a support embankment beneath the bed; blends with cave rock when boring. */
    private static BlockState deepFill(boolean cave, int y, int x, int z) {
        if (y <= 0) {
            return Blocks.DEEPSLATE.defaultBlockState();
        }
        if (cave) {
            double r = noise(x, z, 0x7E7E_00 + (y & 0xFF));
            if (r < 0.60) return Blocks.STONE.defaultBlockState();
            if (r < 0.85) return Blocks.TUFF.defaultBlockState();
            return Blocks.COBBLESTONE.defaultBlockState();
        }
        return Blocks.STONE.defaultBlockState();
    }

    /** Deterministic value in [0, 1) from a column + salt (same hash family as the cave cleaner). */
    private static double noise(int x, int z, int salt) {
        long h = salt & 0xFFFFFFFFL;
        h ^= (long) x * 0x9E3779B185EBCA87L;
        h = Long.rotateLeft(h, 17);
        h ^= (long) z * 0xC2B2AE3D27D4EB4FL;
        h ^= h >>> 33;
        h *= 0xFF51AFD7ED558CCDL;
        h ^= h >>> 33;
        return ((h >>> 40) & 0xFFFFFFL) / (double) 0x1000000L;
    }

    /** One-entry tile cache for the per-column biome id (mirrors the fluid picker / surface cleaner). */
    private static final class BiomeTile {
        private int blockStartX = Integer.MIN_VALUE;
        private int blockStartZ = Integer.MIN_VALUE;
        private int blockEndX = Integer.MIN_VALUE;
        private int blockEndZ = Integer.MIN_VALUE;
        private HeightmapData data;

        short biomeAt(int x, int z) {
            if (data == null || x < blockStartX || x >= blockEndX || z < blockStartZ || z >= blockEndZ) {
                init(x, z);
            }
            if (data == null || data.biomeIds == null || data.width <= 0 || data.height <= 0) {
                return BiomePalette.DEFAULT;
            }
            int localX = Math.max(0, Math.min(data.width - 1, x - blockStartX));
            int localZ = Math.max(0, Math.min(data.height - 1, z - blockStartZ));
            if (localZ >= data.biomeIds.length || localX >= data.biomeIds[localZ].length) {
                return BiomePalette.DEFAULT;
            }
            return data.biomeIds[localZ][localX];
        }

        private void init(int x, int z) {
            int tileSize = TerrainDiffusionConfig.tileSize();
            int tileShift = Integer.numberOfTrailingZeros(tileSize);
            int tileX = x >> tileShift;
            int tileZ = z >> tileShift;
            this.blockStartX = tileX << tileShift;
            this.blockStartZ = tileZ << tileShift;
            this.blockEndX = blockStartX + tileSize;
            this.blockEndZ = blockStartZ + tileSize;
            this.data = LocalTerrainProvider.getInstance()
                    .fetchHeightmap(blockStartZ, blockStartX, blockEndZ, blockEndX);
        }
    }
}
