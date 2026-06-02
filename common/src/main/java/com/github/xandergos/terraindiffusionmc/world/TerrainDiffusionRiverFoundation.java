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
import net.minecraft.world.level.block.state.properties.BlockStateProperties;
import net.minecraft.world.level.chunk.ChunkAccess;

/**
 * Gives native rivers a real, biome-appropriate FOUNDATION, contains the water, and stops the channel
 * ever hanging in the air. Runs as a post-generation pass right after the cave surface cleaner (so the
 * aquifer water and the surface blocks already exist) and walks every column the river touches.
 *
 * <p>The river carve is {@code min}'d into the density, so it can only REMOVE terrain. Three artefacts
 * follow, each handled here per column kind:</p>
 * <ul>
 *   <li><b>Wet channel bed</b> — paint a biome-appropriate riverbed substrate (red sand / terracotta in
 *       badlands, sand / sandstone in deserts, clay / moss / tuff / mossy cobble in river caves, gravel
 *       / dirt / clay elsewhere); fill any cave void under the bed (no holes); and drop a solid support
 *       embankment down to the cavity floor so the channel never floats.</li>
 *   <li><b>River-cave rim</b> — the tube's side wall is the surrounding rock, which a pre-existing
 *       vanilla cavern can carve away, letting the water spill out. Rebuild the rim as a solid rock rail
 *       (and support it to the floor) so the cave river is cupped.</li>
 *   <li><b>Surface bank</b> — the bank carve drops below the original heightmap, so the surface system
 *       and the cave cleaner leave the exposed face as bare STONE. Re-skin it with the column's TRUE
 *       biome surface (grass / forest floor / sand / …) — biome-based, not driven by the carved-away
 *       surroundings.</li>
 * </ul>
 *
 * <p>It never overwrites fluids and only touches air / natural-ground cells, so it leaves the open water
 * itself untouched.</p>
 */
public final class TerrainDiffusionRiverFoundation {
    /** Top band thickness (substrate / rim rock / biome skin), in blocks. */
    private static final int SUBSTRATE_DEPTH = 3;
    /** If no solid ground is found within this many blocks below the bed, the bed is treated as holed. */
    private static final int VOID_TRIGGER_DEPTH = 3;
    /** Cap on how far a support embankment is filled down toward a cavity floor, in blocks. */
    private static final int PILLAR_MAX_DROP = 40;
    /** Fraction of lush-cavity ceiling columns that carry a hanging glow-berry vine (sparse -> lit, not a curtain). */
    private static final double GLOWBERRY_CHANCE = 0.16;
    /** Max length (blocks) of a hanging glow-berry cave vine. */
    private static final int GLOWBERRY_MAX_LEN = 6;

    // Column kinds (which band material to lay).
    private static final int BAND_BED = 0;       // underwater riverbed substrate
    private static final int BAND_CAVE_RIM = 1;  // solid rock rail cupping a cave river
    private static final int BAND_LAND_BANK = 2; // biome surface re-skin of a carved bank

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
                int bedY = rc.bedY;
                if (bedY - 1 < minY || bedY > maxY) {
                    continue;
                }
                boolean cave = rc.ceilY != RiverProvider.RiverColumn.OPEN_SKY;
                boolean wet = bedY <= rc.waterSurfaceY; // bed at/below the waterline = underwater channel (incl. edge)
                boolean lush = rc.isLush; // domed source-cavity lake: skin the bed + shore green, not bare rock
                short biome = tile.biomeAt(x, z);

                // Find the top solid block at/just below the bed (water sits above a wet bed; the dry
                // bank/rim surface sits at the bed). If nothing solid is within VOID_TRIGGER_DEPTH a cave
                // holed it -> rebuild from just under the bed.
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
                    bedTop = Math.min(bedY - 1, maxY);
                }

                int kind;
                boolean fillCave;
                if (wet) {
                    kind = BAND_BED;
                    fillCave = cave;
                } else if (cave) {
                    kind = BAND_CAVE_RIM; // dry cave rim -> solid containing rail
                    fillCave = true;
                } else {
                    kind = BAND_LAND_BANK; // dry surface bank -> biome skin
                    fillCave = false;
                }

                paintBand(chunk, mutable, x, z, bedTop, minY, kind, biome, cave, lush);
                support(chunk, mutable, x, z, bedTop - SUBSTRATE_DEPTH, minY, fillCave);
                // Lush source-cavity shore: scatter greenery on the dry top (light now comes from the ceiling).
                if (lush && !wet) {
                    int aboveY = bedTop + 1;
                    if (aboveY > minY && aboveY <= maxY) {
                        mutable.set(x, aboveY, z);
                        if (chunk.getBlockState(mutable).isAir()) {
                            BlockState plant = lushPlant(x, z);
                            if (plant != null) {
                                chunk.setBlockState(mutable, plant, 0);
                            }
                        }
                    }
                }
                // Lush cavity ceiling: hang glow-berry cave vines from the rock dome so the chamber is lit from
                // above (replaces the old floor glowstone). Only in roofed lush caves (the domed source lake).
                if (lush && cave) {
                    hangGlowBerries(chunk, mutable, x, z, rc.ceilY, rc.waterSurfaceY, minY, maxY);
                }
            }
        }
    }

    /** Lay the {@link #SUBSTRATE_DEPTH}-thick top band for a column, choosing material by {@code kind}. */
    private static void paintBand(ChunkAccess chunk, BlockPos.MutableBlockPos mutable,
                                  int x, int z, int bedTop, int minY, int kind, short biome, boolean cave,
                                  boolean lush) {
        for (int k = 0; k < SUBSTRATE_DEPTH; k++) {
            int y = bedTop - k;
            if (y < minY) {
                break;
            }
            mutable.set(x, y, z);
            BlockState st = chunk.getBlockState(mutable);
            if (!(st.isAir() || isSolidGround(st))) {
                continue; // never overwrite a fluid
            }
            BlockState repl;
            if (lush && kind == BAND_BED) {
                repl = lushBed(k, x, z);      // domed-lake bed: moss / clay over mossy rock
            } else if (lush && kind == BAND_CAVE_RIM) {
                repl = lushShore(k, x, z);    // domed-lake shore: a mossy beach, not bare cave rock
            } else {
                repl = switch (kind) {
                    case BAND_CAVE_RIM -> caveRock(x, y, z);
                    case BAND_LAND_BANK -> (k == 0 ? biomeTop(biome) : biomeFiller(biome));
                    default -> substrate(biome, cave, k, x, y, z);
                };
            }
            chunk.setBlockState(mutable, repl, 0);
        }
    }

    /** Fill any void below the band down to the first real ground (or the cap), so nothing floats. */
    private static void support(ChunkAccess chunk, BlockPos.MutableBlockPos mutable,
                                int x, int z, int startY, int minY, boolean cave) {
        int y = startY;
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

    /** True biome SURFACE block for re-skinning a carved bank (driven by biome, not the exposed stone). */
    private static BlockState biomeTop(short biome) {
        return switch (biome) {
            case BiomePalette.DESERT, BiomePalette.BEACH, BiomePalette.SNOWY_BEACH -> Blocks.SAND.defaultBlockState();
            case BiomePalette.BADLANDS, BiomePalette.ERODED_BADLANDS, BiomePalette.WOODED_BADLANDS -> Blocks.RED_SAND.defaultBlockState();
            case BiomePalette.STONY_SHORE, BiomePalette.STONY_PEAKS, BiomePalette.JAGGED_PEAKS,
                 BiomePalette.WINDSWEPT_HILLS -> Blocks.STONE.defaultBlockState();
            case BiomePalette.WINDSWEPT_GRAVELLY_HILLS -> Blocks.GRAVEL.defaultBlockState();
            case BiomePalette.SNOWY_PLAINS, BiomePalette.ICE_SPIKES, BiomePalette.SNOWY_TAIGA,
                 BiomePalette.SNOWY_SLOPES, BiomePalette.FROZEN_PEAKS, BiomePalette.GROVE -> Blocks.SNOW_BLOCK.defaultBlockState();
            case BiomePalette.MUSHROOM_FIELDS -> Blocks.MYCELIUM.defaultBlockState();
            case BiomePalette.OLD_GROWTH_PINE_TAIGA, BiomePalette.OLD_GROWTH_SPRUCE_TAIGA,
                 BiomePalette.TAIGA -> Blocks.PODZOL.defaultBlockState();
            default -> Blocks.GRASS_BLOCK.defaultBlockState();
        };
    }

    /** Under-surface filler matching {@link #biomeTop}. */
    private static BlockState biomeFiller(short biome) {
        return switch (biome) {
            case BiomePalette.DESERT, BiomePalette.BEACH, BiomePalette.SNOWY_BEACH -> Blocks.SANDSTONE.defaultBlockState();
            case BiomePalette.BADLANDS, BiomePalette.ERODED_BADLANDS, BiomePalette.WOODED_BADLANDS -> Blocks.TERRACOTTA.defaultBlockState();
            case BiomePalette.STONY_SHORE, BiomePalette.STONY_PEAKS, BiomePalette.JAGGED_PEAKS,
                 BiomePalette.WINDSWEPT_HILLS, BiomePalette.WINDSWEPT_GRAVELLY_HILLS,
                 BiomePalette.FROZEN_PEAKS, BiomePalette.SNOWY_SLOPES -> Blocks.STONE.defaultBlockState();
            default -> Blocks.DIRT.defaultBlockState();
        };
    }

    /** Mossy cave-wall mix for a river-cave rim/rail so it blends with the cavern (lush-leaning). */
    private static BlockState caveRock(int x, int y, int z) {
        double r = noise(x, z, 0x6363_00 + (y & 0xFF));
        if (r < 0.45) return Blocks.STONE.defaultBlockState();
        if (r < 0.72) return Blocks.TUFF.defaultBlockState();
        if (r < 0.90) return Blocks.MOSSY_COBBLESTONE.defaultBlockState();
        return Blocks.MOSS_BLOCK.defaultBlockState();
    }

    /** Lush LAKE-BED substrate for the domed source cavity: moss / clay up top, mossy / tuff deeper. */
    private static BlockState lushBed(int depth, int x, int z) {
        double r = noise(x, z, 0x1A1A_00 + depth);
        if (depth == 0) {
            if (r < 0.50) return Blocks.MOSS_BLOCK.defaultBlockState();
            if (r < 0.78) return Blocks.CLAY.defaultBlockState();
            return Blocks.GRAVEL.defaultBlockState();
        }
        if (r < 0.45) return Blocks.MOSS_BLOCK.defaultBlockState();
        if (r < 0.72) return Blocks.MOSSY_COBBLESTONE.defaultBlockState();
        if (r < 0.88) return Blocks.CLAY.defaultBlockState();
        return Blocks.TUFF.defaultBlockState();
    }

    /** Lush SHORE skin for the domed source cavity: a mossy / grassy beach (greened, not bare cave rock). */
    private static BlockState lushShore(int depth, int x, int z) {
        double r = noise(x, z, 0x2B2B_00 + depth);
        if (depth == 0) {
            return r < 0.80 ? Blocks.MOSS_BLOCK.defaultBlockState() : Blocks.GRASS_BLOCK.defaultBlockState();
        }
        if (r < 0.55) return Blocks.DIRT.defaultBlockState();
        if (r < 0.80) return Blocks.MOSS_BLOCK.defaultBlockState();
        return Blocks.COARSE_DIRT.defaultBlockState();
    }

    /** Sparse greenery placed on a dry lush shore top (null = leave it bare moss). Light now comes from the
     *  glow-berry cave vines hung from the cavity ceiling -- see {@link #hangGlowBerries}. */
    private static BlockState lushPlant(int x, int z) {
        double r = noise(x, z, 0x3C3C_00);
        if (r < 0.11) return Blocks.FLOWERING_AZALEA.defaultBlockState();
        if (r < 0.24) return Blocks.AZALEA.defaultBlockState();
        if (r < 0.46) return Blocks.MOSS_CARPET.defaultBlockState();
        return null; // bare moss
    }

    /**
     * Hang glow-berry cave vines from a lush cavity's rock ceiling so the chamber is lit from ABOVE (replacing
     * the old floor glowstone). Finds the roof underside (the first air block beneath the rock roof, scanning
     * from inside the roof at {@code ceilY}) and, sparsely, drapes a short vine: body segments
     * ({@code cave_vines_plant}) down to a growing tip ({@code cave_vines}), all bearing BERRIES (which emit
     * light 14). Never overwrites fluid or rock and stays above the water surface.
     */
    private static void hangGlowBerries(ChunkAccess chunk, BlockPos.MutableBlockPos mutable,
                                        int x, int z, int ceilY, int waterSurfaceY, int minY, int maxY) {
        if (noise(x, z, 0x6B5717) >= GLOWBERRY_CHANCE) {
            return; // sparse: only some ceiling columns carry a vine
        }
        // Roof underside = the first AIR block beneath solid rock, scanning down from just inside the roof.
        int top = Math.min(ceilY + 2, maxY);
        int floorLimit = Math.max(minY, waterSurfaceY + 2);
        int anchorY = Integer.MIN_VALUE;
        boolean sawSolid = false;
        for (int y = top; y >= floorLimit; y--) {
            mutable.set(x, y, z);
            BlockState st = chunk.getBlockState(mutable);
            if (isSolidGround(st)) {
                sawSolid = true;
            } else if (sawSolid) {
                if (st.isAir()) {
                    anchorY = y; // first air under the roof: hang from here
                }
                break; // first non-rock under the roof (air -> anchor, fluid -> skip)
            }
        }
        if (anchorY == Integer.MIN_VALUE) {
            return;
        }
        int len = 1 + (int) (noise(x, z, 0x6B5718) * GLOWBERRY_MAX_LEN);
        int hung = 0;
        for (int y = anchorY; y >= floorLimit && hung < len; y--) {
            mutable.set(x, y, z);
            if (!chunk.getBlockState(mutable).isAir()) {
                break; // ran into water / rock / another feature
            }
            boolean tip = (hung == len - 1) || (y - 1 < floorLimit);
            BlockState vine = (tip ? Blocks.CAVE_VINES : Blocks.CAVE_VINES_PLANT).defaultBlockState()
                    .setValue(BlockStateProperties.BERRIES, true);
            chunk.setBlockState(mutable, vine, 0);
            hung++;
        }
    }

    /** Block used to backfill a support embankment beneath the band; blends with cave rock when boring. */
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
