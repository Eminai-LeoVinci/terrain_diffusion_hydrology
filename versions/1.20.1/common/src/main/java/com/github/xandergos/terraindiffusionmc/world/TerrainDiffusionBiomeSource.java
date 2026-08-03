package com.github.xandergos.terraindiffusionmc.world;

import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeCatalog;
import com.github.xandergos.terraindiffusionmc.biome.TerrainBiomeProfile;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;
import com.mojang.datafixers.util.Pair;
import com.mojang.serialization.Codec;
import com.mojang.serialization.MapCodec;
import com.mojang.serialization.codecs.RecordCodecBuilder;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderGetter;
import net.minecraft.core.QuartPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.resources.RegistryOps;
import net.minecraft.resources.ResourceKey;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.LevelReader;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.biome.Climate;

import java.util.Arrays;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Predicate;
import java.util.stream.Stream;

public class TerrainDiffusionBiomeSource extends BiomeSource {
    public static final MapCodec<TerrainDiffusionBiomeSource> CODEC = RecordCodecBuilder.mapCodec((instance) ->
            instance.group(
                    RegistryOps.retrieveGetter(Registries.BIOME)
            ).apply(instance, instance.stable(TerrainDiffusionBiomeSource::new)));

    private final HolderGetter<Biome> biomeLookup;
    private final ThreadLocal<TileContext> lastTile = ThreadLocal.withInitial(TileContext::new);
    private volatile Holder<Biome>[] biomeIndexMap;

    public TerrainDiffusionBiomeSource(HolderGetter<Biome> biomeLookup) {
        this.biomeLookup = biomeLookup;
    }

    @Override
    protected Codec<? extends BiomeSource> codec() {
        return CODEC.codec();
    }

    @SuppressWarnings("unchecked")
    private void requireBiomeIndexMap() {
        if (biomeIndexMap != null) return;
        synchronized (this) {
            if (biomeIndexMap != null) return;
            int maximumIndex = TerrainBiomeCatalog.all().stream()
                    .mapToInt(profile -> profile.index() & 0xFFFF)
                    .max().orElse(TerrainBiomeCatalog.PLAINS);
            Holder<Biome>[] resolved = (Holder<Biome>[]) new Holder<?>[maximumIndex + 1];
            for (TerrainBiomeProfile profile : TerrainBiomeCatalog.all()) {
                resolved[profile.index() & 0xFFFF] = resolveBiome(profile);
            }
            biomeIndexMap = resolved;
        }
    }

    private Holder<Biome> resolveBiome(TerrainBiomeProfile profile) {
        Holder<Biome> primary = resolveBiomeKey(profile.key());
        if (primary != null) return primary;

        Holder<Biome> fallback = resolveBiomeKey(profile.fallbackKey());
        if (fallback != null) return fallback;

        return this.biomeLookup.getOrThrow(Biomes.PLAINS);
    }

    private Holder<Biome> resolveBiomeKey(String key) {
        Optional<Holder.Reference<Biome>> holder = this.biomeLookup.get(biomeResourceKey(key));
        return holder.<Holder<Biome>>map(h -> h).orElse(null);
    }

    private static ResourceKey<Biome> biomeResourceKey(String key) {
        int sep = key.indexOf(':');
        String namespace = sep >= 0 ? key.substring(0, sep) : "minecraft";
        String path = sep >= 0 ? key.substring(sep + 1) : key;
        return ResourceKey.create(Registries.BIOME, new ResourceLocation(namespace, path));
    }

    @Override
    protected Stream<Holder<Biome>> collectPossibleBiomes() {
        requireBiomeIndexMap();
        return Arrays.stream(biomeIndexMap).filter(Objects::nonNull).distinct();
    }

    @Override
    public Holder<Biome> getNoiseBiome(int x, int y, int z, Climate.Sampler noise) {
        requireBiomeIndexMap();
        Holder<Biome>[] lookup = biomeIndexMap;
        Holder<Biome> defaultEntry = lookup[TerrainBiomeCatalog.PLAINS & 0xFFFF];

        int blockX = QuartPos.toBlock(x);
        int blockZ = QuartPos.toBlock(z);
        TileContext tile = lastTile.get();
        tile.update(blockX, blockZ);
        HeightmapData data = tile.data;
        if (data != null && data.biomeIndexes != null) {
            int localX = clamp(blockX - tile.blockStartX, data.width);
            int localZ = clamp(blockZ - tile.blockStartZ, data.height);
            int biomeIndex = data.biomeIndexAt(localZ, localX) & 0xFFFF;
            if (biomeIndex < lookup.length) {
                Holder<Biome> entry = lookup[biomeIndex];
                if (entry != null) return entry;
            }
        }
        return defaultEntry;
    }

    private static int clamp(int coordinate, int size) {
        if (coordinate < 0) return 0;
        if (coordinate >= size) return size - 1;
        return coordinate;
    }

    private static final class TileContext {
        int blockStartX;
        int blockStartZ;
        int blockEndX;
        int blockEndZ;
        int tileSize;
        int tileShift;
        long cacheEpoch = Long.MIN_VALUE;
        boolean initialized;
        HeightmapData data;

        void update(int blockX, int blockZ) {
            long currentEpoch = LocalTerrainProvider.cacheEpoch();
            int configuredTileSize = TerrainDiffusionConfig.tileSize();
            int configuredTileShift = TerrainDiffusionConfig.tileShift();
            if (!initialized || cacheEpoch != currentEpoch || tileSize != configuredTileSize
                    || blockX < blockStartX || blockX >= blockEndX
                    || blockZ < blockStartZ || blockZ >= blockEndZ) {
                tileSize = configuredTileSize;
                tileShift = configuredTileShift;
                int tileX = blockX >> tileShift;
                int tileZ = blockZ >> tileShift;
                blockStartX = tileX << tileShift;
                blockStartZ = tileZ << tileShift;
                blockEndX = blockStartX + tileSize;
                blockEndZ = blockStartZ + tileSize;
                data = LocalTerrainProvider.getInstance().fetchHeightmap(
                        blockStartZ, blockStartX, blockEndZ, blockEndX);
                cacheEpoch = currentEpoch;
                initialized = true;
            }
        }
    }

    @Override
    public Pair<BlockPos, Holder<Biome>> findClosestBiome3d(BlockPos origin, int radius, int horizontalBlockCheckInterval, int verticalBlockCheckInterval, Predicate<Holder<Biome>> predicate, Climate.Sampler noiseSampler, LevelReader world) {
        return null;
    }

    @Override
    public Pair<BlockPos, Holder<Biome>> findBiomeHorizontal(int x, int y, int z, int radius, int blockCheckInterval, Predicate<Holder<Biome>> predicate, RandomSource random, boolean bl, Climate.Sampler noiseSampler) {
        return null;
    }
}
