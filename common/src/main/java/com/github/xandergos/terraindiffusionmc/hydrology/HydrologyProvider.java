package com.github.xandergos.terraindiffusionmc.hydrology;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;
import com.github.xandergos.terraindiffusionmc.platform.PlatformPaths;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Native-resolution canonical hydrology shared by the explorer and Minecraft world generation.
 *
 * <p>Priority flood and flow accumulation are always computed on one fixed native grid, independently of the
 * configured Minecraft world scale. Detailed terrain never launches another drainage calculation. Instead, this
 * provider projects the native adjusted elevation, river strength, lake depth and water surface onto block-space
 * coordinates using centre-aligned bilinear sampling.</p>
 */
public final class HydrologyProvider {
    private static final Logger LOG = LoggerFactory.getLogger(HydrologyProvider.class);

    /** Increment when generated hydrology, typed water encoding or projection semantics change. */
    private static final int ALGORITHM_VERSION = 8;
    private static final int DISK_FORMAT_VERSION = 2;
    private static final int DISK_MAGIC = 0x54444859; // TDHY
    /** Keeps the initial explorer viewport centred on a canonical grid boundary-compatible origin. */
    private static final int GRID_ORIGIN = -512;
    private static final int IO_BUFFER_SIZE = 64 * 1024;

    private static final ExecutorService DISK_WRITER = Executors.newSingleThreadExecutor(r -> {
        Thread thread = new Thread(r, "terrain-diffusion-hydrology-cache-writer");
        thread.setDaemon(true);
        return thread;
    });
    private static final Set<Path> PENDING_DISK_WRITES = ConcurrentHashMap.newKeySet();

    @FunctionalInterface
    public interface TileGenerator {
        HydrologyTile generate(int coreI0, int coreJ0, int coreSize, int halo);
    }

    private record TileKey(long seed, int tileI, int tileJ, int algorithmVersion) {}

    private final TileGenerator generator;
    /** Tile and halo sizes are expressed in native model pixels, never Minecraft blocks. */
    private final int tileSize;
    private final int halo;
    private final int maxEntries;
    private final long maxBytes;
    private final boolean diskCacheEnabled;
    private final Path diskCacheRoot;

    /** Access-ordered map, guarded by this instance. */
    private final LinkedHashMap<TileKey, HydrologyTile> cache = new LinkedHashMap<>(16, 0.75f, true);
    private long retainedBytes;

    public HydrologyProvider(TileGenerator generator) {
        this.generator = generator;
        this.tileSize = TerrainDiffusionConfig.hydrologyTileSize();
        this.halo = TerrainDiffusionConfig.hydrologyAnalysisHalo();
        this.maxEntries = TerrainDiffusionConfig.hydrologyCacheMaxEntries();
        this.maxBytes = TerrainDiffusionConfig.hydrologyCacheMaxBytes();
        this.diskCacheEnabled = TerrainDiffusionConfig.hydrologyDiskCacheEnabled();
        String cacheNamespace = sanitizeNamespace(TerrainDiffusionConfig.hydrologyDiskCacheNamespace());
        this.diskCacheRoot = PlatformPaths.gameDir()
                .resolve("terrain-diffusion-cache")
                .resolve("hydrology")
                .resolve(cacheNamespace)
                .resolve("v" + ALGORITHM_VERSION)
                .resolve("native-tile-" + tileSize + "-halo-" + halo);
    }

    /**
     * Assemble native hydrology data. Coordinates use i=Z/row and j=X/column and end coordinates are exclusive.
     */
    public HydrologyRegion getNativeRegion(long seed, int i1, int j1, int i2, int j2, boolean withBiomes) {
        RegionShape shape = validateRegion(i1, j1, i2, j2);
        short[] elevation = new short[shape.cells];
        byte[] waterField = new byte[shape.cells];
        short[] waterSurface = new short[shape.cells];
        short[] biomeIndexes = withBiomes ? new short[shape.cells] : null;

        copyTiles(seed, i1, j1, i2, j2, shape.width,
                elevation, waterField, waterSurface, biomeIndexes);
        return new HydrologyRegion(elevation, waterField, waterSurface, biomeIndexes, shape.height, shape.width);
    }

    /**
     * Compatibility accessor. Scale one returns the canonical arrays directly. Higher scales return a projected
     * compact view, but do not run hydrology again.
     */
    public HydrologyRegion getRegion(long seed, int i1, int j1, int i2, int j2, int scale, boolean withBiomes) {
        if (scale <= 1) {
            return getNativeRegion(seed, i1, j1, i2, j2, withBiomes);
        }
        ProjectedRegion projected = getProjectedRegion(seed, i1, j1, i2, j2, scale);
        int cells = projected.adjustedElevation.length;
        short[] elevation = new short[cells];
        byte[] waterField = new byte[cells];
        short[] waterSurface = new short[cells];
        short[] biomes = withBiomes ? projectNearestBiomes(seed, i1, j1, i2, j2, scale) : null;
        for (int index = 0; index < cells; index++) {
            elevation[index] = clampTerrainElevationToShort(projected.adjustedElevation[index]);
            waterField[index] = FluvialRiverNetwork.encodeWaterField(
                    projected.riverStrength[index], projected.lakeDepth[index]);
            float surface = projected.waterSurface[index];
            waterSurface[index] = Float.isFinite(surface)
                    ? clampWaterElevationToShort(surface)
                    : HeightmapData.NO_FLUVIAL_WATER;
        }
        return new HydrologyRegion(elevation, waterField, waterSurface, biomes,
                projected.height, projected.width);
    }

    /** Explorer fast path. The explorer is the canonical native hydrology view. */
    public ExplorerRegion getExplorerRegion(long seed, int i1, int j1, int i2, int j2, int scale) {
        if (scale != 1) {
            throw new IllegalArgumentException("Explorer canonical hydrology must be requested at native scale 1");
        }
        HydrologyRegion nativeRegion = getNativeRegion(seed, i1, j1, i2, j2, true);
        return new ExplorerRegion(nativeRegion.adjustedElevation, nativeRegion.waterField,
                nativeRegion.biomeIndexes, nativeRegion.height, nativeRegion.width);
    }

    /**
     * Project canonical native hydrology into Minecraft block coordinates.
     *
     * <p>The sample coordinate matches the align_corners=false resize used by detailed terrain generation:
     * {@code native = (block + 0.5) / scale - 0.5}. This keeps beds, lakes and river centre-lines aligned with the
     * upscaled model DEM without nearest-neighbour squares.</p>
     */
    public ProjectedRegion getProjectedRegion(long seed, int i1, int j1, int i2, int j2, int scale) {
        RegionShape shape = validateRegion(i1, j1, i2, j2);
        if (scale <= 0) throw new IllegalArgumentException("Hydrology scale must be positive");

        if (scale == 1) {
            HydrologyRegion nativeRegion = getNativeRegion(seed, i1, j1, i2, j2, false);
            float[] adjusted = shortsToFloats(nativeRegion.adjustedElevation);
            float[] river = new float[shape.cells];
            float[] lake = new float[shape.cells];
            float[] surface = decodeWaterSurface(nativeRegion.waterSurface);
            for (int index = 0; index < shape.cells; index++) {
                byte field = nativeRegion.waterField[index];
                river[index] = FluvialRiverNetwork.decodeRiverStrength(field);
                lake[index] = FluvialRiverNetwork.decodeLakeDepth(field);
            }
            return new ProjectedRegion(adjusted, river, lake, surface, shape.height, shape.width);
        }

        double firstSampleI = nativeSampleCoordinate(i1, scale);
        double firstSampleJ = nativeSampleCoordinate(j1, scale);
        double lastSampleI = nativeSampleCoordinate(i2 - 1, scale);
        double lastSampleJ = nativeSampleCoordinate(j2 - 1, scale);
        int nativeI0 = (int) Math.floor(Math.min(firstSampleI, lastSampleI));
        int nativeJ0 = (int) Math.floor(Math.min(firstSampleJ, lastSampleJ));
        int nativeI2 = (int) Math.floor(Math.max(firstSampleI, lastSampleI)) + 2;
        int nativeJ2 = (int) Math.floor(Math.max(firstSampleJ, lastSampleJ)) + 2;

        HydrologyRegion nativeRegion = getNativeRegion(seed, nativeI0, nativeJ0, nativeI2, nativeJ2, false);
        float[] adjusted = new float[shape.cells];
        float[] river = new float[shape.cells];
        float[] lake = new float[shape.cells];
        float[] surface = new float[shape.cells];

        for (int row = 0; row < shape.height; row++) {
            double nativeI = nativeSampleCoordinate(i1 + row, scale);
            int iFloor = (int) Math.floor(nativeI);
            float fi = (float) (nativeI - iFloor);
            int localI = iFloor - nativeI0;
            for (int col = 0; col < shape.width; col++) {
                double nativeJ = nativeSampleCoordinate(j1 + col, scale);
                int jFloor = (int) Math.floor(nativeJ);
                float fj = (float) (nativeJ - jFloor);
                int localJ = jFloor - nativeJ0;
                int outputIndex = row * shape.width + col;
                sampleProjectedCell(nativeRegion, localI, localJ, fi, fj,
                        adjusted, river, lake, surface, outputIndex);
            }
        }
        return new ProjectedRegion(adjusted, river, lake, surface, shape.height, shape.width);
    }

    /** Clears only the memory cache. Persisted canonical tiles intentionally survive restarts and seed changes. */
    public synchronized void clear() {
        cache.clear();
        retainedBytes = 0L;
    }

    public int tileSize() {
        return tileSize;
    }

    public int analysisHalo() {
        return halo;
    }

    private RegionShape validateRegion(int i1, int j1, int i2, int j2) {
        if (i2 <= i1 || j2 <= j1) {
            throw new IllegalArgumentException("Hydrology region must have positive dimensions");
        }
        int height = i2 - i1;
        int width = j2 - j1;
        return new RegionShape(height, width, Math.multiplyExact(height, width));
    }

    private void copyTiles(long seed,
                           int i1, int j1, int i2, int j2, int requestWidth,
                           short[] elevation, byte[] waterField, short[] waterSurface, short[] biomeIndexes) {
        int firstTileI = tileIndex(i1);
        int lastTileI = tileIndex(i2 - 1);
        int firstTileJ = tileIndex(j1);
        int lastTileJ = tileIndex(j2 - 1);

        for (int tileI = firstTileI; tileI <= lastTileI; tileI++) {
            for (int tileJ = firstTileJ; tileJ <= lastTileJ; tileJ++) {
                HydrologyTile tile = getTile(seed, tileI, tileJ);
                copyIntersection(tile, i1, j1, i2, j2, requestWidth,
                        elevation, waterField, waterSurface, biomeIndexes);
            }
        }
    }

    private HydrologyTile getTile(long seed, int tileI, int tileJ) {
        TileKey key = new TileKey(seed, tileI, tileJ, ALGORITHM_VERSION);
        synchronized (this) {
            HydrologyTile cached = cache.get(key);
            if (cached != null) return cached;
        }

        HydrologyTile loaded = loadTileFromDisk(key);
        if (loaded != null) {
            synchronized (this) {
                HydrologyTile raced = cache.get(key);
                if (raced != null) return raced;
                retain(key, loaded);
            }
            LOG.info("Loaded canonical native hydrology tile ({}, {}) from disk cache", tileJ, tileI);
            return loaded;
        }

        int coreI0 = tileOrigin(tileI);
        int coreJ0 = tileOrigin(tileJ);
        HydrologyTile generated = generator.generate(coreI0, coreJ0, tileSize, halo);
        validateTile(generated, coreI0, coreJ0);

        synchronized (this) {
            HydrologyTile raced = cache.get(key);
            if (raced != null) return raced;
            retain(key, generated);
        }
        persistTileAsync(key, generated);
        return generated;
    }

    private void retain(TileKey key, HydrologyTile tile) {
        cache.put(key, tile);
        retainedBytes += tile.estimatedBytes();
        evictIfNeeded();
    }

    private void evictIfNeeded() {
        Iterator<Map.Entry<TileKey, HydrologyTile>> iterator = cache.entrySet().iterator();
        while (cache.size() > 1 && (cache.size() > maxEntries || retainedBytes > maxBytes) && iterator.hasNext()) {
            Map.Entry<TileKey, HydrologyTile> eldest = iterator.next();
            retainedBytes -= eldest.getValue().estimatedBytes();
            iterator.remove();
        }
    }

    private void validateTile(HydrologyTile tile, int coreI0, int coreJ0) {
        if (tile == null) throw new IllegalStateException("Hydrology tile generator returned null");
        if (tile.originI != coreI0 || tile.originJ != coreJ0 || tile.height != tileSize || tile.width != tileSize) {
            throw new IllegalStateException("Hydrology tile generator returned an unexpected tile shape/origin");
        }
        int n = Math.multiplyExact(tileSize, tileSize);
        if (tile.adjustedElevation.length != n || tile.waterField.length != n
                || tile.waterSurface.length != n || tile.biomeIndexes.length != n) {
            throw new IllegalStateException("Hydrology tile arrays do not match the configured tile size");
        }
    }

    private int tileIndex(int coordinate) {
        long shifted = (long) coordinate - GRID_ORIGIN;
        return (int) Math.floorDiv(shifted, (long) tileSize);
    }

    private int tileOrigin(int tileIndex) {
        return Math.toIntExact(GRID_ORIGIN + (long) tileIndex * tileSize);
    }

    private static void copyIntersection(HydrologyTile tile,
                                         int requestI1, int requestJ1, int requestI2, int requestJ2, int requestWidth,
                                         short[] elevation, byte[] waterField, short[] waterSurface, short[] biomeIndexes) {
        int tileI2 = tile.originI + tile.height;
        int tileJ2 = tile.originJ + tile.width;
        int copyI1 = Math.max(requestI1, tile.originI);
        int copyJ1 = Math.max(requestJ1, tile.originJ);
        int copyI2 = Math.min(requestI2, tileI2);
        int copyJ2 = Math.min(requestJ2, tileJ2);
        if (copyI2 <= copyI1 || copyJ2 <= copyJ1) return;

        int copyWidth = copyJ2 - copyJ1;
        int srcCol = copyJ1 - tile.originJ;
        int dstCol = copyJ1 - requestJ1;
        for (int worldI = copyI1; worldI < copyI2; worldI++) {
            int srcRow = worldI - tile.originI;
            int dstRow = worldI - requestI1;
            int srcOffset = srcRow * tile.width + srcCol;
            int dstOffset = dstRow * requestWidth + dstCol;
            System.arraycopy(tile.adjustedElevation, srcOffset, elevation, dstOffset, copyWidth);
            if (waterField != null) System.arraycopy(tile.waterField, srcOffset, waterField, dstOffset, copyWidth);
            if (waterSurface != null) System.arraycopy(tile.waterSurface, srcOffset, waterSurface, dstOffset, copyWidth);
            if (biomeIndexes != null) System.arraycopy(tile.biomeIndexes, srcOffset, biomeIndexes, dstOffset, copyWidth);
        }
    }

    private static void sampleProjectedCell(HydrologyRegion nativeRegion, int row, int col, float fi, float fj,
                                            float[] adjustedOut, float[] riverOut, float[] lakeOut,
                                            float[] surfaceOut, int outputIndex) {
        int width = nativeRegion.width;
        int i00 = row * width + col;
        int i01 = i00 + 1;
        int i10 = i00 + width;
        int i11 = i10 + 1;
        float w00 = (1.0f - fi) * (1.0f - fj);
        float w01 = (1.0f - fi) * fj;
        float w10 = fi * (1.0f - fj);
        float w11 = fi * fj;

        adjustedOut[outputIndex] = nativeRegion.adjustedElevation[i00] * w00
                + nativeRegion.adjustedElevation[i01] * w01
                + nativeRegion.adjustedElevation[i10] * w10
                + nativeRegion.adjustedElevation[i11] * w11;

        byte f00 = nativeRegion.waterField[i00];
        byte f01 = nativeRegion.waterField[i01];
        byte f10 = nativeRegion.waterField[i10];
        byte f11 = nativeRegion.waterField[i11];
        float r00 = FluvialRiverNetwork.decodeRiverStrength(f00);
        float r01 = FluvialRiverNetwork.decodeRiverStrength(f01);
        float r10 = FluvialRiverNetwork.decodeRiverStrength(f10);
        float r11 = FluvialRiverNetwork.decodeRiverStrength(f11);
        float l00 = FluvialRiverNetwork.decodeLakeDepth(f00);
        float l01 = FluvialRiverNetwork.decodeLakeDepth(f01);
        float l10 = FluvialRiverNetwork.decodeLakeDepth(f10);
        float l11 = FluvialRiverNetwork.decodeLakeDepth(f11);

        float river = r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11;
        float lake = l00 * w00 + l01 * w01 + l10 * w10 + l11 * w11;
        riverOut[outputIndex] = river;
        lakeOut[outputIndex] = lake;

        // Interpolate river and lake levels separately. Blending a high lake spill level into the first outlet
        // blocks creates the characteristic raised water tongue, even when the channel bed is correct.
        float riverSurface = weightedTypedSurface(nativeRegion, false,
                i00, i01, i10, i11, w00, w01, w10, w11);
        float lakeSurface = weightedTypedSurface(nativeRegion, true,
                i00, i01, i10, i11, w00, w01, w10, w11);

        if (lake >= 0.08f && lake >= river * 1.20f && Float.isFinite(lakeSurface)) {
            surfaceOut[outputIndex] = lakeSurface;
        } else if (river > 0.003f && Float.isFinite(riverSurface)) {
            surfaceOut[outputIndex] = riverSurface;
        } else if (lake > 0.02f && Float.isFinite(lakeSurface)) {
            surfaceOut[outputIndex] = lakeSurface;
        } else {
            surfaceOut[outputIndex] = Float.NaN;
        }
    }

    private static float weightedTypedSurface(
            HydrologyRegion nativeRegion,
            boolean lake,
            int i00,
            int i01,
            int i10,
            int i11,
            float w00,
            float w01,
            float w10,
            float w11) {
        float sum = 0.0f;
        float weightSum = 0.0f;
        for (int corner = 0; corner < 4; corner++) {
            int index;
            float interpolationWeight;
            if (corner == 0) {
                index = i00;
                interpolationWeight = w00;
            } else if (corner == 1) {
                index = i01;
                interpolationWeight = w01;
            } else if (corner == 2) {
                index = i10;
                interpolationWeight = w10;
            } else {
                index = i11;
                interpolationWeight = w11;
            }

            int field = nativeRegion.waterField[index] & 0xFF;
            boolean fieldIsLake = (field & 0x80) != 0;
            if (fieldIsLake != lake) continue;
            int intensity = field & 0x7F;
            if (intensity == 0) continue;
            short encodedSurface = nativeRegion.waterSurface[index];
            if (encodedSurface == HeightmapData.NO_FLUVIAL_WATER) continue;
            float weight = interpolationWeight * (intensity / 127.0f);
            sum += encodedSurface * weight;
            weightSum += weight;
        }
        return weightSum > 0.0f ? sum / weightSum : Float.NaN;
    }

    private short[] projectNearestBiomes(long seed, int i1, int j1, int i2, int j2, int scale) {
        RegionShape shape = validateRegion(i1, j1, i2, j2);
        double firstI = nativeSampleCoordinate(i1, scale);
        double firstJ = nativeSampleCoordinate(j1, scale);
        double lastI = nativeSampleCoordinate(i2 - 1, scale);
        double lastJ = nativeSampleCoordinate(j2 - 1, scale);
        int nativeI0 = (int) Math.floor(Math.min(firstI, lastI)) - 1;
        int nativeJ0 = (int) Math.floor(Math.min(firstJ, lastJ)) - 1;
        int nativeI2 = (int) Math.ceil(Math.max(firstI, lastI)) + 2;
        int nativeJ2 = (int) Math.ceil(Math.max(firstJ, lastJ)) + 2;
        HydrologyRegion nativeRegion = getNativeRegion(seed, nativeI0, nativeJ0, nativeI2, nativeJ2, true);
        short[] output = new short[shape.cells];
        for (int row = 0; row < shape.height; row++) {
            int sourceI = (int) Math.floor(nativeSampleCoordinate(i1 + row, scale) + 0.5) - nativeI0;
            sourceI = Math.max(0, Math.min(nativeRegion.height - 1, sourceI));
            for (int col = 0; col < shape.width; col++) {
                int sourceJ = (int) Math.floor(nativeSampleCoordinate(j1 + col, scale) + 0.5) - nativeJ0;
                sourceJ = Math.max(0, Math.min(nativeRegion.width - 1, sourceJ));
                output[row * shape.width + col] = nativeRegion.biomeIndexes[sourceI * nativeRegion.width + sourceJ];
            }
        }
        return output;
    }

    private static double nativeSampleCoordinate(int blockCoordinate, int scale) {
        return ((double) blockCoordinate + 0.5) / scale - 0.5;
    }

    private HydrologyTile loadTileFromDisk(TileKey key) {
        if (!diskCacheEnabled) return null;
        Path path = diskPath(key);
        if (!Files.isRegularFile(path)) return null;

        try (InputStream raw = Files.newInputStream(path);
             DataInputStream in = new DataInputStream(new BufferedInputStream(raw, IO_BUFFER_SIZE))) {
            if (in.readInt() != DISK_MAGIC) throw new IOException("invalid magic");
            if (in.readInt() != DISK_FORMAT_VERSION) throw new IOException("unsupported disk format");
            if (in.readInt() != ALGORITHM_VERSION) throw new IOException("algorithm version mismatch");
            if (in.readLong() != key.seed) throw new IOException("seed mismatch");
            if (in.readInt() != key.tileI || in.readInt() != key.tileJ) throw new IOException("tile key mismatch");
            int originI = in.readInt();
            int originJ = in.readInt();
            int storedTileSize = in.readInt();
            int storedHalo = in.readInt();
            int n = in.readInt();
            if (storedTileSize != tileSize || storedHalo != halo || n != Math.multiplyExact(tileSize, tileSize)) {
                throw new IOException("tile configuration mismatch");
            }

            short[] elevation = readShortArray(in, n);
            short[] biomes = readShortArray(in, n);
            byte[] waterField = in.readNBytes(n);
            if (waterField.length != n) throw new EOFException("truncated water field");
            short[] waterSurface = readShortArray(in, n);
            if (in.read() != -1) throw new IOException("unexpected trailing data");

            HydrologyTile tile = new HydrologyTile(originI, originJ, elevation, waterField,
                    waterSurface, biomes, tileSize, tileSize);
            validateTile(tile, tileOrigin(key.tileI), tileOrigin(key.tileJ));
            return tile;
        } catch (IOException | RuntimeException exception) {
            LOG.warn("Ignoring invalid hydrology disk cache file {}: {}", path, exception.getMessage());
            try {
                Files.deleteIfExists(path);
            } catch (IOException deleteFailure) {
                LOG.debug("Could not delete invalid hydrology cache file {}", path, deleteFailure);
            }
            return null;
        }
    }

    private void persistTileAsync(TileKey key, HydrologyTile tile) {
        if (!diskCacheEnabled) return;
        Path target = diskPath(key);
        if (!PENDING_DISK_WRITES.add(target)) return;

        DISK_WRITER.execute(() -> {
            Path temporary = target.resolveSibling(target.getFileName() + ".tmp");
            try {
                Files.createDirectories(target.getParent());
                try (OutputStream raw = Files.newOutputStream(temporary);
                     DataOutputStream out = new DataOutputStream(new BufferedOutputStream(raw, IO_BUFFER_SIZE))) {
                    out.writeInt(DISK_MAGIC);
                    out.writeInt(DISK_FORMAT_VERSION);
                    out.writeInt(ALGORITHM_VERSION);
                    out.writeLong(key.seed);
                    out.writeInt(key.tileI);
                    out.writeInt(key.tileJ);
                    out.writeInt(tile.originI);
                    out.writeInt(tile.originJ);
                    out.writeInt(tileSize);
                    out.writeInt(halo);
                    out.writeInt(tile.adjustedElevation.length);
                    writeShortArray(out, tile.adjustedElevation);
                    writeShortArray(out, tile.biomeIndexes);
                    out.write(tile.waterField);
                    writeShortArray(out, tile.waterSurface);
                }
                moveAtomically(temporary, target);
                LOG.debug("Persisted canonical native hydrology tile ({}, {}) to {}", key.tileJ, key.tileI, target);
            } catch (IOException exception) {
                LOG.warn("Failed to persist hydrology tile {}: {}", target, exception.getMessage());
                try {
                    Files.deleteIfExists(temporary);
                } catch (IOException ignored) {
                    // Best effort cleanup.
                }
            } finally {
                PENDING_DISK_WRITES.remove(target);
            }
        });
    }

    private Path diskPath(TileKey key) {
        String seedDirectory = "seed-" + Long.toUnsignedString(key.seed, 16);
        return diskCacheRoot.resolve(seedDirectory).resolve(key.tileI + "_" + key.tileJ + ".tdh");
    }

    private static String sanitizeNamespace(String namespace) {
        if (namespace == null || namespace.isBlank()) return "default";
        String sanitized = namespace.replaceAll("[^a-zA-Z0-9._-]", "_");
        return sanitized.isBlank() ? "default" : sanitized;
    }

    private static void moveAtomically(Path source, Path target) throws IOException {
        try {
            Files.move(source, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (AtomicMoveNotSupportedException ignored) {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static short[] readShortArray(DataInputStream in, int length) throws IOException {
        short[] values = new short[length];
        byte[] buffer = new byte[IO_BUFFER_SIZE - (IO_BUFFER_SIZE % 2)];
        int valueOffset = 0;
        while (valueOffset < length) {
            int valuesInChunk = Math.min(buffer.length / 2, length - valueOffset);
            int bytesInChunk = valuesInChunk * 2;
            in.readFully(buffer, 0, bytesInChunk);
            for (int i = 0; i < valuesInChunk; i++) {
                int byteOffset = i * 2;
                values[valueOffset + i] = (short) (((buffer[byteOffset] & 0xFF) << 8)
                        | (buffer[byteOffset + 1] & 0xFF));
            }
            valueOffset += valuesInChunk;
        }
        return values;
    }

    private static void writeShortArray(DataOutputStream out, short[] values) throws IOException {
        byte[] buffer = new byte[IO_BUFFER_SIZE - (IO_BUFFER_SIZE % 2)];
        int valueOffset = 0;
        while (valueOffset < values.length) {
            int valuesInChunk = Math.min(buffer.length / 2, values.length - valueOffset);
            for (int i = 0; i < valuesInChunk; i++) {
                short value = values[valueOffset + i];
                int byteOffset = i * 2;
                buffer[byteOffset] = (byte) (value >>> 8);
                buffer[byteOffset + 1] = (byte) value;
            }
            out.write(buffer, 0, valuesInChunk * 2);
            valueOffset += valuesInChunk;
        }
    }

    private static short clampTerrainElevationToShort(float elevation) {
        return (short) Math.max(Short.MIN_VALUE,
                Math.min(Short.MAX_VALUE, (int) Math.floor(elevation)));
    }

    private static short clampWaterElevationToShort(float elevation) {
        return (short) Math.max(Short.MIN_VALUE + 1,
                Math.min(Short.MAX_VALUE, (int) Math.floor(elevation)));
    }

    private static float[] shortsToFloats(short[] values) {
        float[] output = new float[values.length];
        for (int index = 0; index < values.length; index++) output[index] = values[index];
        return output;
    }

    private static float[] decodeWaterSurface(short[] values) {
        float[] output = new float[values.length];
        for (int index = 0; index < values.length; index++) {
            output[index] = values[index] == HeightmapData.NO_FLUVIAL_WATER ? Float.NaN : values[index];
        }
        return output;
    }

    private record RegionShape(int height, int width, int cells) {}

    public static final class HydrologyTile {
        public final int originI;
        public final int originJ;
        public final short[] adjustedElevation;
        /** Typed field: high bit means lake, lower seven bits encode river strength or lake depth. */
        public final byte[] waterField;
        public final short[] waterSurface;
        public final short[] biomeIndexes;
        public final int height;
        public final int width;

        public HydrologyTile(int originI, int originJ, short[] adjustedElevation, byte[] waterField,
                             short[] waterSurface, short[] biomeIndexes, int height, int width) {
            this.originI = originI;
            this.originJ = originJ;
            this.adjustedElevation = adjustedElevation;
            this.waterField = waterField;
            this.waterSurface = waterSurface;
            this.biomeIndexes = biomeIndexes;
            this.height = height;
            this.width = width;
        }

        long estimatedBytes() {
            return 96L
                    + (long) adjustedElevation.length * Short.BYTES
                    + (long) waterField.length
                    + (long) waterSurface.length * Short.BYTES
                    + (long) biomeIndexes.length * Short.BYTES;
        }
    }

    public record HydrologyRegion(short[] adjustedElevation, byte[] waterField, short[] waterSurface,
                                  short[] biomeIndexes, int height, int width) {
        /** Compatibility alias used by existing block-integration code. */
        public byte[] waterMask() {
            return waterField;
        }
    }

    public record ProjectedRegion(float[] adjustedElevation, float[] riverStrength, float[] lakeDepth,
                                  float[] waterSurface, int height, int width) {}

    public record ExplorerRegion(short[] adjustedElevation, byte[] waterField,
                                 short[] biomeIndexes, int height, int width) {}
}
