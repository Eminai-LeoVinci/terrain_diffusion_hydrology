package com.github.xandergos.terraindiffusionmc.performance;

import com.github.xandergos.terraindiffusionmc.hydrology.FluvialRiverNetwork;
import com.github.xandergos.terraindiffusionmc.hydrology.HydrologyProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;

import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/** Canonical SHA-256 encoding for generated terrain arrays. */
public final class DeterministicHash {
    private DeterministicHash() {
    }

    public static String hydrologyRegion(HydrologyProvider.HydrologyRegion region) {
        Hasher hash = new Hasher();
        hash.putInt(region.height()).putInt(region.width());
        hash.putShorts(region.adjustedElevation());
        hash.putBytes(region.waterField());
        hash.putShorts(region.waterSurface());
        hash.putShorts(region.biomeIndexes());
        return hash.hex();
    }

    public static String riverResult(FluvialRiverNetwork.RiverResult result) {
        Hasher hash = new Hasher();
        hash.putInt(result.height()).putInt(result.width());
        hash.putFloats(result.adjustedElevation());
        hash.putFloats(result.riverStrength());
        hash.putFloats(result.lakeDepth());
        hash.putFloats(result.waterSurface());
        return hash.hex();
    }

    public static String heightmap(LocalTerrainProvider.HeightmapData data) {
        Hasher hash = new Hasher();
        hash.putInt(data.height).putInt(data.width);
        hash.putShorts(data.heightmap);
        hash.putShorts(data.biomeIndexes);
        hash.putBytes(data.riverWater);
        hash.putShorts(data.riverWaterSurface);
        return hash.hex();
    }

    private static final class Hasher {
        private final MessageDigest digest;
        private final byte[] intBuffer = new byte[4];

        private Hasher() {
            try {
                digest = MessageDigest.getInstance("SHA-256");
            } catch (NoSuchAlgorithmException exception) {
                throw new IllegalStateException("SHA-256 unavailable", exception);
            }
        }

        private Hasher putInt(int value) {
            intBuffer[0] = (byte) (value >>> 24);
            intBuffer[1] = (byte) (value >>> 16);
            intBuffer[2] = (byte) (value >>> 8);
            intBuffer[3] = (byte) value;
            digest.update(intBuffer);
            return this;
        }

        private Hasher putBytes(byte[] values) {
            if (values == null) return putInt(-1);
            putInt(values.length);
            digest.update(values);
            return this;
        }

        private Hasher putShorts(short[] values) {
            if (values == null) return putInt(-1);
            putInt(values.length);
            for (short value : values) {
                digest.update((byte) (value >>> 8));
                digest.update((byte) value);
            }
            return this;
        }

        private Hasher putFloats(float[] values) {
            if (values == null) return putInt(-1);
            putInt(values.length);
            for (float value : values) putInt(Float.floatToRawIntBits(value));
            return this;
        }

        private String hex() {
            byte[] bytes = digest.digest();
            StringBuilder output = new StringBuilder(bytes.length * 2);
            for (byte value : bytes) output.append(String.format("%02x", value));
            return output.toString();
        }
    }
}
