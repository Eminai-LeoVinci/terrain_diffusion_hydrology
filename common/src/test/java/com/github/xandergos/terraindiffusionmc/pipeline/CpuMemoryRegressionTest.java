package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.infinitetensor.FloatTensor;

import java.security.MessageDigest;
import java.util.Arrays;

/** Dependency-free checks for classification and tensor assembly optimizations. */
public final class CpuMemoryRegressionTest {
    private static final String[] BIOME_HASHES = {
            "43c63d4be4629562e538864b1e640c45863d38813f9ab4768be91d9c0d102606",
            "1620c07937d15da211699ead325cc3577ec75e401a76469ac695e494aea2378d",
            "9dbbbce32d096c1adef2f2d555be2a6e38c141510196df34c53fe2b171484f06"
    };

    private CpuMemoryRegressionTest() {
    }

    public static void main(String[] args) throws Exception {
        biomeHashesStayStable();
        compactHydrologyClassesAreDeterministic();
        flatResizeMatchesMatrixResize();
        tensorAssemblyMatchesReference();
        System.out.println("CPU and memory regression checks passed.");
    }

    private static void biomeHashesStayStable() throws Exception {
        for (int scenario = 0; scenario < BIOME_HASHES.length; scenario++) {
            Sample sample = sample(scenario);
            short[] biomes = BiomeClassifier.classify(
                    sample.elevation, sample.climate,
                    -700 + scenario * 101, 900 - scenario * 97,
                    sample.paddedElevation, sample.height, sample.width, 30.0f);
            require(BIOME_HASHES[scenario].equals(hashShorts(biomes)),
                    "Biome output changed for scenario " + scenario);
        }
    }

    private static void compactHydrologyClassesAreDeterministic() throws Exception {
        Sample sample = sample(1);
        byte[] first = BiomeClassifier.classifyHydrology(
                sample.elevation, sample.climate, -599, 803,
                sample.paddedElevation, sample.height, sample.width, 30.0f);
        byte[] second = BiomeClassifier.classifyHydrology(
                sample.elevation, sample.climate, -599, 803,
                sample.paddedElevation, sample.height, sample.width, 30.0f);
        require(Arrays.equals(first, second), "Compact hydrology classification is not deterministic");
        for (byte value : first) {
            require(value >= 0 && value <= 3, "Unexpected compact hydrology class " + value);
        }
    }

    private static void flatResizeMatchesMatrixResize() {
        int sourceHeight = 7;
        int sourceWidth = 11;
        float[] flat = new float[sourceHeight * sourceWidth];
        float[][] matrix = new float[sourceHeight][sourceWidth];
        for (int row = 0; row < sourceHeight; row++) {
            for (int col = 0; col < sourceWidth; col++) {
                float value = (float) (Math.sin(row * 0.37) * 9.0
                        + Math.cos(col * 0.19) * 4.0 + row * col * 0.03125);
                flat[row * sourceWidth + col] = value;
                matrix[row][col] = value;
            }
        }
        int destinationHeight = 23;
        int destinationWidth = 29;
        float[] flatResult = LaplacianUtils.bilinearResize(
                flat, sourceHeight, sourceWidth, destinationHeight, destinationWidth);
        float[][] matrixResult = LaplacianUtils.bilinearResize(
                matrix, destinationHeight, destinationWidth);
        for (int row = 0; row < destinationHeight; row++) {
            for (int col = 0; col < destinationWidth; col++) {
                int index = row * destinationWidth + col;
                require(Float.floatToIntBits(flatResult[index])
                                == Float.floatToIntBits(matrixResult[row][col]),
                        "Flat resize changed value at " + row + "," + col);
            }
        }
    }

    private static void tensorAssemblyMatchesReference() {
        verifyTensorCase(new int[] {11}, new int[] {15},
                new int[][] {{3, 9}}, new int[][] {{4, 10}});
        verifyTensorCase(new int[] {7, 9}, new int[] {8, 11},
                new int[][] {{1, 6}, {2, 8}}, new int[][] {{2, 7}, {3, 9}});
        verifyTensorCase(new int[] {4, 7, 9}, new int[] {5, 8, 11},
                new int[][] {{1, 4}, {1, 6}, {2, 8}},
                new int[][] {{2, 5}, {2, 7}, {3, 9}});
        verifyTensorCase(new int[] {2, 3, 4, 5}, new int[] {3, 4, 5, 6},
                new int[][] {{0, 2}, {1, 3}, {1, 4}, {1, 5}},
                new int[][] {{1, 3}, {1, 3}, {2, 5}, {2, 6}});
    }

    private static void verifyTensorCase(int[] destinationShape, int[] sourceShape,
                                         int[][] destinationRegion, int[][] sourceRegion) {
        FloatTensor destination = new FloatTensor(destinationShape);
        FloatTensor source = new FloatTensor(sourceShape);
        for (int index = 0; index < destination.data.length; index++) {
            destination.data[index] = (index % 17) * 0.125f;
        }
        for (int index = 0; index < source.data.length; index++) {
            source.data[index] = (index % 23) * 0.25f - 2.0f;
        }
        float[] expected = destination.data.clone();
        addReference(expected, destinationShape, source.data, sourceShape,
                destinationRegion, sourceRegion);
        destination.addFrom(source, destinationRegion, sourceRegion);
        require(Arrays.equals(expected, destination.data),
                "Tensor assembly mismatch for " + Arrays.toString(destinationShape));
    }

    private static void addReference(float[] destination, int[] destinationShape,
                                     float[] source, int[] sourceShape,
                                     int[][] destinationRegion, int[][] sourceRegion) {
        int dimensions = destinationShape.length;
        int[] counts = new int[dimensions];
        int total = 1;
        for (int dimension = 0; dimension < dimensions; dimension++) {
            counts[dimension] = destinationRegion[dimension][1] - destinationRegion[dimension][0];
            total *= counts[dimension];
        }
        int[] destinationStrides = strides(destinationShape);
        int[] sourceStrides = strides(sourceShape);
        int[] coordinates = new int[dimensions];
        for (int flat = 0; flat < total; flat++) {
            int remainder = flat;
            for (int dimension = dimensions - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remainder % counts[dimension];
                remainder /= counts[dimension];
            }
            int destinationIndex = 0;
            int sourceIndex = 0;
            for (int dimension = 0; dimension < dimensions; dimension++) {
                destinationIndex += (destinationRegion[dimension][0] + coordinates[dimension])
                        * destinationStrides[dimension];
                sourceIndex += (sourceRegion[dimension][0] + coordinates[dimension])
                        * sourceStrides[dimension];
            }
            destination[destinationIndex] += source[sourceIndex];
        }
    }

    private static int[] strides(int[] shape) {
        int[] strides = new int[shape.length];
        int stride = 1;
        for (int dimension = shape.length - 1; dimension >= 0; dimension--) {
            strides[dimension] = stride;
            stride *= shape[dimension];
        }
        return strides;
    }

    private static Sample sample(int scenario) {
        int height = 64 + scenario * 7;
        int width = 71 + scenario * 5;
        int cells = height * width;
        float[] elevation = new float[cells];
        float[] climate = new float[5 * cells];
        for (int row = 0; row < height; row++) {
            for (int col = 0; col < width; col++) {
                int index = row * width + col;
                double wave = Math.sin((row + scenario * 13) * 0.17)
                        + Math.cos((col - scenario * 7) * 0.11);
                elevation[index] = (float) (wave * 380.0 + (row - height / 2) * 9.0
                        - (col - width / 2) * 3.0);
                if ((row + col + scenario) % 19 == 0) {
                    elevation[index] = -30.0f - (row % 9) * 20.0f;
                }
                climate[index] = (float) (-8.0 + 32.0 * col / Math.max(1, width - 1)
                        + Math.sin(row * 0.2) * 3.0);
                climate[cells + index] = (float) (120.0 + 70.0 * Math.cos(col * 0.13));
                climate[2 * cells + index] = (float) (80.0 + 2400.0 * row
                        / Math.max(1, height - 1) + (col % 11) * 13.0);
                climate[3 * cells + index] = 15.0f + (row * col) % 105;
            }
        }
        float[] padded = new float[(height + 2) * (width + 2)];
        for (int row = 0; row < height + 2; row++) {
            for (int col = 0; col < width + 2; col++) {
                int sourceRow = Math.max(0, Math.min(height - 1, row - 1));
                int sourceCol = Math.max(0, Math.min(width - 1, col - 1));
                padded[row * (width + 2) + col] = elevation[sourceRow * width + sourceCol];
            }
        }
        return new Sample(elevation, climate, padded, height, width);
    }

    private static String hashShorts(short[] values) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        for (short value : values) {
            digest.update((byte) (value >>> 8));
            digest.update((byte) value);
        }
        StringBuilder text = new StringBuilder();
        for (byte value : digest.digest()) text.append(String.format("%02x", value));
        return text.toString();
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private record Sample(float[] elevation, float[] climate, float[] paddedElevation,
                          int height, int width) {
    }
}
