package com.github.xandergos.terraindiffusionmc.infinitetensor;

import java.util.Arrays;

/**
 * An N-dimensional float array with row-major (C-order) layout.
 * Used as the data container for InfiniteTensor computations.
 */
public class FloatTensor {
    public final int[] shape;
    public final float[] data;
    final int[] strides;

    public FloatTensor(int[] shape) {
        this.shape = shape.clone();
        int total = 1;
        for (int d : shape) total *= d;
        this.data = new float[total];
        this.strides = computeStrides(shape);
    }

    public FloatTensor(int[] shape, float[] data) {
        this.shape = shape.clone();
        this.data = data;
        this.strides = computeStrides(shape);
    }

    static int[] computeStrides(int[] shape) {
        int n = shape.length;
        int[] s = new int[n];
        int stride = 1;
        for (int i = n - 1; i >= 0; i--) {
            s[i] = stride;
            stride *= shape[i];
        }
        return s;
    }

    public int ndim() {
        return shape.length;
    }

    public long byteSize() {
        return (long) data.length * Float.BYTES;
    }

    /**
     * Add values from src into this tensor at a sub-region.
     * dstRegion[d] = {start, stop}, srcRegion[d] = {start, stop}.
     * The region sizes must match in every dimension.
     */
    public void addFrom(FloatTensor src, int[][] dstRegion, int[][] srcRegion) {
        int dimensions = shape.length;
        if (src.shape.length != dimensions
                || dstRegion.length != dimensions
                || srcRegion.length != dimensions) {
            throw new IllegalArgumentException("Tensor region dimensionality mismatch");
        }

        int[] count = new int[dimensions];
        int total = 1;
        for (int dimension = 0; dimension < dimensions; dimension++) {
            int destinationCount = dstRegion[dimension][1] - dstRegion[dimension][0];
            int sourceCount = srcRegion[dimension][1] - srcRegion[dimension][0];
            if (destinationCount != sourceCount || destinationCount < 0) {
                throw new IllegalArgumentException("Tensor region sizes do not match");
            }
            count[dimension] = destinationCount;
            total = Math.multiplyExact(total, destinationCount);
        }
        if (total == 0) return;

        if (dimensions == 3) {
            addFrom3d(src, dstRegion, srcRegion, count);
            return;
        }
        if (dimensions == 2) {
            addFrom2d(src, dstRegion, srcRegion, count);
            return;
        }
        if (dimensions == 1) {
            int destinationOffset = dstRegion[0][0];
            int sourceOffset = srcRegion[0][0];
            for (int index = 0; index < count[0]; index++) {
                data[destinationOffset + index] += src.data[sourceOffset + index];
            }
            return;
        }

        int[] iterStrides = new int[dimensions];
        iterStrides[dimensions - 1] = 1;
        for (int dimension = dimensions - 2; dimension >= 0; dimension--) {
            iterStrides[dimension] = iterStrides[dimension + 1] * count[dimension + 1];
        }

        for (int flat = 0; flat < total; flat++) {
            int destinationFlat = 0;
            int sourceFlat = 0;
            for (int dimension = 0; dimension < dimensions; dimension++) {
                int coordinate = (flat / iterStrides[dimension]) % count[dimension];
                destinationFlat += (dstRegion[dimension][0] + coordinate) * strides[dimension];
                sourceFlat += (srcRegion[dimension][0] + coordinate) * src.strides[dimension];
            }
            data[destinationFlat] += src.data[sourceFlat];
        }
    }

    private void addFrom3d(FloatTensor src, int[][] dstRegion, int[][] srcRegion, int[] count) {
        int channels = count[0];
        int rows = count[1];
        int columns = count[2];
        int destinationChannelStride = strides[0];
        int destinationRowStride = strides[1];
        int sourceChannelStride = src.strides[0];
        int sourceRowStride = src.strides[1];
        int destinationBase = dstRegion[0][0] * destinationChannelStride
                + dstRegion[1][0] * destinationRowStride + dstRegion[2][0];
        int sourceBase = srcRegion[0][0] * sourceChannelStride
                + srcRegion[1][0] * sourceRowStride + srcRegion[2][0];

        for (int channel = 0; channel < channels; channel++) {
            int destinationChannel = destinationBase + channel * destinationChannelStride;
            int sourceChannel = sourceBase + channel * sourceChannelStride;
            for (int row = 0; row < rows; row++) {
                int destinationOffset = destinationChannel + row * destinationRowStride;
                int sourceOffset = sourceChannel + row * sourceRowStride;
                int end = destinationOffset + columns;
                while (destinationOffset < end) {
                    data[destinationOffset++] += src.data[sourceOffset++];
                }
            }
        }
    }

    private void addFrom2d(FloatTensor src, int[][] dstRegion, int[][] srcRegion, int[] count) {
        int rows = count[0];
        int columns = count[1];
        int destinationBase = dstRegion[0][0] * strides[0] + dstRegion[1][0];
        int sourceBase = srcRegion[0][0] * src.strides[0] + srcRegion[1][0];
        for (int row = 0; row < rows; row++) {
            int destinationOffset = destinationBase + row * strides[0];
            int sourceOffset = sourceBase + row * src.strides[0];
            int end = destinationOffset + columns;
            while (destinationOffset < end) {
                data[destinationOffset++] += src.data[sourceOffset++];
            }
        }
    }

    /**
     * Extract a contiguous sub-region as a new zero-based tensor.
     * region[d] = {start, stop}.
     */
    public FloatTensor slice(int[][] region) {
        int n = shape.length;
        int[] newShape = new int[n];
        for (int d = 0; d < n; d++) {
            newShape[d] = region[d][1] - region[d][0];
        }
        FloatTensor result = new FloatTensor(newShape);
        int[][] dstRegion = new int[n][2];
        for (int d = 0; d < n; d++) {
            dstRegion[d][0] = 0;
            dstRegion[d][1] = newShape[d];
        }
        result.addFrom(this, dstRegion, region);
        return result;
    }

    @Override
    public String toString() {
        return "FloatTensor(shape=" + Arrays.toString(shape) + ")";
    }
}
