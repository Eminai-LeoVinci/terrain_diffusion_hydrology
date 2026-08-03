package com.github.xandergos.terraindiffusionmc.infinitetensor;

import java.util.Arrays;

/** Primitive immutable key for tensor-window coordinates. */
final class WindowKey {
    private final int[] coordinates;
    private final int hash;

    WindowKey(int[] coordinates) {
        this.coordinates = coordinates.clone();
        this.hash = Arrays.hashCode(this.coordinates);
    }

    int[] toArray() {
        return coordinates.clone();
    }

    @Override
    public boolean equals(Object other) {
        return this == other || other instanceof WindowKey key
                && Arrays.equals(coordinates, key.coordinates);
    }

    @Override
    public int hashCode() {
        return hash;
    }

    @Override
    public String toString() {
        return Arrays.toString(coordinates);
    }
}
