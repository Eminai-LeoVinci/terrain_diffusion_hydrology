package com.github.xandergos.terraindiffusionmc.performance;

/** Stable identifiers used by structured performance reports. */
public enum PerformanceStage {
    ASSET_DOWNLOAD("asset_download"),
    ASSET_VALIDATION("asset_validation"),
    SESSION_CREATION("session_creation"),
    COARSE("coarse"),
    BASE("base"),
    DECODER("decoder"),
    TENSOR_ASSEMBLY("tensor_assembly"),
    CLIMATE("climate"),
    BIOMES("biomes"),
    PRIORITY_FLOOD("priority_flood"),
    BASINS("basins"),
    CHANNELS("channels"),
    PROJECTION("projection"),
    MEMORY_CACHE("memory_cache"),
    DISK_CACHE("disk_cache");

    private final String id;

    PerformanceStage(String id) {
        this.id = id;
    }

    public String id() {
        return id;
    }
}
