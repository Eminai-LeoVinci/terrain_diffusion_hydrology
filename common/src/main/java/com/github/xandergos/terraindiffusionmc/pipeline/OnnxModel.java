package com.github.xandergos.terraindiffusionmc.pipeline;

import ai.onnxruntime.*;
import ai.onnxruntime.providers.CoreMLFlags;
import ai.onnxruntime.providers.OrtCUDAProviderOptions;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceStage;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceTelemetry;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Thin wrapper around ONNX Runtime with aggressive VRAM optimization.
 *
 * <p>Only one model is resident in GPU VRAM at a time (GPU-slot swapping).
 * Model sessions are created from model files on disk instead of cached byte arrays,
 * keeping the Java heap free from multi-gigabyte ONNX weight buffers.
 */
public final class OnnxModel implements AutoCloseable {

    private static final Logger LOG = LoggerFactory.getLogger(OnnxModel.class);
    private static final String OPTIMIZED_MODELS_DIR_NAME = "onnx-cache";

    private static volatile String resolvedInferenceProvider = null;
    private static final AtomicBoolean providerLoggedOnce = new AtomicBoolean(false);
    private static final AtomicBoolean coremlWarnLoggedOnce = new AtomicBoolean(false);
    private static final AtomicBoolean cudaWarnLoggedOnce = new AtomicBoolean(false);
    private static final AtomicBoolean dmlWarnLoggedOnce = new AtomicBoolean(false);
    private static final AtomicBoolean noGpuWarnLoggedOnce = new AtomicBoolean(false);

    // GPU slot: when offload_models=true, only one session is alive at a time.
    private static final Object GPU_SLOT_LOCK = new Object();
    private static OnnxModel gpuSlotHolder = null;
    private static OrtSession activeGpuSession = null;

    private final OrtEnvironment env;
    private final Path sessionModelPath;
    private final long sessionModelSizeBytes;
    private final String name;
    private OrtSession cpuSession;    // non-null in CPU-only mode
    private OrtSession gpuSession;    // non-null when offload_models=false

    private static final class OptimizedModelLoadResult {
        private final Path sessionModelPath;
        private final Path optimizedModelPath;
        private final boolean loadedFromCache;
        private final long modelSizeBytes;

        private OptimizedModelLoadResult(Path sessionModelPath, Path optimizedModelPath, boolean loadedFromCache) throws java.io.IOException {
            this.sessionModelPath = sessionModelPath;
            this.optimizedModelPath = optimizedModelPath;
            this.loadedFromCache = loadedFromCache;
            this.modelSizeBytes = Files.size(sessionModelPath);
        }
    }

    public OnnxModel(Path modelFilePath, String name) {
        this.name = name;
        try {
            long start = System.currentTimeMillis();
            this.env = OrtEnvironment.getEnvironment(OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR);
            Path sourceModelPath = modelFilePath.toAbsolutePath().normalize();
            OptimizedModelLoadResult initialOptimizedModelLoadResult = optimizeModelAtRuntime(sourceModelPath, false);
            OptimizedModelLoadResult loadedModel;
            try {
                initializeModelSession(initialOptimizedModelLoadResult.sessionModelPath,
                        initialOptimizedModelLoadResult.modelSizeBytes, start);
                loadedModel = initialOptimizedModelLoadResult;
            } catch (Exception initialLoadException) {
                if (!initialOptimizedModelLoadResult.loadedFromCache) {
                    throw initialLoadException;
                }
                closeLoadedSessions();
                LOG.warn("Cached optimized ONNX model '{}' failed to load. Rebuilding cache: {}",
                        name, initialLoadException.getMessage());
                deleteOptimizedCacheFile(initialOptimizedModelLoadResult.optimizedModelPath);
                OptimizedModelLoadResult rebuiltOptimizedModelLoadResult = optimizeModelAtRuntime(sourceModelPath, true);
                initializeModelSession(rebuiltOptimizedModelLoadResult.sessionModelPath,
                        rebuiltOptimizedModelLoadResult.modelSizeBytes, start);
                loadedModel = rebuiltOptimizedModelLoadResult;
            }
            this.sessionModelPath = loadedModel.sessionModelPath;
            this.sessionModelSizeBytes = loadedModel.modelSizeBytes;
        } catch (Exception e) {
            throw new RuntimeException("Failed to load ONNX model: " + modelFilePath, e);
        }
    }

    /**
     * Optimizes the model and caches the optimized file in the config directory.
     * Falls back to the source model file if optimization or cache I/O fails.
     */
    private OptimizedModelLoadResult optimizeModelAtRuntime(Path sourceModelPath, boolean forceRebuildFromSource) {
        Path optimizedModelPath = resolveOptimizedModelPath(sourceModelPath);
        Path temporaryOptimizedModelPath = optimizedModelPath.resolveSibling(optimizedModelPath.getFileName() + ".tmp");
        try {
            if (!forceRebuildFromSource && Files.exists(optimizedModelPath)) {
                return new OptimizedModelLoadResult(optimizedModelPath, optimizedModelPath, true);
            }

            Files.createDirectories(optimizedModelPath.getParent());
            Files.deleteIfExists(temporaryOptimizedModelPath);
            try (OrtSession.SessionOptions optimizationOptions = new OrtSession.SessionOptions()) {
                optimizationOptions.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.EXTENDED_OPT);
                optimizationOptions.setOptimizedModelFilePath(temporaryOptimizedModelPath.toAbsolutePath().toString());
                try (PerformanceTelemetry.Scope ignoredTiming = PerformanceTelemetry.stage(PerformanceStage.SESSION_CREATION);
                     OrtSession ignored = env.createSession(sourceModelPath.toString(), optimizationOptions)) {
                    // Session creation materializes the optimized model on disk.
                }
            }
            Files.move(
                    temporaryOptimizedModelPath,
                    optimizedModelPath,
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE
            );
            long sourceModelSizeBytes = Files.size(sourceModelPath);
            long optimizedModelSizeBytes = Files.size(optimizedModelPath);
            LOG.info("Optimized ONNX model '{}' at runtime ({} KB -> {} KB)",
                    name, sourceModelSizeBytes / 1024, optimizedModelSizeBytes / 1024);
            return new OptimizedModelLoadResult(optimizedModelPath, optimizedModelPath, false);
        } catch (Exception optimizationException) {
            try {
                Files.deleteIfExists(temporaryOptimizedModelPath);
            } catch (Exception ignored) {
                // Best effort cleanup only.
            }
            LOG.warn("Runtime ONNX optimization failed for '{}', using source model file: {}",
                    name, optimizationException.getMessage());
            try {
                return new OptimizedModelLoadResult(sourceModelPath, optimizedModelPath, false);
            } catch (Exception resultException) {
                throw new RuntimeException("Failed to resolve ONNX model file for: " + name, resultException);
            }
        }
    }

    /** Returns the resolved inference provider name, or {@code "unknown"} if not yet determined. */
    public static String getResolvedInferenceProvider() {
        String provider = resolvedInferenceProvider;
        return provider != null ? provider : "unknown";
    }

    private static void setResolvedProviderOnce(String provider) {
        if (resolvedInferenceProvider == null) {
            resolvedInferenceProvider = provider;
        }
        if (providerLoggedOnce.compareAndSet(false, true)) {
            LOG.info("Terrain diffusion inference: {}", provider);
        }
    }

    /**
     * Loads model sessions for the active inference device configuration.
     */
    private void initializeModelSession(Path modelPath, long modelSizeBytes, long startMillis) throws OrtException {
        String modelPathString = modelPath.toAbsolutePath().toString();
        if ("cpu".equals(TerrainDiffusionConfig.inferenceDevice())) {
            try (OrtSession.SessionOptions sessionOptions = new OrtSession.SessionOptions()) {
                sessionOptions.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.SESSION_CREATION)) {
                    this.cpuSession = env.createSession(modelPathString, sessionOptions);
                }
            }
            this.gpuSession = null;
            setResolvedProviderOnce("CPU");
            LOG.info("ONNX model '{}' loaded on CPU from file ({} KB) in {} ms",
                    name, modelSizeBytes / 1024, System.currentTimeMillis() - startMillis);
            return;
        }
        if (keepResidentOnGpu()) {
            try (OrtSession.SessionOptions sessionOptions = new OrtSession.SessionOptions()) {
                sessionOptions.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                addGpuProvider(sessionOptions);
                if ("CoreML".equals(resolvedInferenceProvider)) {
                    this.cpuSession = null;
                    this.gpuSession = null;
                    LOG.warn("GPU session profile '{}' cannot keep '{}' resident with CoreML; using on-demand loading",
                            TerrainDiffusionConfig.sessionProfile(), name);
                    return;
                }
                try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.SESSION_CREATION)) {
                    this.gpuSession = env.createSession(modelPathString, sessionOptions);
                }
            }
            this.cpuSession = null;
            LOG.info("ONNX model '{}' kept resident on GPU with profile {} ({} KB) in {} ms",
                    name, TerrainDiffusionConfig.sessionProfile(), modelSizeBytes / 1024,
                    System.currentTimeMillis() - startMillis);
            return;
        }
        this.cpuSession = null;
        this.gpuSession = null;
        LOG.info("ONNX model '{}' prepared for on-demand GPU loading from file ({} KB) in {} ms",
                name, modelSizeBytes / 1024, System.currentTimeMillis() - startMillis);
    }


    private boolean keepResidentOnGpu() {
        return InferencePolicy.keepResident(TerrainDiffusionConfig.sessionProfile(), name);
    }

    private void closeLoadedSessions() {
        if (cpuSession != null) {
            closeSessionQuietly(cpuSession);
            cpuSession = null;
        }
        if (gpuSession != null) {
            closeSessionQuietly(gpuSession);
            gpuSession = null;
        }
    }

    private void deleteOptimizedCacheFile(Path optimizedModelPath) {
        try {
            Files.deleteIfExists(optimizedModelPath);
        } catch (Exception deleteException) {
            LOG.warn("Failed to delete optimized cache '{}' for '{}': {}",
                    optimizedModelPath, name, deleteException.getMessage());
        }
    }

    /**
     * Resolves a deterministic cache file path for an optimized model.
     */
    private Path resolveOptimizedModelPath(Path sourceModelPath) {
        String expectedHash = ModelAssetManager.assetSha256(sourceModelPath.getFileName().toString());
        if (expectedHash == null || expectedHash.length() < 16) {
            throw new IllegalStateException("No manifest identity for ONNX model: " + sourceModelPath.getFileName());
        }
        String runtimeVersionTag = sanitizeFileComponent(resolveOnnxRuntimeVersionTag());
        String optimizedFileName = name + "-" + runtimeVersionTag + "-" + expectedHash.substring(0, 16) + ".onnx";
        return ModelAssetManager.resolveAssetPath(OPTIMIZED_MODELS_DIR_NAME).resolve(optimizedFileName);
    }

    private static String sanitizeFileComponent(String value) {
        String sanitized = value.replaceAll("[^a-zA-Z0-9._-]", "_");
        return sanitized.isBlank() ? "unknown" : sanitized;
    }

    /**
     * Returns the ONNX Runtime version used as part of the optimization cache key.
     */
    private static String resolveOnnxRuntimeVersionTag() {
        Package onnxRuntimePackage = OrtEnvironment.class.getPackage();
        String implementationVersion = onnxRuntimePackage == null ? null : onnxRuntimePackage.getImplementationVersion();
        return implementationVersion == null ? "unknown" : implementationVersion;
    }

    /**
     * Run the model with a flat float array for each named input.
     * Each entry in {@code inputs} is (name, float[] data, long[] shape).
     *
     * @return the output tensor as a flat float array
     */
    public float[] run(Object[][] inputs) {
        if (cpuSession != null) {
            return runWithSession(cpuSession, inputs);
        }
        if (gpuSession != null) {
            synchronized (GPU_SLOT_LOCK) {
                releaseOnDemandGpuSlot();
                return runWithSession(gpuSession, inputs);
            }
        }
        synchronized (GPU_SLOT_LOCK) {
            claimGpuSlot();
            return runWithSession(activeGpuSession, inputs);
        }
    }

    /** Convenience: run with x, noise_labels, and optional cond tensors. */
    public float[] runModel(float[] x, long[] xShape,
                            float[] noiseLabels,
                            float[][] condInputs, long[][] condShapes) {
        PerformanceTelemetry.recordInference(name);
        int nCond = condInputs == null ? 0 : condInputs.length;
        Object[][] inputs = new Object[2 + nCond][3];
        inputs[0] = new Object[]{"x", x, xShape};
        inputs[1] = new Object[]{"noise_labels", noiseLabels, new long[]{noiseLabels.length}};
        for (int i = 0; i < nCond; i++)
            inputs[2 + i] = new Object[]{"cond_" + i, condInputs[i], condShapes[i]};
        return run(inputs);
    }


    /** Releases an offloaded model before a resident session runs. Must hold GPU_SLOT_LOCK. */
    private static void releaseOnDemandGpuSlot() {
        if (activeGpuSession == null) return;
        LOG.debug("Evicting on-demand GPU model '{}' before resident inference",
                gpuSlotHolder != null ? gpuSlotHolder.name : "?");
        closeSessionQuietly(activeGpuSession);
        activeGpuSession = null;
        gpuSlotHolder = null;
    }

    /**
     * Evicts the current GPU session if this model doesn't hold the slot,
     * then creates a fresh GPU session from the model file on disk.
     * Must be called under GPU_SLOT_LOCK.
     */
    private void claimGpuSlot() {
        if (gpuSlotHolder == this) return;

        if (activeGpuSession != null) {
            LOG.debug("Evicting '{}' from GPU, loading '{}'",
                    gpuSlotHolder != null ? gpuSlotHolder.name : "?", name);
            closeSessionQuietly(activeGpuSession);
            activeGpuSession = null;
            gpuSlotHolder = null;
        }

        try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            addGpuProvider(opts);
            try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.SESSION_CREATION)) {
                activeGpuSession = env.createSession(sessionModelPath.toAbsolutePath().toString(), opts);
            }
            gpuSlotHolder = this;
            PerformanceTelemetry.recordSessionSwitch(name);
            LOG.debug("GPU session ready for '{}' from file ({} KB)", name, sessionModelSizeBytes / 1024);
        } catch (OrtException e) {
            throw new RuntimeException("Failed to create GPU session for: " + name, e);
        }
    }

    private static void addGpuProvider(OrtSession.SessionOptions opts) throws OrtException {
        boolean gpuRequired = "gpu".equals(TerrainDiffusionConfig.inferenceDevice());
        boolean added = false;

        try (OrtCUDAProviderOptions cudaOpts = new OrtCUDAProviderOptions(0)) {
            // Only grow the BFC arena by exactly what is needed, never pre-allocate.
            cudaOpts.add("arena_extend_strategy", "kSameAsRequested");
            // Heuristic: fast startup, no exhaustive benchmarking, workspace-efficient.
            cudaOpts.add("cudnn_conv_algo_search", "HEURISTIC");
            cudaOpts.add("do_copy_in_default_stream", "1");
            opts.addCUDA(cudaOpts);
            added = true;
            setResolvedProviderOnce("CUDA");
        } catch (Throwable t) {
            if (cudaWarnLoggedOnce.compareAndSet(false, true)) {
                LOG.warn("CUDA not available: {} - {}. This is expected if you are not using a CUDA build.",
                        t.getClass().getSimpleName(), t.getMessage());
            }
        }

        if (!added) {
            try {
                opts.addDirectML(0);
                added = true;
                setResolvedProviderOnce("DirectML");
            } catch (Throwable t) {
                if (dmlWarnLoggedOnce.compareAndSet(false, true)) {
                    LOG.warn("DirectML not available: {} - {}. This is expected if you are not using a DirectML build.",
                            t.getClass().getSimpleName(), t.getMessage());
                }
            }
        }

        if (!added) {
            try {
                // ENABLE_ON_SUBGRAPH: allow CoreML to handle partial graphs with CPU fallback
                // for unsupported ops, maximising GPU utilisation without requiring full-graph support.
                opts.addCoreML(EnumSet.of(CoreMLFlags.ENABLE_ON_SUBGRAPH));
                added = true;
                setResolvedProviderOnce("CoreML");
            } catch (Throwable t) {
                if (coremlWarnLoggedOnce.compareAndSet(false, true)) {
                    LOG.warn("CoreML not available: {} - {}. This is expected on non-macOS platforms.",
                            t.getClass().getSimpleName(), t.getMessage());
                }
            }
        }
        if (gpuRequired && !added) {
            throw new OrtException(
                    "inference.device=gpu but no GPU provider (CUDA, DirectML, CoreML) is available. " +
                    "Use the appropriate build for your platform or set inference.device=cpu.");
        }
        if (!added) {
            setResolvedProviderOnce("CPU");
            if (noGpuWarnLoggedOnce.compareAndSet(false, true)) {
                LOG.warn("No GPU provider loaded. Check drivers and that the mod jar is the GPU build.");
            }
        }
    }

    private static float[] runWithSession(OrtSession session, Object[][] inputs) {
        Map<String, OnnxTensor> feed = new LinkedHashMap<>();
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        try {
            for (Object[] inp : inputs) {
                feed.put((String) inp[0],
                        OnnxTensor.createTensor(env, FloatBuffer.wrap((float[]) inp[1]), (long[]) inp[2]));
            }
            try (OrtSession.Result result = session.run(feed)) {
                OnnxTensor output = (OnnxTensor) result.get(0);
                FloatBuffer buf = output.getFloatBuffer();
                float[] out = new float[buf.remaining()];
                buf.get(out);
                return out;
            }
        } catch (OrtException e) {
            throw new RuntimeException("ONNX inference failed", e);
        } finally {
            for (OnnxTensor tensor : feed.values()) {
                tensor.close();
            }
            feed.clear();
        }
    }

    private static void closeSessionQuietly(OrtSession session) {
        try {
            session.close();
        } catch (OrtException ignored) {
            // Best effort cleanup only.
        }
    }

    @Override
    public void close() {
        synchronized (GPU_SLOT_LOCK) {
            if (gpuSlotHolder == this && activeGpuSession != null) {
                closeSessionQuietly(activeGpuSession);
                activeGpuSession = null;
                gpuSlotHolder = null;
            }
        }
        if (cpuSession != null) {
            closeSessionQuietly(cpuSession);
            cpuSession = null;
        }
        if (gpuSession != null) {
            closeSessionQuietly(gpuSession);
            gpuSession = null;
        }
    }
}
