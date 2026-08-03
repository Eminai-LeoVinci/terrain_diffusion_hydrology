package com.github.xandergos.terraindiffusionmc.pipeline;

import com.google.gson.Gson;
import com.google.gson.reflect.TypeToken;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceStage;
import com.github.xandergos.terraindiffusionmc.performance.PerformanceTelemetry;
import com.github.xandergos.terraindiffusionmc.platform.PlatformPaths;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.lang.reflect.Type;
import java.net.ConnectException;
import java.net.HttpURLConnection;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.UnknownHostException;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Properties;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Ensures model assets exist locally and match the pinned manifest identity. */
public final class ModelAssetManager {
    private static final Logger LOG = LoggerFactory.getLogger(ModelAssetManager.class);
    private static final String MANIFEST_RESOURCE_PATH = "/model-assets-manifest.json";
    private static final long PROGRESS_LOG_THRESHOLD_BYTES = 100L * 1024L * 1024L;
    private static final Gson GSON = new Gson();
    private static final Type MANIFEST_TYPE = new TypeToken<ModelAssetManifest>() {}.getType();
    private static final ExecutorService ASSET_EXECUTOR = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "terrain-diffusion-assets");
        thread.setDaemon(true);
        return thread;
    });

    private static volatile ModelAssetManifest manifest;
    private static volatile CompletableFuture<Void> preparation;

    private ModelAssetManager() {
    }

    /** Starts validation/download work on a daemon thread and returns immediately. */
    public static synchronized CompletableFuture<Void> prepareAssetsAsync() {
        CompletableFuture<Void> current = preparation;
        if (current != null) return current;
        preparation = CompletableFuture.runAsync(ModelAssetManager::prepareAssets, ASSET_EXECUTOR);
        return preparation;
    }

    /** Waits for the shared asynchronous preparation task. */
    public static void ensureAssetsReady() {
        try {
            prepareAssetsAsync().join();
        } catch (CompletionException exception) {
            Throwable cause = exception.getCause();
            if (cause instanceof RuntimeException runtimeException) throw runtimeException;
            throw new IllegalStateException("Failed to prepare terrain diffusion model assets", cause);
        }
    }

    public static Path resolveAssetPath(String fileName) {
        return PlatformPaths.modelDir().resolve(fileName);
    }

    /** Expected manifest SHA-256, used as a stable identity without re-reading a multi-gigabyte model. */
    public static String assetSha256(String fileName) {
        ManifestAsset asset = loadManifest().assets.get(fileName);
        return asset == null ? null : asset.sha256;
    }

    /** Stable identity for the pinned revision and every manifest entry. */
    public static String modelFingerprint() {
        ModelAssetManifest loaded = loadManifest();
        MessageDigest digest = createSha256Digest();
        updateUtf8(digest, loaded.repositorySlug);
        updateUtf8(digest, loaded.revision);
        List<Map.Entry<String, ManifestAsset>> entries = new ArrayList<>(loaded.assets.entrySet());
        entries.sort(Map.Entry.comparingByKey());
        boolean includeLocalIdentity = TerrainDiffusionConfig.modelValidationMode()
                == TerrainDiffusionConfig.ModelValidationMode.NONE;
        for (Map.Entry<String, ManifestAsset> entry : entries) {
            updateUtf8(digest, entry.getKey());
            updateUtf8(digest, entry.getValue().sha256);
            updateUtf8(digest, Long.toString(entry.getValue().sizeBytes));
            if (includeLocalIdentity) {
                Path localPath = resolveAssetPath(entry.getKey());
                try {
                    updateUtf8(digest, Long.toString(Files.size(localPath)));
                    updateUtf8(digest, Long.toString(Files.getLastModifiedTime(localPath).toMillis()));
                } catch (IOException exception) {
                    updateUtf8(digest, "missing");
                }
            }
        }
        return toHex(digest.digest()).substring(0, 24);
    }

    private static void prepareAssets() {
        try {
            Path modelDirectory = PlatformPaths.modelDir();
            Files.createDirectories(modelDirectory);
            ModelAssetManifest loadedManifest = loadManifest();
            String offlineHelpUrl = buildOfflineHelpUrl(loadedManifest);
            TerrainDiffusionConfig.ModelValidationMode validationMode = TerrainDiffusionConfig.modelValidationMode();
            LOG.info("Preparing terrain diffusion model assets in {} (validation={})",
                    modelDirectory, validationMode.name().toLowerCase());
            for (Map.Entry<String, ManifestAsset> entry : loadedManifest.assets.entrySet()) {
                ensureSingleAsset(modelDirectory.resolve(entry.getKey()), entry.getValue(),
                        loadedManifest.revision, offlineHelpUrl, validationMode);
            }
            LOG.info("Terrain diffusion model assets ready");
        } catch (RuntimeException runtimeException) {
            synchronized (ModelAssetManager.class) {
                preparation = null;
            }
            throw runtimeException;
        } catch (Exception exception) {
            synchronized (ModelAssetManager.class) {
                preparation = null;
            }
            throw new IllegalStateException("Failed to prepare terrain diffusion model assets", exception);
        }
    }

    private static void ensureSingleAsset(
            Path localAssetPath,
            ManifestAsset metadata,
            String revision,
            String offlineHelpUrl,
            TerrainDiffusionConfig.ModelValidationMode validationMode
    ) throws IOException, InterruptedException {
        Path validationPath = validationSidecar(localAssetPath);
        if (Files.isRegularFile(localAssetPath)) {
            long size = Files.size(localAssetPath);
            if (size == metadata.sizeBytes) {
                if (validationMode == TerrainDiffusionConfig.ModelValidationMode.NONE) {
                    LOG.info("Using model asset '{}' without hash validation", localAssetPath.getFileName());
                    return;
                }
                long modifiedMillis = Files.getLastModifiedTime(localAssetPath).toMillis();
                if (validationMode == TerrainDiffusionConfig.ModelValidationMode.FAST
                        && validationSidecarMatches(validationPath, metadata, size, modifiedMillis)) {
                    LOG.info("Model asset '{}' identity verified from cached metadata", localAssetPath.getFileName());
                    return;
                }
                String existingHash;
                try (PerformanceTelemetry.Scope ignored = PerformanceTelemetry.stage(PerformanceStage.ASSET_VALIDATION)) {
                    existingHash = sha256Hex(localAssetPath);
                }
                if (existingHash.equalsIgnoreCase(metadata.sha256)) {
                    writeValidationSidecar(validationPath, metadata, size, modifiedMillis);
                    LOG.info("Model asset '{}' verified", localAssetPath.getFileName());
                    return;
                }
                LOG.warn("Model asset '{}' hash mismatch. Re-downloading pinned revision.",
                        localAssetPath.getFileName());
            } else {
                LOG.warn("Model asset '{}' has size {} but {} was expected. Re-downloading.",
                        localAssetPath.getFileName(), size, metadata.sizeBytes);
            }
            Files.deleteIfExists(localAssetPath);
            Files.deleteIfExists(validationPath);
        }
        downloadAndVerifyAsset(localAssetPath, metadata, revision, offlineHelpUrl);
    }

    private static void downloadAndVerifyAsset(Path localAssetPath, ManifestAsset metadata,
                                               String revision, String offlineHelpUrl)
            throws IOException, InterruptedException {
        try (PerformanceTelemetry.Scope ignoredDownload = PerformanceTelemetry.stage(PerformanceStage.ASSET_DOWNLOAD)) {
            Path temporaryAssetPath = localAssetPath.resolveSibling(localAssetPath.getFileName() + ".tmp");
            HttpClient httpClient = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build();
            HttpRequest request = HttpRequest.newBuilder(URI.create(metadata.url)).GET().build();
            try {
                Files.deleteIfExists(temporaryAssetPath);
                LOG.info("Downloading model asset '{}' ({})",
                        localAssetPath.getFileName(), humanReadableBytes(metadata.sizeBytes));
                HttpResponse<InputStream> response = httpClient.send(request, HttpResponse.BodyHandlers.ofInputStream());
                int statusCode = response.statusCode();
                if (statusCode < HttpURLConnection.HTTP_OK || statusCode >= HttpURLConnection.HTTP_MULT_CHOICE) {
                    throw new IllegalStateException("Failed to download model asset from " + metadata.url
                            + " (HTTP " + statusCode + ")");
                }

                MessageDigest digest = createSha256Digest();
                long downloadedBytes;
                try (InputStream responseStream = response.body();
                     OutputStream fileOutputStream = Files.newOutputStream(temporaryAssetPath)) {
                    downloadedBytes = copyWithProgress(responseStream, fileOutputStream,
                            localAssetPath.getFileName().toString(), metadata.sizeBytes, digest);
                }
                if (downloadedBytes != metadata.sizeBytes) {
                    throw new IllegalStateException("Size mismatch for " + localAssetPath.getFileName()
                            + ": expected " + metadata.sizeBytes + " but got " + downloadedBytes);
                }
                String downloadedHash = toHex(digest.digest());
                if (!downloadedHash.equalsIgnoreCase(metadata.sha256)) {
                    throw new IllegalStateException("SHA-256 mismatch for " + localAssetPath.getFileName()
                            + ". Expected " + metadata.sha256 + " but got " + downloadedHash);
                }

                moveAtomically(temporaryAssetPath, localAssetPath);
                long modifiedMillis = Files.getLastModifiedTime(localAssetPath).toMillis();
                writeValidationSidecar(validationSidecar(localAssetPath), metadata,
                        downloadedBytes, modifiedMillis);
                LOG.info("Downloaded and verified model asset '{}'", localAssetPath.getFileName());
            } catch (Exception exception) {
                Files.deleteIfExists(temporaryAssetPath);
                if (isOfflineError(exception)) {
                    throw new IllegalStateException(
                            "Terrain Diffusion models are missing and must be downloaded while online. "
                                    + "Connect to the internet and restart Minecraft. Direct download: "
                                    + offlineHelpUrl + " (revision " + revision + ")",
                            exception);
                }
                if (exception instanceof IOException ioException) throw ioException;
                if (exception instanceof InterruptedException interruptedException) throw interruptedException;
                throw new IllegalStateException("Failed downloading model asset: "
                        + localAssetPath.getFileName(), exception);
            }
        }
    }

    private static boolean validationSidecarMatches(Path sidecar, ManifestAsset metadata,
                                                    long size, long modifiedMillis) {
        if (!Files.isRegularFile(sidecar)) return false;
        Properties properties = new Properties();
        try (InputStream in = Files.newInputStream(sidecar)) {
            properties.load(in);
            return metadata.sha256.equalsIgnoreCase(properties.getProperty("sha256", ""))
                    && Long.toString(size).equals(properties.getProperty("size"))
                    && Long.toString(modifiedMillis).equals(properties.getProperty("last_modified"));
        } catch (IOException exception) {
            return false;
        }
    }

    private static void writeValidationSidecar(Path sidecar, ManifestAsset metadata,
                                               long size, long modifiedMillis) {
        Path temporary = sidecar.resolveSibling(sidecar.getFileName() + ".tmp");
        Properties properties = new Properties();
        properties.setProperty("sha256", metadata.sha256);
        properties.setProperty("size", Long.toString(size));
        properties.setProperty("last_modified", Long.toString(modifiedMillis));
        try {
            Files.createDirectories(sidecar.getParent());
            try (OutputStream out = Files.newOutputStream(temporary)) {
                properties.store(out, "Terrain Diffusion model validation cache");
            }
            moveAtomically(temporary, sidecar);
        } catch (IOException exception) {
            LOG.debug("Could not persist validation metadata for {}: {}", sidecar, exception.getMessage());
            try {
                Files.deleteIfExists(temporary);
            } catch (IOException ignored) {
                // Best effort cleanup.
            }
        }
    }

    private static Path validationSidecar(Path assetPath) {
        return assetPath.resolveSibling(assetPath.getFileName() + ".validated.properties");
    }

    private static ModelAssetManifest loadManifest() {
        ModelAssetManifest loaded = manifest;
        if (loaded != null) return loaded;
        synchronized (ModelAssetManager.class) {
            loaded = manifest;
            if (loaded != null) return loaded;
            try (InputStream stream = ModelAssetManager.class.getResourceAsStream(MANIFEST_RESOURCE_PATH);
                 InputStreamReader reader = new InputStreamReader(Objects.requireNonNull(stream), StandardCharsets.UTF_8)) {
                loaded = GSON.fromJson(reader, MANIFEST_TYPE);
                if (loaded == null || loaded.assets == null || loaded.assets.isEmpty()) {
                    throw new IllegalStateException("Model asset manifest is empty: " + MANIFEST_RESOURCE_PATH);
                }
                manifest = loaded;
                return loaded;
            } catch (Exception exception) {
                throw new IllegalStateException("Failed to load model asset manifest from "
                        + MANIFEST_RESOURCE_PATH, exception);
            }
        }
    }

    private static boolean isOfflineError(Exception exception) {
        Throwable current = exception;
        while (current != null) {
            if (current instanceof ConnectException
                    || current instanceof UnknownHostException
                    || current instanceof SocketTimeoutException) return true;
            current = current.getCause();
        }
        return false;
    }

    private static String buildOfflineHelpUrl(ModelAssetManifest loadedManifest) {
        return "https://huggingface.co/" + loadedManifest.repositorySlug
                + "/tree/" + loadedManifest.revision;
    }

    private static long copyWithProgress(InputStream input, OutputStream output, String fileName,
                                         long expectedSizeBytes, MessageDigest digest) throws IOException {
        boolean logProgress = expectedSizeBytes >= PROGRESS_LOG_THRESHOLD_BYTES;
        byte[] buffer = new byte[256 * 1024];
        long downloadedBytes = 0L;
        int nextProgressPercent = 10;
        int count;
        while ((count = input.read(buffer)) != -1) {
            output.write(buffer, 0, count);
            digest.update(buffer, 0, count);
            downloadedBytes += count;
            if (logProgress && expectedSizeBytes > 0L) {
                int completedPercent = (int) ((downloadedBytes * 100L) / expectedSizeBytes);
                while (completedPercent >= nextProgressPercent && nextProgressPercent <= 100) {
                    LOG.info("Downloading '{}'... {}% ({}/{})", fileName, nextProgressPercent,
                            humanReadableBytes(downloadedBytes), humanReadableBytes(expectedSizeBytes));
                    nextProgressPercent += 10;
                }
            }
        }
        if (!logProgress) {
            LOG.info("Downloading '{}'... {} downloaded", fileName, humanReadableBytes(downloadedBytes));
        }
        return downloadedBytes;
    }

    private static String sha256Hex(Path path) throws IOException {
        MessageDigest digest = createSha256Digest();
        try (InputStream fileStream = Files.newInputStream(path);
             DigestInputStream digestInputStream = new DigestInputStream(fileStream, digest)) {
            byte[] buffer = new byte[1024 * 1024];
            while (digestInputStream.read(buffer) != -1) {
                // DigestInputStream updates the digest.
            }
        }
        return toHex(digest.digest());
    }

    private static MessageDigest createSha256Digest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException exception) {
            throw new IllegalStateException("SHA-256 algorithm unavailable", exception);
        }
    }

    private static void updateUtf8(MessageDigest digest, String value) {
        if (value != null) digest.update(value.getBytes(StandardCharsets.UTF_8));
        digest.update((byte) 0);
    }

    private static String toHex(byte[] digestBytes) {
        char[] chars = new char[digestBytes.length * 2];
        char[] alphabet = "0123456789abcdef".toCharArray();
        for (int index = 0; index < digestBytes.length; index++) {
            int value = digestBytes[index] & 0xFF;
            chars[index * 2] = alphabet[value >>> 4];
            chars[index * 2 + 1] = alphabet[value & 0x0F];
        }
        return new String(chars);
    }

    private static void moveAtomically(Path source, Path target) throws IOException {
        try {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException ignored) {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static String humanReadableBytes(long byteCount) {
        if (byteCount < 1024L) return byteCount + " B";
        double kibibytes = byteCount / 1024.0;
        if (kibibytes < 1024.0) return String.format("%.1f KiB", kibibytes);
        double mebibytes = kibibytes / 1024.0;
        if (mebibytes < 1024.0) return String.format("%.1f MiB", mebibytes);
        return String.format("%.2f GiB", mebibytes / 1024.0);
    }

    private static final class ModelAssetManifest {
        String repositorySlug;
        String revision;
        Map<String, ManifestAsset> assets;
    }

    private static final class ManifestAsset {
        String sha256;
        long sizeBytes;
        String url;
    }
}
