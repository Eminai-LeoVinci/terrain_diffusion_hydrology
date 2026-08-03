package com.github.xandergos.terraindiffusionmc.performance;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.platform.PlatformPaths;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * Low-overhead performance instrumentation for terrain generation.
 *
 * <p>Nested traces are supported. A hydrology tile generated while serving a region contributes to both summaries.
 * Stage events never emit individual log lines; only completed traces are serialized.</p>
 */
public final class PerformanceTelemetry {
    private static final Logger LOG = LoggerFactory.getLogger(PerformanceTelemetry.class);
    private static final Runtime RUNTIME = Runtime.getRuntime();
    private static final PerformanceStage[] STAGES = PerformanceStage.values();
    private static final LongAdder[] GLOBAL_STAGE_NANOS = adders(STAGES.length);
    private static final LongAdder[] GLOBAL_STAGE_CALLS = adders(STAGES.length);
    private static final LongAdder GLOBAL_INFERENCES = new LongAdder();
    private static final LongAdder GLOBAL_SESSION_SWITCHES = new LongAdder();
    private static final ConcurrentHashMap<String, LongAdder> GLOBAL_INFERENCE_BY_MODEL = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String, CacheCounters> GLOBAL_CACHE = new ConcurrentHashMap<>();
    private static final ThreadLocal<Deque<Trace>> TRACE_STACK = ThreadLocal.withInitial(ArrayDeque::new);
    private static final ConcurrentHashMap<Long, Trace> ACTIVE_TRACES = new ConcurrentHashMap<>();
    private static final AtomicLong TRACE_IDS = new AtomicLong();
    private static final AtomicBoolean SAMPLER_STARTED = new AtomicBoolean();
    private static final AtomicBoolean VRAM_PROBE_DISABLED = new AtomicBoolean();
    private static final AtomicBoolean REPORT_WRITE_WARNING = new AtomicBoolean();
    private static final Object REPORT_FILE_LOCK = new Object();
    private static final TickWindow TICKS = new TickWindow(4096);
    private static final com.sun.management.ThreadMXBean THREAD_MX_BEAN = resolveThreadMxBean();

    private PerformanceTelemetry() {
    }

    public static Scope stage(PerformanceStage stage) {
        if (!TerrainDiffusionConfig.performanceTelemetryEnabled()) {
            return Scope.NOOP;
        }
        return new Scope(stage, System.nanoTime());
    }

    public static TraceScope beginTrace(String kind, long seed, int i0, int j0,
                                        int height, int width, int scale) {
        if (!TerrainDiffusionConfig.performanceTelemetryEnabled()) {
            return TraceScope.NOOP;
        }
        ensureSamplerStarted();
        Trace trace = new Trace(TRACE_IDS.incrementAndGet(), kind, seed, i0, j0, height, width, scale);
        TRACE_STACK.get().addLast(trace);
        ACTIVE_TRACES.put(trace.id, trace);
        trace.observeHeap(usedHeapBytes());
        return new TraceScope(trace);
    }

    public static void recordInference(String modelName) {
        if (!TerrainDiffusionConfig.performanceTelemetryEnabled()) return;
        GLOBAL_INFERENCES.increment();
        GLOBAL_INFERENCE_BY_MODEL.computeIfAbsent(normalizeId(modelName), ignored -> new LongAdder()).increment();
        forEachTrace(trace -> trace.recordInference(modelName));
    }

    public static void recordSessionSwitch(String modelName) {
        if (!TerrainDiffusionConfig.performanceTelemetryEnabled()) return;
        GLOBAL_SESSION_SWITCHES.increment();
        forEachTrace(trace -> trace.recordSessionSwitch(modelName));
    }

    public static void recordCache(String cacheName, boolean hit) {
        if (!TerrainDiffusionConfig.performanceTelemetryEnabled()) return;
        String id = normalizeId(cacheName);
        GLOBAL_CACHE.computeIfAbsent(id, ignored -> new CacheCounters()).record(hit);
        forEachTrace(trace -> trace.recordCache(id, hit));
    }

    public static void recordServerTick(long elapsedNanos) {
        if (TerrainDiffusionConfig.performanceTelemetryEnabled() && elapsedNanos > 0L) {
            TICKS.add(elapsedNanos);
        }
    }

    public static String globalSnapshotJson() {
        StringBuilder json = new StringBuilder(1024);
        json.append('{');
        field(json, "type", "global_snapshot");
        comma(json); field(json, "timestamp", Instant.now().toString());
        comma(json); field(json, "inferences", GLOBAL_INFERENCES.sum());
        comma(json); field(json, "session_switches", GLOBAL_SESSION_SWITCHES.sum());
        comma(json); json.append("\"stages\":");
        appendStageMap(json, GLOBAL_STAGE_NANOS, GLOBAL_STAGE_CALLS);
        comma(json); json.append("\"inference_by_model\":");
        appendAdderMap(json, GLOBAL_INFERENCE_BY_MODEL);
        comma(json); json.append("\"cache\":");
        appendCacheMap(json, GLOBAL_CACHE);
        json.append('}');
        return json.toString();
    }

    public static void writeGlobalSnapshot(Path output) throws IOException {
        Path parent = output.toAbsolutePath().normalize().getParent();
        if (parent != null) Files.createDirectories(parent);
        Files.writeString(output, globalSnapshotJson() + System.lineSeparator(), StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE);
    }

    private static void ensureSamplerStarted() {
        if (!SAMPLER_STARTED.compareAndSet(false, true)) return;
        ScheduledExecutorService sampler = Executors.newSingleThreadScheduledExecutor(runnable -> {
            Thread thread = new Thread(runnable, "terrain-diffusion-performance-sampler");
            thread.setDaemon(true);
            return thread;
        });
        long heapInterval = TerrainDiffusionConfig.performanceHeapSampleIntervalMillis();
        sampler.scheduleAtFixedRate(PerformanceTelemetry::sampleHeap, 0L, heapInterval, TimeUnit.MILLISECONDS);
        if (TerrainDiffusionConfig.performanceVramSamplingEnabled()) {
            long vramInterval = TerrainDiffusionConfig.performanceVramSampleIntervalMillis();
            sampler.scheduleAtFixedRate(PerformanceTelemetry::sampleVram, 0L, vramInterval, TimeUnit.MILLISECONDS);
        }
    }

    private static void sampleHeap() {
        if (ACTIVE_TRACES.isEmpty()) return;
        long used = usedHeapBytes();
        for (Trace trace : ACTIVE_TRACES.values()) trace.observeHeap(used);
    }

    private static void sampleVram() {
        if (ACTIVE_TRACES.isEmpty() || VRAM_PROBE_DISABLED.get()) return;
        long usedMib = queryProcessVramMib();
        if (usedMib < 0L) {
            VRAM_PROBE_DISABLED.set(true);
            return;
        }
        for (Trace trace : ACTIVE_TRACES.values()) trace.observeVram(usedMib);
    }

    private static long queryProcessVramMib() {
        long pid = ProcessHandle.current().pid();
        try {
            Process process = new ProcessBuilder(
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits")
                    .redirectErrorStream(true)
                    .start();
            if (!process.waitFor(3L, TimeUnit.SECONDS)) {
                process.destroyForcibly();
                return -1L;
            }
            String output = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            long total = 0L;
            boolean found = false;
            for (String line : output.split("\\R")) {
                String[] parts = line.trim().split(",");
                if (parts.length < 2 || !parts[0].trim().equals(Long.toString(pid))) continue;
                total += Long.parseLong(parts[1].trim());
                found = true;
            }
            return found ? total : 0L;
        } catch (Exception ignored) {
            return -1L;
        }
    }

    private static void forEachTrace(java.util.function.Consumer<Trace> consumer) {
        Deque<Trace> traces = TRACE_STACK.get();
        if (traces.isEmpty()) return;
        for (Trace trace : traces) consumer.accept(trace);
    }

    private static void recordStage(PerformanceStage stage, long elapsedNanos) {
        int index = stage.ordinal();
        GLOBAL_STAGE_NANOS[index].add(elapsedNanos);
        GLOBAL_STAGE_CALLS[index].increment();
        forEachTrace(trace -> trace.recordStage(index, elapsedNanos));
    }

    private static void closeTrace(Trace trace) {
        Deque<Trace> stack = TRACE_STACK.get();
        if (!stack.isEmpty() && stack.peekLast() == trace) {
            stack.removeLast();
        } else {
            stack.remove(trace);
        }
        if (stack.isEmpty()) TRACE_STACK.remove();
        ACTIVE_TRACES.remove(trace.id);
        trace.observeHeap(usedHeapBytes());
        trace.finish();
        String json = trace.toJson();
        LOG.info("TD_PERF {}", json);
        appendReport(json);
    }

    private static void appendReport(String json) {
        if (!TerrainDiffusionConfig.performanceReportFileEnabled()) return;
        try {
            Path reportPath = PlatformPaths.gameDir().resolve(TerrainDiffusionConfig.performanceReportFile()).normalize();
            synchronized (REPORT_FILE_LOCK) {
                Path parent = reportPath.getParent();
                if (parent != null) Files.createDirectories(parent);
                Files.writeString(reportPath, json + System.lineSeparator(), StandardCharsets.UTF_8,
                        StandardOpenOption.CREATE, StandardOpenOption.APPEND, StandardOpenOption.WRITE);
            }
        } catch (Exception exception) {
            if (REPORT_WRITE_WARNING.compareAndSet(false, true)) {
                LOG.warn("Could not write terrain performance report: {}", exception.getMessage());
            }
        }
    }

    private static long usedHeapBytes() {
        return RUNTIME.totalMemory() - RUNTIME.freeMemory();
    }

    private static com.sun.management.ThreadMXBean resolveThreadMxBean() {
        java.lang.management.ThreadMXBean bean = ManagementFactory.getThreadMXBean();
        if (!(bean instanceof com.sun.management.ThreadMXBean extended)) return null;
        if (!extended.isThreadAllocatedMemorySupported()) return null;
        try {
            if (!extended.isThreadAllocatedMemoryEnabled()) extended.setThreadAllocatedMemoryEnabled(true);
            return extended;
        } catch (RuntimeException ignored) {
            return null;
        }
    }

    private static long currentThreadAllocatedBytes() {
        if (THREAD_MX_BEAN == null) return -1L;
        long value = THREAD_MX_BEAN.getThreadAllocatedBytes(Thread.currentThread().getId());
        return Math.max(-1L, value);
    }

    private static GcSnapshot gcSnapshot() {
        long collections = 0L;
        long millis = 0L;
        for (GarbageCollectorMXBean bean : ManagementFactory.getGarbageCollectorMXBeans()) {
            long count = bean.getCollectionCount();
            long time = bean.getCollectionTime();
            if (count > 0L) collections += count;
            if (time > 0L) millis += time;
        }
        return new GcSnapshot(collections, millis);
    }

    private static LongAdder[] adders(int count) {
        LongAdder[] values = new LongAdder[count];
        for (int index = 0; index < count; index++) values[index] = new LongAdder();
        return values;
    }

    private static String normalizeId(String value) {
        if (value == null || value.isBlank()) return "unknown";
        return value.trim().toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9_.-]+", "_");
    }

    private static void appendStageMap(StringBuilder json, LongAdder[] nanos, LongAdder[] calls) {
        json.append('{');
        for (int index = 0; index < STAGES.length; index++) {
            if (index > 0) json.append(',');
            quote(json, STAGES[index].id());
            json.append(":{\"ms\":").append(formatMillis(nanos[index].sum()))
                    .append(",\"calls\":").append(calls[index].sum()).append('}');
        }
        json.append('}');
    }

    private static void appendStageMap(StringBuilder json, long[] nanos, long[] calls) {
        json.append('{');
        for (int index = 0; index < STAGES.length; index++) {
            if (index > 0) json.append(',');
            quote(json, STAGES[index].id());
            json.append(":{\"ms\":").append(formatMillis(nanos[index]))
                    .append(",\"calls\":").append(calls[index]).append('}');
        }
        json.append('}');
    }

    private static void appendAdderMap(StringBuilder json, Map<String, LongAdder> values) {
        json.append('{');
        boolean first = true;
        for (Map.Entry<String, LongAdder> entry : new java.util.TreeMap<>(values).entrySet()) {
            if (!first) json.append(',');
            first = false;
            quote(json, entry.getKey());
            json.append(':').append(entry.getValue().sum());
        }
        json.append('}');
    }

    private static void appendLongMap(StringBuilder json, Map<String, Long> values) {
        json.append('{');
        boolean first = true;
        for (Map.Entry<String, Long> entry : new java.util.TreeMap<>(values).entrySet()) {
            if (!first) json.append(',');
            first = false;
            quote(json, entry.getKey());
            json.append(':').append(entry.getValue());
        }
        json.append('}');
    }

    private static void appendCacheMap(StringBuilder json, Map<String, CacheCounters> caches) {
        json.append('{');
        boolean first = true;
        for (Map.Entry<String, CacheCounters> entry : new java.util.TreeMap<>(caches).entrySet()) {
            if (!first) json.append(',');
            first = false;
            quote(json, entry.getKey());
            CacheCounters counters = entry.getValue();
            json.append(":{\"hits\":").append(counters.hits.sum())
                    .append(",\"misses\":").append(counters.misses.sum()).append('}');
        }
        json.append('}');
    }

    private static void appendTraceCacheMap(StringBuilder json, Map<String, long[]> caches) {
        json.append('{');
        boolean first = true;
        for (Map.Entry<String, long[]> entry : new java.util.TreeMap<>(caches).entrySet()) {
            if (!first) json.append(',');
            first = false;
            quote(json, entry.getKey());
            long[] values = entry.getValue();
            json.append(":{\"hits\":").append(values[0])
                    .append(",\"misses\":").append(values[1]).append('}');
        }
        json.append('}');
    }

    private static String formatMillis(long nanos) {
        return String.format(Locale.ROOT, "%.3f", nanos / 1_000_000.0);
    }

    private static void comma(StringBuilder json) {
        json.append(',');
    }

    private static void field(StringBuilder json, String name, String value) {
        quote(json, name);
        json.append(':');
        quote(json, value);
    }

    private static void field(StringBuilder json, String name, long value) {
        quote(json, name);
        json.append(':').append(value);
    }

    private static void field(StringBuilder json, String name, double value) {
        quote(json, name);
        json.append(':').append(String.format(Locale.ROOT, "%.3f", value));
    }

    private static void quote(StringBuilder json, String value) {
        json.append('"');
        for (int index = 0; index < value.length(); index++) {
            char ch = value.charAt(index);
            switch (ch) {
                case '"' -> json.append("\\\"");
                case '\\' -> json.append("\\\\");
                case '\n' -> json.append("\\n");
                case '\r' -> json.append("\\r");
                case '\t' -> json.append("\\t");
                default -> {
                    if (ch < 0x20) json.append(String.format("\\u%04x", (int) ch));
                    else json.append(ch);
                }
            }
        }
        json.append('"');
    }

    public static final class Scope implements AutoCloseable {
        private static final Scope NOOP = new Scope(null, 0L);
        private final PerformanceStage stage;
        private final long startNanos;
        private boolean closed;

        private Scope(PerformanceStage stage, long startNanos) {
            this.stage = stage;
            this.startNanos = startNanos;
        }

        @Override
        public void close() {
            if (closed || stage == null) return;
            closed = true;
            recordStage(stage, Math.max(0L, System.nanoTime() - startNanos));
        }
    }

    public static final class TraceScope implements AutoCloseable {
        private static final TraceScope NOOP = new TraceScope(null);
        private final Trace trace;
        private boolean closed;

        private TraceScope(Trace trace) {
            this.trace = trace;
        }

        public void tag(String key, String value) {
            if (trace != null) trace.tags.put(normalizeId(key), value == null ? "" : value);
        }

        public void tag(String key, long value) {
            if (trace != null) trace.tags.put(normalizeId(key), Long.toString(value));
        }

        @Override
        public void close() {
            if (closed || trace == null) return;
            closed = true;
            closeTrace(trace);
        }
    }

    private static final class Trace {
        private final long id;
        private final String kind;
        private final long seed;
        private final int i0;
        private final int j0;
        private final int height;
        private final int width;
        private final int scale;
        private final long startNanos = System.nanoTime();
        private final long startAllocatedBytes = currentThreadAllocatedBytes();
        private final GcSnapshot startGc = gcSnapshot();
        private final long[] stageNanos = new long[STAGES.length];
        private final long[] stageCalls = new long[STAGES.length];
        private final Map<String, Long> inferenceByModel = new LinkedHashMap<>();
        private final Map<String, long[]> caches = new LinkedHashMap<>();
        private final Map<String, String> tags = new LinkedHashMap<>();
        private final AtomicLong heapPeakBytes = new AtomicLong();
        private final AtomicLong vramPeakMib = new AtomicLong(-1L);
        private long inferences;
        private long sessionSwitches;
        private long elapsedNanos;
        private long allocatedBytes;
        private long gcCollections;
        private long gcPauseMillis;
        private double tickP95Millis;

        private Trace(long id, String kind, long seed, int i0, int j0, int height, int width, int scale) {
            this.id = id;
            this.kind = normalizeId(kind);
            this.seed = seed;
            this.i0 = i0;
            this.j0 = j0;
            this.height = height;
            this.width = width;
            this.scale = scale;
        }

        private void recordStage(int index, long nanos) {
            stageNanos[index] += nanos;
            stageCalls[index]++;
        }

        private void recordInference(String modelName) {
            inferences++;
            inferenceByModel.merge(normalizeId(modelName), 1L, Long::sum);
        }

        private void recordSessionSwitch(String modelName) {
            sessionSwitches++;
            tags.put("last_session_model", normalizeId(modelName));
        }

        private void recordCache(String cacheName, boolean hit) {
            long[] counters = caches.computeIfAbsent(cacheName, ignored -> new long[2]);
            counters[hit ? 0 : 1]++;
        }

        private void observeHeap(long usedBytes) {
            heapPeakBytes.accumulateAndGet(usedBytes, Math::max);
        }

        private void observeVram(long usedMib) {
            vramPeakMib.accumulateAndGet(usedMib, Math::max);
        }

        private void finish() {
            elapsedNanos = Math.max(0L, System.nanoTime() - startNanos);
            long endAllocated = currentThreadAllocatedBytes();
            allocatedBytes = startAllocatedBytes >= 0L && endAllocated >= startAllocatedBytes
                    ? endAllocated - startAllocatedBytes : -1L;
            GcSnapshot endGc = gcSnapshot();
            gcCollections = Math.max(0L, endGc.collections - startGc.collections);
            gcPauseMillis = Math.max(0L, endGc.millis - startGc.millis);
            tickP95Millis = TICKS.percentileMillis(0.95);
        }

        private String toJson() {
            StringBuilder json = new StringBuilder(2048);
            json.append('{');
            field(json, "type", "terrain_performance");
            comma(json); field(json, "timestamp", Instant.now().toString());
            comma(json); field(json, "kind", kind);
            comma(json); field(json, "trace_id", id);
            comma(json); field(json, "seed", Long.toString(seed));
            comma(json); field(json, "i0", i0);
            comma(json); field(json, "j0", j0);
            comma(json); field(json, "height", height);
            comma(json); field(json, "width", width);
            comma(json); field(json, "scale", scale);
            comma(json); field(json, "elapsed_ms", elapsedNanos / 1_000_000.0);
            double chunks = Math.max(0.0, ((double) height * width) / 256.0);
            double seconds = elapsedNanos / 1_000_000_000.0;
            comma(json); field(json, "equivalent_chunks", chunks);
            comma(json); field(json, "chunks_per_second", seconds > 0.0 ? chunks / seconds : 0.0);
            comma(json); field(json, "heap_peak_bytes", heapPeakBytes.get());
            comma(json); field(json, "allocated_bytes", allocatedBytes);
            comma(json); field(json, "gc_collections", gcCollections);
            comma(json); field(json, "gc_pause_ms", gcPauseMillis);
            comma(json); field(json, "vram_peak_mib", vramPeakMib.get());
            comma(json); field(json, "server_mspt_p95", tickP95Millis);
            comma(json); field(json, "inferences", inferences);
            comma(json); field(json, "session_switches", sessionSwitches);
            comma(json); json.append("\"stages\":"); appendStageMap(json, stageNanos, stageCalls);
            comma(json); json.append("\"inference_by_model\":"); appendLongMap(json, inferenceByModel);
            comma(json); json.append("\"cache\":"); appendTraceCacheMap(json, caches);
            comma(json); json.append("\"tags\":{");
            boolean first = true;
            for (Map.Entry<String, String> entry : tags.entrySet()) {
                if (!first) json.append(',');
                first = false;
                quote(json, entry.getKey());
                json.append(':');
                quote(json, entry.getValue());
            }
            json.append("}}");
            return json.toString();
        }
    }

    private static final class CacheCounters {
        private final LongAdder hits = new LongAdder();
        private final LongAdder misses = new LongAdder();

        private void record(boolean hit) {
            (hit ? hits : misses).increment();
        }
    }

    private record GcSnapshot(long collections, long millis) {
    }

    private static final class TickWindow {
        private final long[] values;
        private int size;
        private int next;

        private TickWindow(int capacity) {
            this.values = new long[capacity];
        }

        private synchronized void add(long value) {
            values[next] = value;
            next = (next + 1) % values.length;
            if (size < values.length) size++;
        }

        private synchronized double percentileMillis(double percentile) {
            if (size == 0) return -1.0;
            long[] copy = new long[size];
            for (int index = 0; index < size; index++) {
                int source = (next - size + index + values.length) % values.length;
                copy[index] = values[source];
            }
            Arrays.sort(copy);
            int percentileIndex = (int) Math.ceil(percentile * copy.length) - 1;
            percentileIndex = Math.max(0, Math.min(copy.length - 1, percentileIndex));
            return copy[percentileIndex] / 1_000_000.0;
        }
    }
}
