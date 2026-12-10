package cl.mc3d.kai.ocr;

import cl.mc3d.kai.KAIHome;
import cl.mc3d.kai.KAIConfiguration;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Properties;

/**
 * V6.32.0 shared OCR runtime bootstrap with application-lifetime model residency.
 *
 * General KAI consumers (Vehicle/ANPR, Document, RAG, Screen, etc.) use this
 * class to open the same OCR Core configuration.  The default bootstrap reads
 * the active instance config/kai-console.properties so Vehicle does not maintain a second OCR
 * model/configuration path.
 */
public final class KAIOcrRuntime implements AutoCloseable {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final String DEFAULT_CONFIG_FILE = KAIConfiguration.RUNTIME_CONFIG_FILE;

    private final KAIOcrConfiguration configuration;
    private final KAIOcrBackend backend;
    private final KAIOcrEngine engine;
    private final KAIOcrBackend.Status status;
    private final String source;
    private final AutoCloseable owner;
    private final boolean sharedLease;
    private final boolean sharedCacheHit;

    private static final Map<String, KAIOcrRuntime> SHARED = new LinkedHashMap<>();
    private static long sharedHits;
    private static long sharedMisses;

    private KAIOcrRuntime(KAIOcrConfiguration configuration,
                          KAIOcrBackend backend,
                          KAIOcrEngine engine,
                          KAIOcrBackend.Status status,
                          String source,
                          AutoCloseable owner) {
        this(configuration, backend, engine, status, source, owner, false, false);
    }

    private KAIOcrRuntime(KAIOcrConfiguration configuration,
                          KAIOcrBackend backend,
                          KAIOcrEngine engine,
                          KAIOcrBackend.Status status,
                          String source,
                          AutoCloseable owner,
                          boolean sharedLease,
                          boolean sharedCacheHit) {
        this.configuration = configuration;
        this.backend = backend;
        this.engine = engine;
        this.status = Objects.requireNonNull(status, "status");
        this.source = source == null ? "" : source;
        this.owner = owner;
        this.sharedLease = sharedLease;
        this.sharedCacheHit = sharedCacheHit;
    }

    /**
     * Open the saved OCR configuration through the application-lifetime shared pool.
     * Closing the returned lease does not unload the models; call clearShared() at process shutdown.
     */
    public static KAIOcrRuntime openSavedShared() {
        Path path = savedConfigurationPath();
        if (!Files.isRegularFile(path)) {
            return unavailable(null, "SAVED_PROPERTIES_NOT_FOUND:" + path, "saved-shared:" + path);
        }
        Properties p = new Properties();
        try (InputStream in = Files.newInputStream(path)) { p.load(in); }
        catch (IOException e) { return unavailable(null, "SAVED_PROPERTIES_READ_ERROR:" + oneLine(e), "saved-shared:" + path); }
        return openShared(fromProperties(p), "saved:" + path);
    }

    public static KAIOcrRuntime openShared(KAIOcrConfiguration configuration) {
        return openShared(configuration, "shared");
    }

    public static synchronized KAIOcrRuntime openShared(KAIOcrConfiguration configuration, String source) {
        if (configuration == null) return unavailable(null, "OCR_CONFIGURATION_NULL", source);
        String key = configuration.identity();
        KAIOcrRuntime owner = SHARED.get(key);
        boolean hit = owner != null && owner.ready();
        if (!hit) {
            if (owner != null) { try { owner.close(); } catch (Throwable ignored) { } SHARED.remove(key); }
            owner = open(configuration, "shared-owner:" + source);
            sharedMisses++;
            if (owner.ready()) SHARED.put(key, owner);
        } else {
            sharedHits++;
        }
        System.out.println("[KAI-OCR-RUNTIME-CACHE] hit=" + hit + " entries=" + SHARED.size()
                + " hits=" + sharedHits + " misses=" + sharedMisses + " build=" + BUILD);
        if (!owner.ready()) return owner;
        return new KAIOcrRuntime(owner.configuration, owner.backend, owner.engine, owner.status,
                source, null, true, hit);
    }

    /** Release all application-lifetime OCR models. Intended for orderly application shutdown/tests. */
    public static synchronized void clearShared() {
        int entries = SHARED.size();
        for (KAIOcrRuntime runtime : SHARED.values()) {
            try { runtime.close(); } catch (Throwable ignored) { }
        }
        SHARED.clear();
        System.out.println("[KAI-OCR-RUNTIME-CACHE] clear=true entries=" + entries + " build=" + BUILD);
    }

    public static synchronized String sharedStats() {
        return "entries=" + SHARED.size() + " hits=" + sharedHits + " misses=" + sharedMisses;
    }

    public static KAIOcrRuntime openSaved() {
        Path path = savedConfigurationPath();
        if (!Files.isRegularFile(path)) {
            return unavailable(null, "SAVED_PROPERTIES_NOT_FOUND:" + path, "saved:" + path);
        }
        Properties p = new Properties();
        try (InputStream in = Files.newInputStream(path)) {
            p.load(in);
        } catch (IOException e) {
            return unavailable(null, "SAVED_PROPERTIES_READ_ERROR:" + oneLine(e), "saved:" + path);
        }
        return open(fromProperties(p), "saved:" + path);
    }

    public static KAIOcrRuntime open(KAIOcrConfiguration configuration) {
        return open(configuration, "explicit");
    }

    public static KAIOcrRuntime open(KAIOcrConfiguration configuration, String source) {
        if (configuration == null) return unavailable(null, "OCR_CONFIGURATION_NULL", source);
        if (!KAIOcrConfiguration.DEFAULT_BACKEND.equalsIgnoreCase(configuration.backend())) {
            return unavailable(configuration, "UNSUPPORTED_OCR_BACKEND:" + configuration.backend(), source);
        }
        try {
            KAISharedOcrBackend shared = new KAISharedOcrBackend(configuration);
            KAIOcrBackend.Status st = shared.status();
            KAIOcrEngine engine = new KAIOcrEngine().register(shared).select(shared.id());
            return new KAIOcrRuntime(configuration, shared, engine, st, source, shared);
        } catch (Throwable t) {
            return unavailable(configuration, "OCR_RUNTIME_OPEN_ERROR:" + oneLine(t), source);
        }
    }

    /** Useful for subsystem integration tests and future non-Paddle OCR plugins. */
    public static KAIOcrRuntime fromBackend(KAIOcrBackend backend, String source) {
        Objects.requireNonNull(backend, "backend");
        KAIOcrBackend.Status st;
        try { st = backend.status(); }
        catch (Throwable t) { st = new KAIOcrBackend.Status(true, false, "STATUS_ERROR:" + oneLine(t)); }
        KAIOcrEngine engine = new KAIOcrEngine().register(backend).select(backend.id());
        AutoCloseable owner = backend instanceof AutoCloseable a ? a : null;
        return new KAIOcrRuntime(null, backend, engine, st, source, owner);
    }

    private static KAIOcrRuntime unavailable(KAIOcrConfiguration c, String detail, String source) {
        return new KAIOcrRuntime(c, null, null,
                new KAIOcrBackend.Status(false, false, detail + " build=" + BUILD), source, null);
    }

    public boolean ready() { return engine != null && status.runtimeReady(); }
    public KAIOcrEngine engine() {
        if (!ready()) throw new IllegalStateException("KAI OCR Core not ready: " + status.detail());
        return engine;
    }
    public KAIOcrBackend.Status status() { return status; }
    public KAIOcrConfiguration configuration() { return configuration; }
    public String source() { return source; }
    public String backendId() { return backend == null ? "NONE" : backend.id(); }
    public boolean sharedLease() { return sharedLease; }
    public boolean sharedCacheHit() { return sharedCacheHit; }
    public String identity() {
        return "source=" + source + "|backend=" + backendId()
                + "|ready=" + ready()
                + "|shared=" + sharedLease
                + "|config=" + (configuration == null ? "NONE" : configuration.identity());
    }

    public static Path savedConfigurationPath() {
        String override = System.getProperty("kai.console.config.path", "").trim();
        if (!override.isEmpty()) return Path.of(override).toAbsolutePath().normalize();
        return KAIHome.configFile(DEFAULT_CONFIG_FILE).toAbsolutePath().normalize();
    }

    public static KAIOcrConfiguration fromProperties(Properties p) {
        Objects.requireNonNull(p, "properties");
        return new KAIOcrConfiguration(
                value(p, "ocr.backend", KAIOcrConfiguration.DEFAULT_BACKEND),
                path(p, "ocr.paddle.detector.model"),
                path(p, "ocr.paddle.recognizer.model"),
                path(p, "ocr.paddle.orientation.model"),
                path(p, "ocr.paddle.config"),
                path(p, "ocr.paddle.dictionary"),
                path(p, "ocr.input.image"));
    }

    private static String value(Properties p, String key, String def) {
        String v = p.getProperty(key);
        return v == null || v.isBlank() ? def : v.trim();
    }
    private static Path path(Properties p, String key) {
        String v = p.getProperty(key);
        return v == null || v.isBlank() ? null : Path.of(v.trim()).toAbsolutePath().normalize();
    }
    private static String oneLine(Throwable t) {
        String s = t.getClass().getSimpleName() + ":" + String.valueOf(t.getMessage());
        return s.replace('\n', ' ').replace('\r', ' ');
    }

    @Override public void close() {
        if (sharedLease) return;
        if (owner != null) try { owner.close(); } catch (Exception ignored) { }
    }
}
