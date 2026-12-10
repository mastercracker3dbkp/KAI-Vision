package cl.mc3d.kai.vision;

import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Locale;
import java.util.Properties;

/**
 * Small persistent cache for expensive numerical/performance authority gates.
 *
 * A decision is valid only for the exact model snapshot, CUDA device/driver,
 * implementation id and gate configuration used to build the fingerprint.
 * Set -Dkai.vision.gate.persist=false to disable persistence or
 * -Dkai.vision.gate.refresh=true to force a fresh gate for the current run.
 */
final class KAIVisionGateProfile {
    private static final Object LOCK = new Object();
    private static final String PREFIX = "kai.vision.gate.";

    private KAIVisionGateProfile() { }

    static String buildKey(String family, Path modelPath, String device, int driver,
                           String implementation, String config) {
        String model = "";
        try {
            Path p = modelPath.toAbsolutePath().normalize();
            model = p + "|size=" + Files.size(p) + "|mtime=" + Files.getLastModifiedTime(p).toMillis();
        } catch (Throwable t) {
            model = String.valueOf(modelPath);
        }
        String raw = family + "|" + implementation + "|" + model + "|device=" + safe(device)
                + "|driver=" + driver + "|java=" + System.getProperty("java.version", "")
                + "|arch=" + System.getProperty("os.arch", "") + "|" + safe(config);
        return PREFIX + family.toLowerCase(Locale.ROOT) + "." + sha256(raw);
    }

    static String shortId(String key) {
        if (key == null || key.isBlank()) return "-";
        int p = key.lastIndexOf('.');
        String s = p >= 0 ? key.substring(p + 1) : key;
        return s.length() <= 12 ? s : s.substring(0, 12);
    }

    static String load(String key) {
        if (!enabled() || refreshRequested() || key == null || key.isBlank()) return "UNKNOWN";
        synchronized (LOCK) {
            try {
                Path f = profilePath();
                if (!Files.isRegularFile(f)) return "UNKNOWN";
                Properties p = new Properties();
                try (InputStream in = Files.newInputStream(f)) { p.load(in); }
                return normalizeDecision(p.getProperty(key));
            } catch (Throwable ignored) {
                return "UNKNOWN";
            }
        }
    }

    static void store(String key, String decision) {
        if (!enabled() || key == null || key.isBlank()) return;
        String d = normalizeDecision(decision);
        if (d.equals("UNKNOWN")) return;
        synchronized (LOCK) {
            try {
                Path f = profilePath();
                Path parent = f.getParent();
                if (parent != null) Files.createDirectories(parent);
                Properties p = new Properties();
                if (Files.isRegularFile(f)) {
                    try (InputStream in = Files.newInputStream(f)) { p.load(in); }
                }
                p.setProperty(key, d);
                p.setProperty(key + ".updated", Long.toString(System.currentTimeMillis()));
                Path tmp = f.resolveSibling(f.getFileName().toString() + ".tmp");
                try (OutputStream out = Files.newOutputStream(tmp)) {
                    p.store(out, "Phoenix/KAI persistent vision authority gates");
                }
                try {
                    Files.move(tmp, f, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                } catch (AtomicMoveNotSupportedException ex) {
                    Files.move(tmp, f, StandardCopyOption.REPLACE_EXISTING);
                }
            } catch (Throwable t) {
                System.out.println("[KAI-VISION-GATE-CACHE] persistFailed=true reason=" + oneLine(t));
            }
        }
    }

    static boolean refreshRequested() {
        return Boolean.parseBoolean(System.getProperty("kai.vision.gate.refresh", "false"));
    }

    private static boolean enabled() {
        return Boolean.parseBoolean(System.getProperty("kai.vision.gate.persist", "true"));
    }

    private static Path profilePath() {
        String configured = System.getProperty("kai.vision.gate.profile", "").trim();
        if (!configured.isEmpty()) return Path.of(configured).toAbsolutePath().normalize();
        return cl.mc3d.kai.KAIHome.getCacheHome().resolve("vision-performance.properties")
                .toAbsolutePath().normalize();
    }

    private static String normalizeDecision(String s) {
        if (s == null) return "UNKNOWN";
        String d = s.trim().toUpperCase(Locale.ROOT);
        return d.equals("PROMOTED") || d.equals("REJECTED") ? d : "UNKNOWN";
    }

    private static String safe(String s) { return s == null ? "" : s.replace('\n', ' ').replace('\r', ' '); }

    private static String sha256(String s) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            return HexFormat.of().formatHex(md.digest(s.getBytes(StandardCharsets.UTF_8)));
        } catch (Exception e) {
            return Integer.toHexString(s.hashCode());
        }
    }

    private static String oneLine(Throwable t) {
        Throwable r=t; while(r.getCause()!=null) r=r.getCause();
        return (r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');
    }
}
