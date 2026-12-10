package cl.mc3d.kai.face;

import java.io.InputStream;
import java.net.URI;
import java.net.URL;
import java.nio.file.*;
import java.security.CodeSource;
import java.util.*;

/**
 * Locates small face-support data files robustly from IDEs, exploded class dirs,
 * application directories and packaged JAR resources. A JAR resource is copied
 * once to a temporary file because the existing cascade parser consumes Path.
 */
final class KAIFaceFileResourceLocator {
    private KAIFaceFileResourceLocator() { }

    static Path locate(String fileName, String property, String environment, String... extraRelativeCandidates) {
        LinkedHashSet<Path> candidates = new LinkedHashSet<>();
        addConfigured(candidates, System.getProperty(property));
        addConfigured(candidates, System.getenv(environment));

        addRelative(candidates, Path.of("."), fileName, extraRelativeCandidates);
        addRelative(candidates, Path.of(System.getProperty("user.dir", ".")), fileName, extraRelativeCandidates);

        // Locate beside the compiled classes/JAR and walk up a few project levels.
        try {
            CodeSource cs = KAIFaceFileResourceLocator.class.getProtectionDomain().getCodeSource();
            if (cs != null && cs.getLocation() != null) {
                URI uri = cs.getLocation().toURI();
                if ("file".equalsIgnoreCase(uri.getScheme())) {
                    Path code = Path.of(uri).toAbsolutePath().normalize();
                    Path base = Files.isDirectory(code) ? code : code.getParent();
                    addAncestors(candidates, base, fileName, extraRelativeCandidates, 6);
                }
            }
        } catch (Exception ignored) { }

        // IDE/build classpath entries (bin/, target/classes/, build/classes/...).
        String cp = System.getProperty("java.class.path", "");
        if (!cp.isBlank()) {
            for (String entry : cp.split(java.io.File.pathSeparator)) {
                if (entry == null || entry.isBlank()) continue;
                try {
                    Path p = Path.of(entry).toAbsolutePath().normalize();
                    Path base = Files.isDirectory(p) ? p : p.getParent();
                    addAncestors(candidates, base, fileName, extraRelativeCandidates, 5);
                } catch (RuntimeException ignored) { }
            }
        }

        String home = System.getProperty("user.home", "");
        if (!home.isBlank()) {
            candidates.add(Path.of(home, ".kai", "models", "face", fileName));
            candidates.add(Path.of(home, ".deepface", "weights", fileName));
        }

        for (Path p : candidates) {
            try {
                if (p != null && Files.isRegularFile(p)) return p.toAbsolutePath().normalize();
            } catch (Exception ignored) { }
        }

        // Finally search classpath/JAR resources. The root name is the important
        // case for the KAI distribution; the other paths support conventional builds.
        String[] resources = { fileName, "models/" + fileName, "face/" + fileName,
                "cl/mc3d/kai/face/" + fileName };
        ClassLoader cl = Thread.currentThread().getContextClassLoader();
        if (cl == null) cl = KAIFaceFileResourceLocator.class.getClassLoader();
        for (String resource : resources) {
            try {
                URL u = cl.getResource(resource);
                if (u == null) continue;
                if ("file".equalsIgnoreCase(u.getProtocol())) {
                    Path p = Path.of(u.toURI());
                    if (Files.isRegularFile(p)) return p.toAbsolutePath().normalize();
                }
                try (InputStream in = u.openStream()) {
                    String suffix = fileName.contains(".") ? fileName.substring(fileName.lastIndexOf('.')) : ".dat";
                    Path tmp = Files.createTempFile("kai-face-", suffix);
                    Files.copy(in, tmp, StandardCopyOption.REPLACE_EXISTING);
                    tmp.toFile().deleteOnExit();
                    return tmp.toAbsolutePath().normalize();
                }
            } catch (Exception ignored) { }
        }

        // V6.32.0: final build-independent fallback. The official cascade XML
        // is embedded in Java source as compressed classifier data so javac-only
        // and IDE builds cannot lose the detector because resources were not copied.
        return KAIEmbeddedHaarResources.materialize(fileName);
    }

    private static void addConfigured(Set<Path> out, String value) {
        if (value == null || value.isBlank()) return;
        try { out.add(Path.of(value.trim())); } catch (RuntimeException ignored) { }
    }

    private static void addAncestors(Set<Path> out, Path start, String fileName, String[] extras, int levels) {
        Path p = start;
        for (int i = 0; p != null && i <= levels; i++, p = p.getParent()) addRelative(out, p, fileName, extras);
    }

    private static void addRelative(Set<Path> out, Path base, String fileName, String[] extras) {
        if (base == null) return;
        out.add(base.resolve(fileName));
        out.add(base.resolve("models").resolve(fileName));
        out.add(base.resolve("model").resolve(fileName));
        out.add(base.resolve("resources").resolve(fileName));
        out.add(base.resolve("src").resolve("main").resolve("resources").resolve(fileName));
        if (extras != null) for (String r : extras) {
            if (r == null || r.isBlank()) continue;
            try { out.add(base.resolve(r)); } catch (RuntimeException ignored) { }
        }
    }
}
