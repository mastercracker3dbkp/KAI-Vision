package cl.mc3d.kai.face;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Locates an optional SCRFD ONNX model without bundling third-party weights. */
public final class KAIScrfdModelLocator {
    private static final String[] NAMES = {
            "scrfd_500m_bnkps_shape640x640.onnx", "scrfd_2.5g_bnkps_shape640x640.onnx",
            "scrfd_500m_bnkps.onnx", "scrfd_2.5g_bnkps.onnx",
            "scrfd_500m_shape640x640.onnx", "scrfd_2.5g_shape640x640.onnx",
            "det_500m.onnx", "det_2.5g.onnx", "det_10g.onnx"
    };
    private static final String[] INSIGHTFACE_PACKS = {"buffalo_l", "buffalo_s", "buffalo_sc", "antelopev2"};

    private KAIScrfdModelLocator() { }

    /** A diagnostic locator result used by Compare faces telemetry. */
    public record SearchReport(Path model, String source, int searchedCandidates, List<Path> searchedSample) {
        public SearchReport {
            source = source == null ? "NOT_FOUND" : source;
            searchedSample = searchedSample == null ? List.of() : List.copyOf(searchedSample);
        }
        public boolean found() { return model != null; }
    }

    private record Candidate(Path path, String source) { }

    public static Path locate() { return locate(null); }

    public static Path locateNear(Path referenceFile) {
        return diagnose(null, referenceFile).model();
    }

    public static Path locate(Path preferred) {
        return diagnose(preferred, null).model();
    }

    /**
     * V6.32.0 diagnostic lookup. Preferred selection wins, then property/env,
     * then a model adjacent to the supplied reference (normally SFace), followed
     * by the same conventional KAI/InsightFace/DeepFace locations used before.
     */
    public static SearchReport diagnose(Path preferred, Path referenceFile) {
        List<Candidate> raw = new ArrayList<>();
        add(raw, preferred, "UI_OR_CALLER_PREFERRED");
        add(raw, System.getProperty("kai.face.scrfd"), "SYSTEM_PROPERTY_kai.face.scrfd");
        add(raw, System.getenv("KAI_FACE_SCRFD"), "ENV_KAI_FACE_SCRFD");

        if (referenceFile != null) {
            try {
                Path dir = referenceFile.toAbsolutePath().normalize().getParent();
                if (dir != null) for (String n : NAMES) add(raw, dir.resolve(n), "NEAR_REFERENCE");
            } catch (RuntimeException ignored) { }
        }

        for (String n : NAMES) {
            add(raw, Path.of(n), "WORKING_DIRECTORY");
            add(raw, Path.of("models", n), "WORKING_DIRECTORY_MODELS");
            add(raw, Path.of("model", n), "WORKING_DIRECTORY_MODEL");
        }
        String home = System.getProperty("user.home");
        if (home != null && !home.isBlank()) {
            for (String n : NAMES) {
                add(raw, Path.of(home, ".kai", "models", n), "USER_HOME_KAI_MODELS");
                add(raw, Path.of(home, ".insightface", "models", n), "USER_HOME_INSIGHTFACE_MODELS");
                add(raw, Path.of(home, ".deepface", "weights", n), "USER_HOME_DEEPFACE_WEIGHTS");
                for (String pack : INSIGHTFACE_PACKS) {
                    add(raw, Path.of(home, ".insightface", "models", pack, n), "INSIGHTFACE_" + pack);
                }
            }
        }

        // Preserve insertion order while removing duplicate absolute paths.
        Map<String,Candidate> unique = new LinkedHashMap<>();
        for (Candidate c : raw) {
            try {
                Path p = c.path().toAbsolutePath().normalize();
                unique.putIfAbsent(p.toString(), new Candidate(p, c.source()));
            } catch (RuntimeException ignored) { }
        }

        List<Path> sample = new ArrayList<>();
        int searched = 0;
        for (Candidate c : unique.values()) {
            searched++;
            if (sample.size() < 12) sample.add(c.path());
            try {
                if (Files.isRegularFile(c.path())) return new SearchReport(c.path(), c.source(), searched, sample);
            } catch (RuntimeException ignored) { }
        }
        return new SearchReport(null, "NOT_FOUND", searched, sample);
    }

    private static void add(List<Candidate> out, Path p, String source) {
        if (p != null) out.add(new Candidate(p, source));
    }

    private static void add(List<Candidate> out, String value, String source) {
        if (value == null || value.isBlank()) return;
        try { out.add(new Candidate(Path.of(value.trim()), source)); } catch (RuntimeException ignored) { }
    }
}
