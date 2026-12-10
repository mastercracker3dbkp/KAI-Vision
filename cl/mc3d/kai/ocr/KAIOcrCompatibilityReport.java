package cl.mc3d.kai.ocr;

import cl.mc3d.kai.face.KAIOnnxLite;
import cl.mc3d.kai.vision.KAIYoloOnnxModel;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Static compatibility + optional real-image runtime certification for external
 * PaddleOCR ONNX resources. This is intentionally general-purpose: Document,
 * Screen, RAG and Vehicle/LPR consume the same OCR core.
 */
public final class KAIOcrCompatibilityReport {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final String POLICY = "CUDA_FIRST_CPU_FALLBACK";

    private KAIOcrCompatibilityReport() { }

    public static Report inspect(KAIOcrConfiguration configuration) {
        KAIOcrConfiguration.Validation validation = configuration.validate();
        ModelReport detector = inspectModel("DETECTOR", configuration.detectorModel());
        ModelReport recognizer = inspectModel("RECOGNIZER", configuration.recognizerModel());
        ModelReport orientation = inspectModel("ORIENTATION", configuration.orientationModel());
        DictionaryReport dictionary = inspectDictionary(configuration);
        String family = detectFamily(configuration, detector, recognizer);

        boolean modelsCompatible = recognizer.compatible()
                && (configuration.detectorModel() == null || detector.compatible())
                && (configuration.orientationModel() == null || orientation.compatible());
        boolean staticReady = validation.valid() && modelsCompatible;

        ArrayList<String> warnings = new ArrayList<>(validation.warnings());
        if (!recognizer.unsupportedOps().isEmpty()) warnings.add("recognizer unsupported ops=" + recognizer.unsupportedOps());
        if (!detector.unsupportedOps().isEmpty()) warnings.add("detector unsupported ops=" + detector.unsupportedOps());
        if (!orientation.unsupportedOps().isEmpty()) warnings.add("orientation unsupported ops=" + orientation.unsupportedOps());
        if (dictionary.entries() == 0) warnings.add("dictionary is empty/not configured; recognizer charset fallback will be used");
        Path effectiveRecConfig = configuration.externalConfig() != null ? configuration.externalConfig() : KAIPaddleOcrBackend.companionConfig(configuration.recognizerModel());
        if (effectiveRecConfig != null && !isProperties(effectiveRecConfig)) {
            warnings.add("Paddle model metadata source=" + effectiveRecConfig + " (auto-discovery enabled)");
            warnings.addAll(paddleConfigHints(effectiveRecConfig, configuration.dictionary()));
        }
        return new Report(staticReady, family, detector, recognizer, orientation, dictionary,
                List.copyOf(validation.errors()), List.copyOf(warnings), null, POLICY, BUILD);
    }

    public static Report certify(KAIOcrConfiguration configuration, BufferedImage image, KAIOcrProfile profile) {
        Report base = inspect(configuration);
        if (!base.staticReady()) return base.withRuntime(new RuntimeReport(false, "NOT_RUN_STATIC_INCOMPATIBLE", "", 0, 0, 0, 0, 0, false, false));
        if (image == null) return base.withRuntime(new RuntimeReport(false, "NOT_RUN_NO_IMAGE", "", 0, 0, 0, 0, 0, false, false));

        long start = System.nanoTime();
        try (KAIPaddleOcrBackend backend = new KAIPaddleOcrBackend(configuration)) {
            KAIOcrBackend.Status status = backend.status();
            if (!status.runtimeReady()) {
                return base.withRuntime(new RuntimeReport(false, "RUNTIME_NOT_READY", status.detail(), 0, 0, 0, 0, ms(start), false, false));
            }
            KAIOcrResult result = backend.recognize(image, profile == null ? KAIOcrProfile.GENERAL : profile);
            String route = result.executionRoute();
            String u = route.toUpperCase(Locale.ROOT);
            boolean cuda = u.contains("CUDA");
            boolean cpu = u.contains("CPU");
            RuntimeReport rr = new RuntimeReport(true, "PASS", route, result.regions().size(),
                    result.detectionMs(), result.orientationMs(), result.recognitionMs(), result.totalMs(),
                    cuda, cpu && !cuda);
            return base.withRuntime(rr);
        } catch (Throwable t) {
            Throwable r = t;
            while (r.getCause() != null) r = r.getCause();
            return base.withRuntime(new RuntimeReport(false, "FAILED", oneLine(r), 0, 0, 0, 0, ms(start), false, false));
        }
    }

    private static ModelReport inspectModel(String role, Path path) {
        if (path == null) return new ModelReport(role, null, false, role.equals("RECOGNIZER") ? false : true,
                "NOT_CONFIGURED", 0, Map.of(), Map.of(), List.of(), List.of(), "");
        if (!Files.isRegularFile(path)) return new ModelReport(role, path, false, false, "MISSING", 0,
                Map.of(), Map.of(), List.of(), List.of(), "file not found");
        try {
            KAIOnnxLite.Model model = KAIOnnxLite.load(path);
            LinkedHashMap<String,Integer> ops = new LinkedHashMap<>();
            LinkedHashSet<String> unsupported = new LinkedHashSet<>();
            LinkedHashSet<String> domains = new LinkedHashSet<>();
            for (KAIOnnxLite.Node node : model.graph.nodes) {
                ops.merge(node.opType, 1, Integer::sum);
                if (!KAIYoloOnnxModel.supportsOperation(node.opType)) unsupported.add(node.opType);
                if (node.domain != null && !node.domain.isBlank() && !"ai.onnx".equals(node.domain)) domains.add(node.domain);
            }
            boolean compatible = unsupported.isEmpty() && domains.isEmpty();
            String status = compatible ? "SUPPORTED" : "UNSUPPORTED_OPERATORS";
            return new ModelReport(role, path, true, compatible, status, model.graph.nodes.size(),
                    Collections.unmodifiableMap(ops), Collections.unmodifiableMap(new LinkedHashMap<>(model.opsets)),
                    List.copyOf(unsupported), List.copyOf(domains), model.summary());
        } catch (Throwable t) {
            return new ModelReport(role, path, true, false, "PARSE_FAILED", 0, Map.of(), Map.of(), List.of(), List.of(), oneLine(t));
        }
    }

    private static DictionaryReport inspectDictionary(KAIOcrConfiguration configuration) {
        Path path = configuration.dictionary();
        if (path != null && Files.isRegularFile(path)) {
            try {
                List<String> lines = Files.readAllLines(path, StandardCharsets.UTF_8);
                ArrayList<String> entries = new ArrayList<>();
                for (String line : lines) {
                    String q = line.replace("\uFEFF", "");
                    if (!q.isEmpty()) entries.add(q);
                }
                return new DictionaryReport(path, entries.size(), true, List.copyOf(entries.subList(0, Math.min(12, entries.size()))));
            } catch (IOException e) {
                return new DictionaryReport(path, 0, false, List.of());
            }
        }
        ArrayList<Path> configs = new ArrayList<>();
        if (configuration.externalConfig() != null && Files.isRegularFile(configuration.externalConfig())) configs.add(configuration.externalConfig());
        Path auto = KAIPaddleOcrBackend.companionConfig(configuration.recognizerModel());
        if (auto != null && !configs.contains(auto)) configs.add(auto);
        for (Path cfg : configs) {
            List<String> embedded = KAIPaddleOcrBackend.parseCharacterDictionary(cfg);
            if (!embedded.isEmpty()) return new DictionaryReport(cfg, embedded.size(), true, List.copyOf(embedded.subList(0, Math.min(12, embedded.size()))));
            Path referenced = KAIPaddleOcrBackend.referencedDictionary(cfg);
            if (referenced != null && Files.isRegularFile(referenced)) {
                try {
                    List<String> entries = Files.readAllLines(referenced, StandardCharsets.UTF_8).stream().filter(q -> !q.isEmpty()).toList();
                    return new DictionaryReport(referenced, entries.size(), true, List.copyOf(entries.subList(0, Math.min(12, entries.size()))));
                } catch (IOException ignored) { }
            }
        }
        Path companion = KAIPaddleOcrBackend.companionDictionary(configuration.recognizerModel());
        if (companion != null) {
            try {
                List<String> entries = Files.readAllLines(companion, StandardCharsets.UTF_8).stream().map(q -> q.replace("\uFEFF", "")).filter(q -> !q.isEmpty()).toList();
                return new DictionaryReport(companion, entries.size(), true, List.copyOf(entries.subList(0, Math.min(12, entries.size()))));
            } catch (IOException ignored) { }
        }
        return new DictionaryReport(null, 0, false, List.of());
    }

    private static List<String> paddleConfigHints(Path path, Path selectedDictionary) {
        if (path == null || !Files.isRegularFile(path)) return List.of();
        ArrayList<String> out = new ArrayList<>();
        try {
            for (String line : Files.readAllLines(path, StandardCharsets.UTF_8)) {
                String s = line.trim();
                if (s.startsWith("character_dict_path:")) {
                    String value = s.substring(s.indexOf(':') + 1).trim().replace("\"", "").replace("'", "");
                    if (selectedDictionary == null) out.add("Paddle config references character_dict_path=" + value + "; select it with Dictionary... for deterministic Java runtime loading");
                } else if (s.startsWith("rec_image_shape:") || s.startsWith("image_shape:")) {
                    out.add("Paddle preprocessing hint detected: " + s);
                } else if (s.startsWith("use_space_char:") || s.startsWith("thresh:") || s.startsWith("box_thresh:") || s.startsWith("unclip_ratio:") || s.startsWith("label_list:")) {
                    out.add("Paddle config hint detected: " + s);
                }
            }
        } catch (Exception e) { out.add("Could not inspect external Paddle config: " + oneLine(e)); }
        return List.copyOf(out);
    }

    private static String detectFamily(KAIOcrConfiguration c, ModelReport detector, ModelReport recognizer) {
        StringBuilder text = new StringBuilder();
        addName(text, c.detectorModel()); addName(text, c.recognizerModel()); addName(text, c.orientationModel()); addName(text, c.externalConfig());
        LinkedHashSet<Path> configs = new LinkedHashSet<>();
        if (c.externalConfig() != null) configs.add(c.externalConfig());
        Path detCfg = KAIPaddleOcrBackend.companionConfig(c.detectorModel()); if (detCfg != null) configs.add(detCfg);
        Path recCfg = KAIPaddleOcrBackend.companionConfig(c.recognizerModel()); if (recCfg != null) configs.add(recCfg);
        Path oriCfg = KAIPaddleOcrBackend.companionConfig(c.orientationModel()); if (oriCfg != null) configs.add(oriCfg);
        for (Path cfg : configs) if (Files.isRegularFile(cfg)) {
            try { text.append(' ').append(Files.readString(cfg, StandardCharsets.UTF_8)); } catch (Exception ignored) { }
        }
        String s = text.toString().toLowerCase(Locale.ROOT);
        if (s.contains("pp-ocrv6") || s.contains("ppocrv6")) return "PP-OCRv6";
        if (s.contains("pp-ocrv5") || s.contains("ppocrv5")) return "PP-OCRv5";
        if (s.contains("pp-ocrv4") || s.contains("ppocrv4")) return "PP-OCRv4";
        if (s.contains("pp-ocrv3") || s.contains("ppocrv3")) return "PP-OCRv3";
        if (detector.operations().containsKey("Sigmoid") && detector.operations().containsKey("Resize")) return "PADDLE_DB_FAMILY";
        if (recognizer.operations().containsKey("LayerNormalization") && recognizer.operations().containsKey("MatMul")) return "PADDLE_SVTR_FAMILY";
        return "PADDLE_OCR_ONNX_GENERIC";
    }

    private static void addName(StringBuilder b, Path p) { if (p != null) b.append(' ').append(p.getFileName()); }
    private static boolean isProperties(Path p) { return p != null && p.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".properties"); }
    private static double ms(long start) { return (System.nanoTime() - start) / 1e6; }
    private static String oneLine(Throwable t) { return (t.getClass().getSimpleName()+": "+String.valueOf(t.getMessage())).replace('\n',' ').replace('\r',' '); }

    public record ModelReport(String role, Path path, boolean present, boolean compatible, String status,
                              int nodes, Map<String,Integer> operations, Map<String,Long> opsets,
                              List<String> unsupportedOps, List<String> customDomains, String detail) { }
    public record DictionaryReport(Path path, int entries, boolean readable, List<String> sample) { }
    public record RuntimeReport(boolean executed, String status, String route, int regions,
                                double detectionMs, double orientationMs, double recognitionMs, double totalMs,
                                boolean cudaObserved, boolean cpuOnlyObserved) { }

    public record Report(boolean staticReady, String family, ModelReport detector, ModelReport recognizer,
                         ModelReport orientation, DictionaryReport dictionary, List<String> errors,
                         List<String> warnings, RuntimeReport runtime, String policy, String build) {
        public Report withRuntime(RuntimeReport r) {
            return new Report(staticReady, family, detector, recognizer, orientation, dictionary, errors, warnings, r, policy, build);
        }
        public String format() {
            StringBuilder b = new StringBuilder();
            b.append("KAI OCR Paddle compatibility/certification ").append(build).append('\n');
            b.append("purpose=GENERAL\nfamily=").append(family).append("\npolicy=").append(policy).append('\n');
            b.append("staticReady=").append(staticReady).append('\n');
            appendModel(b, detector); appendModel(b, recognizer); appendModel(b, orientation);
            b.append("dictionary.entries=").append(dictionary.entries()).append(" readable=").append(dictionary.readable()).append(" sample=").append(dictionary.sample()).append('\n');
            for (String w : warnings) b.append("WARNING: ").append(w).append('\n');
            for (String e : errors) b.append("ERROR: ").append(e).append('\n');
            if (runtime != null) {
                b.append("runtime.executed=").append(runtime.executed()).append('\n');
                b.append("runtime.status=").append(runtime.status()).append('\n');
                b.append("runtime.route=").append(runtime.route()).append('\n');
                b.append("runtime.regions=").append(runtime.regions()).append('\n');
                b.append(String.format(Locale.ROOT, "runtime.detector.ms=%.3f%n", runtime.detectionMs()));
                b.append(String.format(Locale.ROOT, "runtime.orientation.ms=%.3f%n", runtime.orientationMs()));
                b.append(String.format(Locale.ROOT, "runtime.recognition.ms=%.3f%n", runtime.recognitionMs()));
                b.append(String.format(Locale.ROOT, "runtime.total.ms=%.3f%n", runtime.totalMs()));
                b.append("runtime.cudaObserved=").append(runtime.cudaObserved()).append('\n');
                b.append("runtime.cpuOnlyObserved=").append(runtime.cpuOnlyObserved()).append('\n');
            }
            return b.toString();
        }
        private static void appendModel(StringBuilder b, ModelReport m) {
            String p = m.path() == null ? "NONE" : m.path().toString();
            b.append(m.role().toLowerCase(Locale.ROOT)).append(".path=").append(p).append('\n');
            b.append(m.role().toLowerCase(Locale.ROOT)).append(".status=").append(m.status()).append(" compatible=").append(m.compatible()).append(" nodes=").append(m.nodes()).append('\n');
            if (!m.opsets().isEmpty()) b.append(m.role().toLowerCase(Locale.ROOT)).append(".opsets=").append(m.opsets()).append('\n');
            if (!m.operations().isEmpty()) b.append(m.role().toLowerCase(Locale.ROOT)).append(".ops=").append(m.operations()).append('\n');
            if (!m.unsupportedOps().isEmpty()) b.append(m.role().toLowerCase(Locale.ROOT)).append(".unsupportedOps=").append(m.unsupportedOps()).append('\n');
            if (!m.customDomains().isEmpty()) b.append(m.role().toLowerCase(Locale.ROOT)).append(".customDomains=").append(m.customDomains()).append('\n');
            if (!m.detail().isBlank() && !m.compatible()) b.append(m.role().toLowerCase(Locale.ROOT)).append(".detail=").append(m.detail()).append('\n');
        }
    }
}
