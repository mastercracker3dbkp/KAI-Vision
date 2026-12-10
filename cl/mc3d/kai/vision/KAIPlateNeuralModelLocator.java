package cl.mc3d.kai.vision;

import cl.mc3d.kai.KAIHome;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;

/**
 * V6.32.0 locator for optional neural ANPR detector/OCR ONNX models.
 * Explicit system properties win; otherwise a small deterministic set of KAI model roots is searched.
 */
public final class KAIPlateNeuralModelLocator {
    public record Result(Path detector,
                         Path ocr,
                         String detectorSource,
                         String ocrSource,
                         int searchedCandidates,
                         List<Path> sampleCandidates) {
        public Result {
            detector = normalizeExisting(detector);
            ocr = normalizeExisting(ocr);
            detectorSource = detectorSource == null ? "NONE" : detectorSource;
            ocrSource = ocrSource == null ? "NONE" : ocrSource;
            sampleCandidates = sampleCandidates == null ? List.of() : List.copyOf(sampleCandidates);
        }
        public boolean detectorFound() { return detector != null; }
        public boolean ocrFound() { return ocr != null; }
        public boolean anyFound() { return detectorFound() || ocrFound(); }
    }

    private static final String[] DETECTOR_NAMES = {
            "license_plate_detector.onnx", "plate_detector.onnx", "lp_detector.onnx",
            "yolox_plate.onnx", "yolov8_plate.onnx", "yolo11_plate.onnx", "anpr_detector.onnx"
    };
    private static final String[] OCR_NAMES = {
            "license_plate_ocr.onnx", "plate_ocr.onnx", "lprnet.onnx",
            "anpr_ocr.onnx", "plate_ctc.onnx", "lpr_ocr.onnx"
    };

    private KAIPlateNeuralModelLocator() { }

    public static Result locate() {
        ArrayList<Path> sample = new ArrayList<>();
        int[] searched = {0};

        Path detector = explicit("kai.vehicle.anpr.neural.detector.model");
        String detectorSource = detector == null ? "NONE" : "PROPERTY";
        Path ocr = explicit("kai.vehicle.anpr.neural.ocr.model");
        String ocrSource = ocr == null ? "NONE" : "PROPERTY";

        LinkedHashSet<Path> roots = roots();
        if (detector == null) {
            detector = find(roots, DETECTOR_NAMES, sample, searched);
            if (detector != null) detectorSource = "AUTO";
        }
        if (ocr == null) {
            ocr = find(roots, OCR_NAMES, sample, searched);
            if (ocr != null) ocrSource = "AUTO";
        }
        return new Result(detector, ocr, detectorSource, ocrSource, searched[0], sample);
    }

    private static Path explicit(String key) {
        String raw = System.getProperty(key, "").trim();
        if (raw.isEmpty()) return null;
        try {
            Path p = Path.of(raw).toAbsolutePath().normalize();
            return Files.isRegularFile(p) ? p : null;
        } catch (Throwable ignored) { return null; }
    }

    private static LinkedHashSet<Path> roots() {
        LinkedHashSet<Path> out = new LinkedHashSet<>();
        add(out, System.getProperty("user.dir"));
        out.add(KAIHome.getModelsHome().resolve("anpr").toAbsolutePath().normalize());
        out.add(KAIHome.getModelsHome().resolve("vision/anpr").toAbsolutePath().normalize());
        out.add(KAIHome.getModelsHome().resolve("vision").toAbsolutePath().normalize());
        out.add(KAIHome.getModelsHome().toAbsolutePath().normalize());
        out.add(KAIHome.getSharedModelsHome().resolve("anpr").toAbsolutePath().normalize());
        out.add(KAIHome.getSharedModelsHome().resolve("vision/anpr").toAbsolutePath().normalize());
        out.add(KAIHome.getSharedModelsHome().resolve("vision").toAbsolutePath().normalize());
        out.add(KAIHome.getSharedModelsHome().toAbsolutePath().normalize());
        // Non-destructive compatibility with the pre-instance layout.
        out.add(KAIHome.getBaseHome().resolve("models/anpr").toAbsolutePath().normalize());
        out.add(KAIHome.getBaseHome().resolve("models/vision/anpr").toAbsolutePath().normalize());
        out.add(KAIHome.getBaseHome().resolve("models/vision").toAbsolutePath().normalize());
        out.add(KAIHome.getBaseHome().resolve("models").toAbsolutePath().normalize());
        String extra = System.getProperty("kai.vehicle.anpr.neural.modelDir", "").trim();
        if (!extra.isEmpty()) add(out, extra);
        return out;
    }

    private static void add(LinkedHashSet<Path> out, String raw) {
        if (raw == null || raw.isBlank()) return;
        try { out.add(Path.of(raw).toAbsolutePath().normalize()); }
        catch (Throwable ignored) { }
    }

    private static Path find(LinkedHashSet<Path> roots, String[] names,
                             List<Path> sample, int[] searched) {
        for (Path root : roots) {
            for (String name : names) {
                Path p = root.resolve(name).toAbsolutePath().normalize();
                searched[0]++;
                if (sample.size() < 12) sample.add(p);
                if (Files.isRegularFile(p)) return p;
            }
        }
        return null;
    }

    static Path normalizeExisting(Path p) {
        if (p == null) return null;
        try {
            Path n = p.toAbsolutePath().normalize();
            return Files.isRegularFile(n) ? n : null;
        } catch (Throwable ignored) { return null; }
    }

    public static String shortStatus(Result r) {
        if (r == null) return "detector=NONE ocr=NONE";
        return String.format(Locale.ROOT, "detector=%s ocr=%s",
                r.detectorFound() ? r.detector().getFileName() : "NONE",
                r.ocrFound() ? r.ocr().getFileName() : "NONE");
    }
}
