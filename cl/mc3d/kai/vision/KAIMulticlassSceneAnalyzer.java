package cl.mc3d.kai.vision;

import cl.mc3d.kai.vision.marqo.KAIMarqoExecutionRouter;
import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Iteration 11: one-shot server-side multi-object analysis of a mixed scene.
 * Detector labels, optional fine-grained classifications, and optional Marqo SKU
 * candidates remain DISTINCT sources of evidence. No final identity decisions,
 * counting, tracking, training, camera IO, or Falcon CSF interactions occur here.
 * Existing YOLOX/Marqo instances are borrowed, never modified or closed.
 */
public final class KAIMulticlassSceneAnalyzer {
    private static final long MAX_PIXELS = 32_000_000L;
    private static final int MAX_SIDE = 8192;
    private static final int MAX_RAW_PER_DETECTOR = 2048;
    private static final int MAX_RAW_GLOBAL = 4096;

    @FunctionalInterface public interface DetectorPort {
        KAIVehicleDetector.Result detect(BufferedImage frame, Set<Integer> classIds,
                                          float minConfidence, float nmsIou) throws Exception;
    }
    @FunctionalInterface public interface Specialist {
        FineLabel classify(BufferedImage crop) throws Exception;
    }
    @FunctionalInterface public interface CatalogPort {
        CatalogEvidence search(BufferedImage crop, Policy policy) throws Exception;
    }

    /** Every numeric class ID is scoped to its own detector/checkpoint, not global COCO IDs. */
    public record DetectionSource(String modelId, Set<Integer> selectedClasses,
                                  Map<Integer, String> categoryById, DetectorPort detector) {
        public DetectionSource {
            modelId = id(modelId, "SCENE_DETECTOR_ID_REQUIRED");
            Objects.requireNonNull(selectedClasses, "selectedClasses");
            Objects.requireNonNull(categoryById, "categoryById");
            Objects.requireNonNull(detector, "detector");
            if (selectedClasses.isEmpty() || selectedClasses.size() > 256 ||
                    selectedClasses.stream().anyMatch(x -> x == null || x < 0) ||
                    !categoryById.keySet().containsAll(selectedClasses))
                throw new IllegalArgumentException("SCENE_INVALID_DETECTOR_CLASSES");
            var cleaned = new LinkedHashMap<Integer, String>();
            for (int key : selectedClasses)
                cleaned.put(key, category(categoryById.get(key)));
            selectedClasses = Set.copyOf(selectedClasses);
            categoryById = Map.copyOf(cleaned);
        }
    }
    /** Bind a preloaded KAI detector without transferring model ownership. */
    public record YoloBinding(String modelId, Set<Integer> classIds,
                              Map<Integer, String> categoryById, KAIYoloObjectDetector yolo) {
        public YoloBinding { Objects.requireNonNull(yolo, "yolo"); }
    }
    public record Policy(float minimumConfidence, float detectorNmsIou, float dedupIou,
                         int minimumCropSide, int maxObjects, int topK,
                         double minCosine, double minMargin, Set<String> skuCategories) {
        public Policy {
            if (!Float.isFinite(minimumConfidence) || minimumConfidence <= 0 || minimumConfidence > 1 ||
                    !Float.isFinite(detectorNmsIou) || detectorNmsIou <= 0 || detectorNmsIou >= 1 ||
                    !Float.isFinite(dedupIou) || dedupIou <= 0 || dedupIou >= 1 ||
                    minimumCropSide < 1 || minimumCropSide > 2048 || maxObjects < 1 ||
                    maxObjects > 256 || topK < 1 || topK > 100 ||
                    !Double.isFinite(minCosine) || minCosine < -1 || minCosine > 1 ||
                    !Double.isFinite(minMargin) || minMargin < 0 || minMargin > 2 ||
                    skuCategories == null) throw new IllegalArgumentException("SCENE_INVALID_POLICY");
            var normalized = new HashSet<String>();
            for (String c : skuCategories) normalized.add(category(c));
            skuCategories = Set.copyOf(normalized);
        }
    }
    public record FineLabel(String label, float confidence, String modelId) {
        public FineLabel {
            label = id(label, "SCENE_FINE_LABEL_REQUIRED");
            modelId = id(modelId, "SCENE_FINE_MODEL_REQUIRED");
            if (!Float.isFinite(confidence) || confidence < 0 || confidence > 1)
                throw new IllegalArgumentException("SCENE_FINE_CONFIDENCE_INVALID");
        }
    }
    public enum CatalogStatus { NOT_APPLICABLE, MATCH_CANDIDATE, UNKNOWN, AMBIGUOUS, UNAVAILABLE, ERROR }
    public record CatalogEvidence(KAIMarqoSkuCatalog.RetrievalStatus status,
                                  List<KAIMarqoSkuCatalog.Candidate> candidates,
                                  long catalogVersion, String checkpointSha256,
                                  String route, boolean recoveredFromGpuFailure) {
        public CatalogEvidence {
            Objects.requireNonNull(status, "status");
            candidates = List.copyOf(candidates);
            if (catalogVersion < 0) throw new IllegalArgumentException("SCENE_INVALID_CATALOG_VERSION");
            checkpointSha256 = Objects.requireNonNullElse(checkpointSha256, "");
            route = Objects.requireNonNullElse(route, "");
        }
    }
    public record Item(String detectorId, int detectorClassId, String category,
                       int x, int y, int width, int height, float confidence,
                       FineLabel fineLabel, String specialistError,
                       CatalogStatus catalogStatus, List<KAIMarqoSkuCatalog.Candidate> candidates,
                       long catalogVersion, String checkpointSha256, String executionRoute,
                       boolean recoveredFromGpuFailure, String catalogError,
                       boolean overlapsDifferentCategory) {
        public Item {
            candidates = List.copyOf(candidates);
            specialistError = Objects.requireNonNullElse(specialistError, "");
            catalogError = Objects.requireNonNullElse(catalogError, "");
            executionRoute = Objects.requireNonNullElse(executionRoute, "");
            checkpointSha256 = Objects.requireNonNullElse(checkpointSha256, "");
        }
    }
    public record Batch(List<Item> items, Map<String, String> backends,
                        int rawDetections, int skippedDetections, int duplicatesSuppressed,
                        int catalogFailures, int specialistFailures,
                        boolean finalIdentityDecision, boolean trackingOrCountingPerformed) {
        public Batch {
            items = List.copyOf(items);
            backends = Map.copyOf(backends);
        }
    }
    private static final class CatalogChanged extends IOException {
        CatalogChanged() { super("SCENE_CATALOG_CHANGED_DURING_ANALYSIS"); }
    }
    private record Box(DetectionSource source, KAIVehicleDetection detection,
                       String category, int x, int y, int w, int h, int sequence) {}

    private final List<DetectionSource> detectors;
    private final CatalogPort catalog;
    private final Map<String, Specialist> specialists;
    private final Policy policy;
    private final KAIMarqoSkuCatalog catalogHandle;

    /**
     * Actual KAI contracts; the router's own certification/experimental opt-in
     * guards still apply. A failed Marqo call yields ERROR, never a fake match.
     */
    public static KAIMulticlassSceneAnalyzer fromKAI(List<YoloBinding> models,
              KAIMarqoExecutionRouter marqo, KAIMarqoSkuCatalog catalog,
              Map<String, Specialist> specialists, Policy policy) {
        Objects.requireNonNull(models, "models");
        var sources = new ArrayList<DetectionSource>();
        for (YoloBinding b : models) {
            Objects.requireNonNull(b, "model");
            sources.add(new DetectionSource(b.modelId(), b.classIds(), b.categoryById(), b.yolo()::detect));
        }
        CatalogPort port = null;
        if (marqo != null && catalog != null) {
            port = (crop, p) -> {
                var encoded = marqo.encode(crop); // fails closed when Marqo is not certified/opted-in
                var lookup = catalog.search(encoded.embedding(),p.topK(),p.minCosine(),p.minMargin());
                return new CatalogEvidence(lookup.status(), lookup.candidates(), lookup.catalogVersion(),
                        catalog.checkpointSha256(), encoded.route().name(), encoded.recoveredFromGpuFailure());
            };
        }
        return new KAIMulticlassSceneAnalyzer(sources, port, specialists, policy, catalog);
    }

    /** Isolated injection of deterministic detector/classifier/Marqo ports for QA. */
    public KAIMulticlassSceneAnalyzer(List<DetectionSource> detectors, CatalogPort catalog,
                  Map<String, Specialist> specialists, Policy policy) {
        this(detectors, catalog, specialists, policy, null);
    }
    private KAIMulticlassSceneAnalyzer(List<DetectionSource> detectors, CatalogPort catalog,
                  Map<String, Specialist> specialists, Policy policy, KAIMarqoSkuCatalog handle) {
        Objects.requireNonNull(detectors, "detectors");
        this.policy = Objects.requireNonNull(policy, "policy");
        if (detectors.isEmpty() || detectors.size() > 16) throw new IllegalArgumentException("SCENE_DETECTOR_COUNT");
        this.detectors = List.copyOf(detectors);
        var seen = new HashSet<String>();
        for (DetectionSource d : detectors) {
            Objects.requireNonNull(d, "detector");
            if (!seen.add(d.modelId())) throw new IllegalArgumentException("SCENE_DUPLICATE_DETECTOR_ID");
        }
        this.catalog = catalog;
        this.catalogHandle = handle;
        var normalized = new HashMap<String, Specialist>();
        if (specialists != null) for (var e : specialists.entrySet()) {
            var previous = normalized.put(category(e.getKey()), Objects.requireNonNull(e.getValue(), "specialist"));
            if (previous != null) throw new IllegalArgumentException("SCENE_DUPLICATE_SPECIALIST_CATEGORY");
        }
        this.specialists = Map.copyOf(normalized);
    }

    /** One server API call, potentially multiple in-process detector/crop inferences. */
    public Batch analyze(BufferedImage frame) throws IOException {
        if (frame == null || frame.getWidth() < 1 || frame.getHeight() < 1 ||
                frame.getWidth() > MAX_SIDE || frame.getHeight() > MAX_SIDE ||
                (long) frame.getWidth() * frame.getHeight() > MAX_PIXELS)
            throw new IllegalArgumentException("SCENE_INVALID_FRAME");
        var all = new ArrayList<Box>();
        var backends = new LinkedHashMap<String, String>();
        int raw = 0, skipped = 0, sequence = 0;
        for (DetectionSource source : detectors) {
            KAIVehicleDetector.Result result;
            try {
                result = Objects.requireNonNull(source.detector().detect(frame, source.selectedClasses(),
                        policy.minimumConfidence(), policy.detectorNmsIou()), "detector result");
            } catch (Exception e) { throw new IOException("SCENE_DETECTOR_FAILED: " + source.modelId(), e); }
            backends.put(source.modelId(), result.backend());
            List<KAIVehicleDetection> detections = result.detections();
            if (detections.size() > MAX_RAW_PER_DETECTOR)
                throw new IOException("SCENE_EXCESSIVE_DETECTIONS: " + source.modelId());
            if (raw + detections.size() > MAX_RAW_GLOBAL)
                throw new IOException("SCENE_EXCESSIVE_TOTAL_DETECTIONS");
            raw += detections.size();
            for (KAIVehicleDetection d : detections) {
                if (d == null || !source.selectedClasses().contains(d.classId()) ||
                        d.confidence() < policy.minimumConfidence()) { skipped++; continue; }
                int x = Math.max(0, d.x());
                int y = Math.max(0, d.y());
                int x2 = (int) Math.min((long) frame.getWidth(), (long) d.x() + d.width());
                int y2 = (int) Math.min((long) frame.getHeight(), (long) d.y() + d.height());
                int w = x2 - x, h = y2 - y;
                if (w < policy.minimumCropSide() || h < policy.minimumCropSide()) {skipped++;continue;}
                all.add(new Box(source, d, source.categoryById().get(d.classId()), x, y, w, h, sequence++));
            }
        }
        all.sort(Comparator.comparingDouble((Box b) -> -b.detection().confidence())
                .thenComparingInt(Box::sequence));
        // Perform class-aware deduplication BEFORE applying the global output cap;
        // otherwise truncated reports incorrectly retain duplicate detections.
        var unique = new ArrayList<Box>();
        int duplicates = 0;
        for (Box candidate : all) {
            boolean duplicate = false;
            for (Box previous : unique) {
                if (previous.category().equals(candidate.category()) &&
                        iou(previous, candidate) >= policy.dedupIou()) { duplicate = true; break; }
            }
            if (duplicate) duplicates++;
            else unique.add(candidate);
        }
        int visible = Math.min(policy.maxObjects(), unique.size());
        skipped += unique.size() - visible;
        var chosen = new ArrayList<>(unique.subList(0, visible));
        var objects = new ArrayList<Item>();
        int marqoFailures = 0, specialistFailures = 0;
        long pinnedVersion = catalogHandle == null ? -1 : catalogHandle.version();
        for (int index=0; index<chosen.size(); index++) {
            Box b = chosen.get(index);
            BufferedImage crop = null;
            boolean needCrop = specialists.containsKey(b.category()) || policy.skuCategories().contains(b.category());
            if (needCrop) crop = crop(frame, b);
            FineLabel fine = null;
            String fineError = "";
            Specialist specialist = specialists.get(b.category());
            if (specialist != null) {
                try { fine = Objects.requireNonNull(specialist.classify(crop), "specialist response"); }
                catch (Exception e) { fineError = "SPECIALIST_FAILED"; specialistFailures++; }
            }
            CatalogStatus status = CatalogStatus.NOT_APPLICABLE;
            List<KAIMarqoSkuCatalog.Candidate> candidates = List.of();
            long version = -1;
            String checkpoint = "", route = "", catalogError = "";
            boolean recovered = false;
            if (policy.skuCategories().contains(b.category())) {
                if (catalog == null) status = CatalogStatus.UNAVAILABLE;
                else {
                    try {
                        var found = Objects.requireNonNull(catalog.search(crop, policy), "catalog result");
                        if (pinnedVersion >= 0 && found.catalogVersion() != pinnedVersion)
                            throw new CatalogChanged();
                        status = CatalogStatus.valueOf(found.status().name());
                        candidates = found.candidates();
                        version = found.catalogVersion();
                        checkpoint = found.checkpointSha256();
                        route = found.route();
                        recovered = found.recoveredFromGpuFailure();
                        if (status == CatalogStatus.MATCH_CANDIDATE && candidates.isEmpty())
                            throw new IOException("SCENE_MARQO_MATCH_WITHOUT_CANDIDATE");
                    } catch (CatalogChanged e) { throw e; }
                    catch (Exception e) { status=CatalogStatus.ERROR;catalogError="MARQO_FAILED";marqoFailures++; }
                }
            }
            boolean ambiguousOverlap = false;
            for (int j=0; j<chosen.size(); j++) {
                Box other = chosen.get(j);
                if (j != index && !b.category().equals(other.category()) && iou(b,other) >= policy.dedupIou()) {
                    ambiguousOverlap = true; break;
                }
            }
            objects.add(new Item(b.source().modelId(), b.detection().classId(), b.category(),
                    b.x(), b.y(), b.w(), b.h(), b.detection().confidence(), fine, fineError,
                    status, candidates, version, checkpoint, route, recovered, catalogError, ambiguousOverlap));
        }
        if (catalogHandle != null && pinnedVersion != catalogHandle.version())
            throw new CatalogChanged();
        return new Batch(objects, backends, raw, skipped, duplicates, marqoFailures,
                specialistFailures, false, false);
    }

    private static BufferedImage crop(BufferedImage frame, Box b) {
        var result = new BufferedImage(b.w(), b.h(), BufferedImage.TYPE_INT_RGB);
        Graphics2D g = result.createGraphics();
        try { g.drawImage(frame, 0, 0, b.w(), b.h(), b.x(), b.y(), b.x()+b.w(), b.y()+b.h(), null); }
        finally { g.dispose(); }
        return result;
    }
    private static double iou(Box a, Box b) {
        int xx = Math.max(a.x(), b.x()), yy = Math.max(a.y(),b.y());
        int x2 = Math.min(a.x()+a.w(), b.x()+b.w());
        int y2 = Math.min(a.y()+a.h(), b.y()+b.h());
        long intersection = (long) Math.max(0, x2-xx)*Math.max(0,y2-yy);
        long union = (long)a.w()*a.h() + (long)b.w()*b.h()-intersection;
        return union <= 0 ? 0 : (double)intersection/union;
    }
    private static String id(String value, String code) {
        if (value == null || value.isBlank() || value.length() > 160 || value.indexOf('\0') >= 0)
            throw new IllegalArgumentException(code);
        return value.strip();
    }
    private static String category(String value) {
        String valueNormalized = id(value, "SCENE_CATEGORY_REQUIRED").toLowerCase(Locale.ROOT);
        if (valueNormalized.length()>96) throw new IllegalArgumentException("SCENE_CATEGORY_TOO_LONG");
        return valueNormalized;
    }
}
