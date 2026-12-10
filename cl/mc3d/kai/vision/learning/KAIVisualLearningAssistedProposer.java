package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.KAIYoloObjectDetector;
import cl.mc3d.kai.vision.KAIVehicleDetection;
import cl.mc3d.kai.vision.marqo.KAIMarqoExecutionRouter;
import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;

import javax.imageio.ImageIO;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;

/**
 * Iteration 5: explicit YOLOX region proposals with optional Marqo catalog evidence.
 * No detector weights are trained; no bounding boxes or SKUs are approved.
 * Data stays local to KAI-Vision, without CSF, cameras, inventory updates or tracking.
 */
public final class KAIVisualLearningAssistedProposer {
    public record Policy(Set<Integer> detectionClasses, Set<Integer> marqoClasses,
                         double minDetectionConfidence, double nmsIou, int minSide,
                         int maxProposals, int topK, double minCosine, double minMargin) {
        public Policy {
            if (detectionClasses == null || detectionClasses.isEmpty() || detectionClasses.size() > 128 ||
                    detectionClasses.stream().anyMatch(i -> i == null || i < 0) ||
                    marqoClasses == null || !detectionClasses.containsAll(marqoClasses) ||
                    !Double.isFinite(minDetectionConfidence) || minDetectionConfidence <= 0 ||
                    minDetectionConfidence > 1 || !Double.isFinite(nmsIou) || nmsIou <= 0 ||
                    nmsIou >= 1 || minSide < 1 || minSide > 2048 || maxProposals < 1 ||
                    maxProposals > 256 || topK < 2 || topK > 30 ||
                    !Double.isFinite(minCosine) || minCosine < -1 || minCosine > 1 ||
                    !Double.isFinite(minMargin) || minMargin < 0 || minMargin > 2)
                throw new IllegalArgumentException("LEARNING_INVALID_PROPOSAL_POLICY");
            detectionClasses = Set.copyOf(detectionClasses);
            marqoClasses = Set.copyOf(marqoClasses);
        }
    }
    /** Raw proposal in original full-resolution image pixel coordinates. */
    public record Region(int classId, double confidence, int x, int y, int width, int height) {}
    public record Detections(List<Region> regions, String backend) {
        public Detections { regions = List.copyOf(regions); }
    }
    public record Match(String status, String sku, String referenceSampleId, double cosine,
                        String route) {
        public Match {
            if (!Set.of("MATCH_CANDIDATE", "UNKNOWN", "AMBIGUOUS").contains(status))
                throw new IllegalArgumentException("Invalid visual match state");
        }
    }
    @FunctionalInterface public interface Detector { Detections detect(BufferedImage image, Policy policy) throws Exception; }
    @FunctionalInterface public interface Matcher { Match match(BufferedImage crop, Policy policy) throws Exception; }

    public record Result(long revision, String imageId, int rawRegions, int proposedRegions,
                         int visualCandidates, int matcherErrors, String backend,
                         List<KAIVisualLearningRepository.RegionProposal> suggestions) {
        public Result { suggestions = List.copyOf(suggestions); }
    }

    private final KAIVisualLearningRepository repository;
    private final Detector detector;
    private final Matcher matcher;
    private final Policy policy;
    private final String detectorId;
    private final String checkpointSha256;
    private final String catalogSha256;
    private final long catalogVersion;
    private final Path catalogFile;

    /**
     * Runtime adapter. Does not open, retrain or close the supplied YOLOX/Marqo instances.
     * The Marqo router enforces its existing experimental-inference gate.
     */
    public static KAIVisualLearningAssistedProposer fromKAI(KAIVisualLearningRepository repository,
            KAIYoloObjectDetector yolo, KAIMarqoExecutionRouter marqo,
            KAIMarqoSkuCatalog catalog, Path catalogFile, String detectorId, Policy policy) throws IOException {
        Objects.requireNonNull(yolo, "yolo");
        Objects.requireNonNull(marqo, "marqo");
        Objects.requireNonNull(catalog, "catalog");
        Objects.requireNonNull(catalogFile, "catalogFile");
        Path normalized = catalogFile.toAbsolutePath().normalize();
        if (!Files.isRegularFile(normalized, LinkOption.NOFOLLOW_LINKS))
            throw new IOException("LEARNING_MARQO_CATALOG_NOT_REGULAR_FILE");
        String hash = KAIMarqoSkuCatalog.fingerprintOfWeights(normalized);
        Detector detection = (frame, p) -> {
            var output = yolo.detect(frame, p.detectionClasses(), (float)p.minDetectionConfidence(), (float)p.nmsIou());
            List<Region> regions = new ArrayList<>();
            for (KAIVehicleDetection d : output.detections())
                regions.add(new Region(d.classId(),d.confidence(),d.x(),d.y(),d.width(),d.height()));
            return new Detections(regions, output.backend());
        };
        Matcher match = (crop, p) -> {
            var embedding = marqo.encode(crop);
            var lookup = catalog.search(embedding.embedding(), p.topK(), p.minCosine(), p.minMargin());
            String route = embedding.route().name() + (embedding.recoveredFromGpuFailure() ? ":RECOVERED" : "");
            if (lookup.status() != KAIMarqoSkuCatalog.RetrievalStatus.MATCH_CANDIDATE || lookup.candidates().isEmpty())
                return new Match(lookup.status().name(), "", "", 0, route);
            var first = lookup.candidates().get(0);
            return new Match("MATCH_CANDIDATE",first.sku(),first.sampleId(),first.cosine(),route);
        };
        return new KAIVisualLearningAssistedProposer(repository, detection, match, policy, detectorId,
                catalog.checkpointSha256(), hash, catalog.version(), normalized);
    }

    /** Package-private injection permits synthetic QA without bypassing runtime's model gate. */
    KAIVisualLearningAssistedProposer(KAIVisualLearningRepository repository, Detector detector,
            Matcher matcher, Policy policy, String detectorId, String checkpointSha256,
            String catalogSha256, long catalogVersion, Path catalogFile) {
        this.repository = Objects.requireNonNull(repository, "repository");
        this.detector = Objects.requireNonNull(detector, "detector");
        this.matcher = Objects.requireNonNull(matcher, "matcher");
        this.policy = Objects.requireNonNull(policy, "policy");
        if (detectorId == null || detectorId.isBlank() || detectorId.length()>160 || detectorId.indexOf('\0')>=0)
            throw new IllegalArgumentException("Invalid detector identity");
        this.detectorId = detectorId;
        this.checkpointSha256 = Objects.requireNonNull(checkpointSha256, "checkpointSha256");
        this.catalogSha256 = Objects.requireNonNull(catalogSha256, "catalogSha256");
        if (catalogVersion < 0) throw new IllegalArgumentException("Invalid catalog version");
        this.catalogVersion = catalogVersion;
        this.catalogFile = catalogFile;
    }

    /** One source image, one detector execution, zero automatic training annotations. */
    public Result propose(String imageId) throws IOException {
        var snapshot = repository.current();
        var sample = snapshot.samples().stream().filter(s -> s.id().equals(imageId)).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("Unknown learning image: " + imageId));
        if (sample.review() == KAIVisualLearningRepository.Review.APPROVED ||
                sample.split() == KAIVisualLearningRepository.Split.VALIDATION ||
                sample.split() == KAIVisualLearningRepository.Split.TEST)
            throw new IllegalStateException("LEARNING_PROPOSAL_REQUIRES_UNAPPROVED_NON_HOLDOUT_IMAGE");
        assertCatalogUnchanged();
        if ((long)sample.width() * sample.height() > 32_000_000L)
            throw new IOException("LEARNING_PROPOSAL_FRAME_EXCEEDS_PIXEL_LIMIT");
        repository.verifyAssets(snapshot);
        BufferedImage frame = ImageIO.read(repository.assetPath(sample).toFile());
        if (frame == null || frame.getWidth() != sample.width() || frame.getHeight() != sample.height())
            throw new IOException("LEARNING_SOURCE_IMAGE_INVALID_OR_CHANGED");
        Detections found;
        try { found = Objects.requireNonNull(detector.detect(frame,policy), "detector result"); }
        catch (Exception ex) { throw new IOException("LEARNING_REGION_DETECTOR_FAILED",ex); }
        if (found.regions().size() > 100_000) throw new IOException("LEARNING_TOO_MANY_RAW_REGIONS");
        List<KAIVisualLearningRepository.RegionProposal> result = new ArrayList<>();
        int candidates = 0, errors = 0;
        for (Region proposed : found.regions()) {
            if (result.size() >= policy.maxProposals()) break;
            if (proposed == null || !policy.detectionClasses().contains(proposed.classId()) ||
                    !Double.isFinite(proposed.confidence()) || proposed.confidence() < policy.minDetectionConfidence() ||
                    proposed.confidence() > 1 || proposed.width() <= 0 || proposed.height() <= 0) continue;
            // Bounds can legitimately extend beyond the frame: clip before cropping.
            int x = Math.max(0, proposed.x()), y = Math.max(0, proposed.y());
            int endX = (int)Math.min((long)frame.getWidth(), (long)proposed.x()+proposed.width());
            int endY = (int)Math.min((long)frame.getHeight(), (long)proposed.y()+proposed.height());
            int width = endX-x, height = endY-y;
            if (width < policy.minSide() || height < policy.minSide()) continue;
            Match matched = new Match("UNKNOWN","","",0,"");
            String state = "NOT_APPLICABLE";
            if (policy.marqoClasses().contains(proposed.classId())) {
                try {
                    BufferedImage crop = new BufferedImage(width,height,BufferedImage.TYPE_INT_RGB);
                    Graphics2D g = crop.createGraphics();
                    try { g.drawImage(frame, 0, 0, width, height, x, y, endX, endY, null); }
                    finally { g.dispose(); }
                    matched = Objects.requireNonNull(matcher.match(crop,policy),"match");
                    state = matched.status();
                    if (state.equals("MATCH_CANDIDATE")) candidates++;
                } catch (Exception ex) {
                    errors++;
                    state = "ERROR";
                    matched = new Match("UNKNOWN","","",0,"");
                }
            }
            // UUID is merely a suggestion identity; never a SKU/category or tracking ID.
            result.add(new KAIVisualLearningRepository.RegionProposal(
                    "prop-" + UUID.randomUUID().toString(), imageId, sample.sha256(), detectorId,
                    proposed.classId(),proposed.confidence(),x,y,width,height,state,
                    state.equals("MATCH_CANDIDATE") ? matched.sku() : "",
                    state.equals("MATCH_CANDIDATE") ? matched.referenceSampleId() : "",
                    state.equals("MATCH_CANDIDATE") ? matched.cosine() : 0,
                    checkpointSha256,catalogSha256,catalogVersion,matched.route()));
        }
        assertCatalogUnchanged();
        repository.verifyAssets(snapshot);
        var editor = repository.edit();
        if (editor.baseRevision() != snapshot.revision())
            throw new java.util.ConcurrentModificationException("Dataset changed during proposal generation");
        editor.clearRegionProposals(imageId);
        for (var proposal:result) editor.putRegionProposal(proposal);
        var committed = editor.commit();
        return new Result(committed.revision(), imageId, found.regions().size(), result.size(),
                candidates, errors, found.backend(), result);
    }
    private void assertCatalogUnchanged() throws IOException {
        if (catalogFile != null && (!Files.isRegularFile(catalogFile, LinkOption.NOFOLLOW_LINKS) ||
                !KAIMarqoSkuCatalog.fingerprintOfWeights(catalogFile).equals(catalogSha256)))
            throw new IOException("LEARNING_MARQO_CATALOG_CHANGED_REOPEN_REQUIRED");
    }
}
