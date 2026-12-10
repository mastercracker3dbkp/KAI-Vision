package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import javax.imageio.ImageIO;

/**
 * V6.32.0 image/frame-search/compare core: one or more reference faces searched against
 * every detected face in one decoded image or video frame. The detector backend
 * is abstracted through KAIFaceDetector; SFace execution remains owned by the
 * selected KAI backend (CPU or certified GPU).
 *
 * This class intentionally does not attach a real-world identity to a face. It
 * only reports geometric locations and similarity/distance scores against the probe.
 */
public final class KAIFaceSearchEngine {

    public record Probe(float[] embedding,
                        KAIFaceDetection face,
                        KAIFaceImagePreparation.Mode preprocessMode,
                        boolean eyeAligned,
                        int sourceWidth,
                        int sourceHeight) {
        public Probe {
            if (embedding == null || embedding.length == 0) {
                throw new IllegalArgumentException("probe embedding required");
            }
            embedding = embedding.clone();
        }

        @Override public float[] embedding() { return embedding.clone(); }
        float[] embeddingInternal() { return embedding; }
    }

    public record Hit(int rank,
                      KAIFaceDetection face,
                      KAIFaceImagePreparation.Mode preprocessMode,
                      boolean eyeAligned,
                      float cosineSimilarity,
                      float cosineDistance,
                      float threshold,
                      boolean matched,
                      double embeddingMs,
                      int bestReferenceIndex,
                      int referenceCount) {
        public Hit {
            bestReferenceIndex = Math.max(0, bestReferenceIndex);
            referenceCount = Math.max(1, referenceCount);
        }

        /** Compatibility constructor for V6.32.0 and earlier one-probe callers. */
        public Hit(int rank, KAIFaceDetection face, KAIFaceImagePreparation.Mode preprocessMode, boolean eyeAligned,
                   float cosineSimilarity, float cosineDistance, float threshold, boolean matched, double embeddingMs) {
            this(rank, face, preprocessMode, eyeAligned, cosineSimilarity, cosineDistance, threshold, matched,
                    embeddingMs, 0, 1);
        }
    }


    /** Detector-only result for video trackers that want to decide which faces need SFace revalidation. */
    public record DetectionFrame(List<KAIFaceDetection> faces,
                                 double detectorMs,
                                 String detectorBackend,
                                 int duplicatesSuppressed,
                                 String scalePolicy) {
        public DetectionFrame {
            if (faces == null) throw new IllegalArgumentException("faces required");
            faces = List.copyOf(faces);
            detectorBackend = detectorBackend == null ? "UNKNOWN" : detectorBackend;
            scalePolicy = scalePolicy == null ? "" : scalePolicy;
            detectorMs = Math.max(0.0, detectorMs);
            duplicatesSuppressed = Math.max(0, duplicatesSuppressed);
        }
    }
    public record SearchResult(int detectedFaces,
                               int embeddedFaces,
                               int matchedFaces,
                               double detectorMs,
                               String detectorBackend,
                               int duplicatesSuppressed,
                               String scalePolicy,
                               int qualityRejectedFaces,
                               Map<String,Integer> qualityRejections,
                               double elapsedMs,
                               List<Hit> hits) {
        public SearchResult {
            hits = List.copyOf(hits);
            detectorBackend = detectorBackend == null ? "UNKNOWN" : detectorBackend;
            scalePolicy = scalePolicy == null ? "" : scalePolicy;
            qualityRejectedFaces = Math.max(0, qualityRejectedFaces);
            qualityRejections = qualityRejections == null ? Map.of() : Map.copyOf(qualityRejections);
        }
    }

    /**
     * V6.32.0 modern 1:1-image comparison result. The candidate image is processed by the
     * exact same detector -> quality -> alignment -> SFace route used by Search in image.
     * If the candidate image contains multiple faces, bestHit is the closest valid face.
     */
    public record CompareResult(Probe probe, SearchResult searchResult, Hit bestHit) {
        public CompareResult {
            if (probe == null) throw new IllegalArgumentException("probe required");
            if (searchResult == null) throw new IllegalArgumentException("search result required");
        }

        public boolean hasCandidate() { return bestHit != null; }
        public boolean matched() { return bestHit != null && bestHit.matched(); }
    }

    private record PreparedFace(KAIFaceImagePreparation.Prepared prepared, boolean eyeAligned) { }
    private record QualitySelection(List<KAIFaceDetection> accepted,
                                    int rejectedFaces,
                                    Map<String,Integer> rejectionReasons) { }
    private record Scored(KAIFaceDetection face,
                          KAIFaceImagePreparation.Mode mode,
                          boolean aligned,
                          KAIFaceVerificationResult verification,
                          double embeddingMs,
                          int bestReferenceIndex,
                          int referenceCount) { }
    private record GalleryVerification(KAIFaceVerificationResult verification, int referenceIndex) { }

    private final KAIFaceEmbeddingModel embeddingModel;
    private final KAIFaceDetector faceDetector;
    private final KAIHaarEyeDetector eyeDetector;
    private final KAIFaceQualityGate qualityGate;
    private final KAIHaarEyePairSelector eyePairSelector = new KAIHaarEyePairSelector();

    public KAIFaceSearchEngine(KAIFaceEmbeddingModel embeddingModel,
                               KAIFaceDetector faceDetector,
                               KAIHaarEyeDetector eyeDetector) {
        this(embeddingModel, faceDetector, eyeDetector, KAIFaceQualityGate.defaults());
    }

    public KAIFaceSearchEngine(KAIFaceEmbeddingModel embeddingModel,
                               KAIFaceDetector faceDetector,
                               KAIHaarEyeDetector eyeDetector,
                               KAIFaceQualityGate qualityGate) {
        if (embeddingModel == null) throw new IllegalArgumentException("embedding model required");
        if (faceDetector == null) throw new IllegalArgumentException("face detector required for 1:N search");
        if (qualityGate == null) throw new IllegalArgumentException("quality gate required");
        this.embeddingModel = embeddingModel;
        this.faceDetector = faceDetector;
        this.eyeDetector = eyeDetector;
        this.qualityGate = qualityGate;
    }

    public KAIFaceQualityGate qualityGate() { return qualityGate; }

    public KAIFaceQualityGate.Assessment assessQuality(BufferedImage image, KAIFaceDetection face) {
        return qualityGate.assess(image, face);
    }

    /** Build a single reference probe from the best detected face in the image. */
    public Probe createProbe(Path referenceImage) throws Exception {
        BufferedImage image = read(referenceImage);
        KAIFaceDetector.DetectionBatch batch = faceDetector.detectFaces(image);
        List<KAIFaceDetection> faces = batch.detections();
        if (faces.isEmpty()) {
            // A pre-cropped 112x112 face is a valid explicit probe even without a detector hit.
            if (image.getWidth() == 112 && image.getHeight() == 112) {
                KAIFaceDetection explicit = new KAIFaceDetection(0, 0, 112, 112, 0, 1.0, "EXPLICIT_112_CROP");
                KAIFaceQualityGate.Assessment quality = qualityGate.assess(image, explicit);
                if (!quality.accepted()) {
                    throw new IllegalArgumentException("reference crop rejected by quality gate: " + quality.summary());
                }
                KAIFaceImagePreparation.Prepared p = KAIFaceImagePreparation.prepare(image, null);
                float[] e = embeddingModel.embed(p.tensor());
                return new Probe(e, null, p.mode(), false, image.getWidth(), image.getHeight());
            }
            throw new IllegalArgumentException("reference face not detected in " + referenceImage);
        }
        KAIFaceDetection face = faces.get(0);
        KAIFaceQualityGate.Assessment quality = qualityGate.assess(image, face);
        if (!quality.accepted()) {
            throw new IllegalArgumentException("reference face rejected by quality gate: " + quality.summary());
        }
        PreparedFace prepared = prepareFace(image, face);
        float[] e = embeddingModel.embed(prepared.prepared().tensor());
        return new Probe(e, face, prepared.prepared().mode(), prepared.eyeAligned(), image.getWidth(), image.getHeight());
    }

    /** Build an exact multi-reference gallery for one search target. */
    public KAIFaceProbeGallery createGallery(List<Path> referenceImages) throws Exception {
        return KAIFaceProbeGallery.create(this, referenceImages);
    }

    /** Build an exact multi-reference gallery from one image or a directory. */
    public KAIFaceProbeGallery createGallery(Path imageOrDirectory) throws Exception {
        return KAIFaceProbeGallery.create(this, imageOrDirectory);
    }

    /**
     * Compare two image files through the modern unified search route. Image 1 becomes the
     * reference probe; Image 2 is detected/quality-gated/aligned exactly like Search in image.
     * When Image 2 contains several faces, the closest valid candidate is returned as bestHit.
     */
    public CompareResult compareImages(Path referenceImage, Path candidateImage) throws Exception {
        return compareImages(createProbe(referenceImage), candidateImage);
    }

    /** Compare a candidate image against an already-built reference probe. */
    public CompareResult compareImages(Probe probe, Path candidateImage) throws Exception {
        if (probe == null) throw new IllegalArgumentException("probe required");
        SearchResult result = searchImage(probe, candidateImage);
        Hit best = result.hits().isEmpty() ? null : result.hits().get(0);
        return new CompareResult(probe, result, best);
    }

    /** Search the probe against every detected face in one target still image. */
    public SearchResult searchImage(Probe probe, Path targetImage) throws Exception {
        return searchImage(KAIFaceProbeGallery.singleton(probe), targetImage);
    }

    public SearchResult searchImage(KAIFaceProbeGallery gallery, Path targetImage) throws Exception {
        if (gallery == null) throw new IllegalArgumentException("gallery required");
        BufferedImage image = read(targetImage);
        return searchFrame(gallery, image);
    }

    /**
     * Search one already-decoded image/video/camera frame. This is the stable
     * bridge reused by timestamp decoder and tracker pipelines.
     */
    public SearchResult searchFrame(Probe probe, BufferedImage frame) {
        return searchFrame(KAIFaceProbeGallery.singleton(probe), frame);
    }

    public SearchResult searchFrame(KAIFaceProbeGallery gallery, BufferedImage frame) {
        if (gallery == null) throw new IllegalArgumentException("gallery required");
        DetectionFrame detection = detectFrame(frame);
        return searchDetectedFaces(gallery, frame, detection, detection.faces());
    }

    /** Detect faces without embedding them. Used by video tracking to avoid redundant SFace work. */
    public DetectionFrame detectFrame(BufferedImage frame) {
        if (frame == null) throw new IllegalArgumentException("frame required");
        KAIFaceDetector.DetectionBatch batch = faceDetector.detectFaces(frame);
        return new DetectionFrame(batch.detections(), batch.detectorMs(), batch.backend(),
                batch.duplicatesSuppressed(), batch.scalePolicy());
    }

    /**
     * Search an already-detected face list. Future trackers can reuse this path
     * without forcing a second detector pass.
     */
    public SearchResult searchDetectedFaces(Probe probe,
                                            BufferedImage image,
                                            List<KAIFaceDetection> faces) {
        return searchDetectedFaces(KAIFaceProbeGallery.singleton(probe), image, faces);
    }

    public SearchResult searchDetectedFaces(KAIFaceProbeGallery gallery,
                                            BufferedImage image,
                                            List<KAIFaceDetection> faces) {
        return searchDetectedFaces(gallery, image, faces, 0.0, "EXTERNAL_PREDETECTED", 0, "external", faces == null ? 0 : faces.size());
    }

    /**
     * Search only a selected subset of detections while retaining detector telemetry for the whole frame.
     * This is the quality-aware tracker bridge: detector runs every analyzed frame, SFace only for
     * new/drifted/periodically revalidated tracks.
     */
    public SearchResult searchDetectedFaces(Probe probe,
                                            BufferedImage image,
                                            DetectionFrame detectionFrame,
                                            List<KAIFaceDetection> facesToEmbed) {
        return searchDetectedFaces(KAIFaceProbeGallery.singleton(probe), image, detectionFrame, facesToEmbed);
    }

    public SearchResult searchDetectedFaces(KAIFaceProbeGallery gallery,
                                            BufferedImage image,
                                            DetectionFrame detectionFrame,
                                            List<KAIFaceDetection> facesToEmbed) {
        if (detectionFrame == null) throw new IllegalArgumentException("detection frame required");
        return searchDetectedFaces(gallery, image, facesToEmbed, detectionFrame.detectorMs(),
                detectionFrame.detectorBackend(), detectionFrame.duplicatesSuppressed(),
                detectionFrame.scalePolicy(), detectionFrame.faces().size());
    }

    private SearchResult searchDetectedFaces(KAIFaceProbeGallery gallery,
                                             BufferedImage image,
                                             List<KAIFaceDetection> faces,
                                             double detectorMs,
                                             String detectorBackend,
                                             int duplicatesSuppressed,
                                             String scalePolicy,
                                             int detectedFaces) {
        if (gallery == null) throw new IllegalArgumentException("gallery required");
        if (image == null) throw new IllegalArgumentException("target image/frame required");
        if (faces == null) throw new IllegalArgumentException("face list required");
        long start = System.nanoTime();
        QualitySelection quality = selectQualityFaces(image, faces);
        List<KAIFaceDetection> acceptedFaces = quality.accepted();
        List<Scored> scored = new ArrayList<>(acceptedFaces.size());
        List<PreparedFace> preparedFaces = new ArrayList<>(acceptedFaces.size());
        List<KAIFaceTensor> tensors = new ArrayList<>(acceptedFaces.size());
        for (KAIFaceDetection face : acceptedFaces) {
            PreparedFace prepared = prepareFace(image, face);
            preparedFaces.add(prepared);
            tensors.add(prepared.prepared().tensor());
        }
        int batchSize = KAIFaceBatchPlanner.choose(tensors.size(), embeddingModel);
        long batchStart = System.nanoTime();
        List<float[]> embeddings = new ArrayList<>(tensors.size());
        for (int base=0; base<tensors.size(); base+=Math.max(1,batchSize)) {
            int end=Math.min(tensors.size(), base+Math.max(1,batchSize));
            embeddings.addAll(embeddingModel.embedBatch(tensors.subList(base,end)));
        }
        double batchMs=(System.nanoTime()-batchStart)/1e6;
        double perFaceMs=embeddings.isEmpty()?0.0:batchMs/embeddings.size();
        if (embeddings.size()!=acceptedFaces.size()) throw new IllegalStateException("embedding batch size mismatch faces="+acceptedFaces.size()+" embeddings="+embeddings.size());
        for (int i=0;i<acceptedFaces.size();i++) {
            KAIFaceDetection face=acceptedFaces.get(i);
            PreparedFace prepared=preparedFaces.get(i);
            float[] candidate=embeddings.get(i);
            GalleryVerification gv = verifyGallery(gallery, candidate);
            scored.add(new Scored(face, prepared.prepared().mode(), prepared.eyeAligned(), gv.verification(), perFaceMs,
                    gv.referenceIndex(), gallery.size()));
        }
        if (!acceptedFaces.isEmpty()) System.out.printf(java.util.Locale.ROOT,
                "[KAI-FACE-SEARCH-BATCH] faces=%d qualityRejected=%d references=%d batchSize=%d batch.ms=%.3f backend=%s version=V6.32.0%n",
                acceptedFaces.size(), quality.rejectedFaces(), gallery.size(), batchSize, batchMs, embeddingModel.batchBackend());
        scored.sort(Comparator
                .comparingDouble((Scored s) -> s.verification().cosineDistance())
                .thenComparingInt(s -> -s.face().neighbors())
                .thenComparingDouble(s -> -s.face().score()));

        List<Hit> hits = new ArrayList<>(scored.size());
        int matched = 0;
        for (int i = 0; i < scored.size(); i++) {
            Scored s = scored.get(i);
            KAIFaceVerificationResult v = s.verification();
            if (v.verified()) matched++;
            hits.add(new Hit(i + 1, s.face(), s.mode(), s.aligned(),
                    v.cosineSimilarity(), v.cosineDistance(), v.threshold(), v.verified(), s.embeddingMs(),
                    s.bestReferenceIndex(), s.referenceCount()));
        }
        return new SearchResult(Math.max(detectedFaces, faces.size()), scored.size(), matched, detectorMs, detectorBackend,
                duplicatesSuppressed, scalePolicy, quality.rejectedFaces(), quality.rejectionReasons(),
                (System.nanoTime() - start) / 1e6, hits);
    }

    private static GalleryVerification verifyGallery(KAIFaceProbeGallery gallery, float[] candidate) {
        KAIFaceVerificationResult best = null;
        int bestIndex = 0;
        for (KAIFaceProbeGallery.Reference ref : gallery.references()) {
            KAIFaceVerificationResult v = KAISFaceVerifier.verifyDeepFaceCompatible(ref.probe().embeddingInternal(), candidate);
            if (best == null || v.cosineDistance() < best.cosineDistance()) {
                best = v;
                bestIndex = ref.index();
            }
        }
        if (best == null) throw new IllegalStateException("gallery contains no references");
        return new GalleryVerification(best, bestIndex);
    }

    private QualitySelection selectQualityFaces(BufferedImage image, List<KAIFaceDetection> faces) {
        List<KAIFaceDetection> accepted = new ArrayList<>(faces.size());
        Map<String,Integer> reasons = new LinkedHashMap<>();
        int rejected = 0;
        for (KAIFaceDetection face : faces) {
            KAIFaceQualityGate.Assessment assessment = qualityGate.assess(image, face);
            if (assessment.accepted()) {
                accepted.add(face);
                continue;
            }
            rejected++;
            for (KAIFaceQualityGate.Reason reason : assessment.reasons()) {
                reasons.merge(reason.name(), 1, Integer::sum);
            }
        }
        return new QualitySelection(List.copyOf(accepted), rejected, Map.copyOf(reasons));
    }

    private PreparedFace prepareFace(BufferedImage image, KAIFaceDetection face) {
        KAIFaceImagePreparation.Prepared prepared = KAIFaceImagePreparation.prepareDetectedFace(image, face);
        // V6.32.0: SCRFD keypoints have priority. They are already tied to the
        // detector box and avoid running a second eye detector on every video frame.
        KAIHaarEyePairSelector.EyePair pair = eyePairFromLandmarks(face);
        if (pair != null) {
            KAIFaceImagePreparation.AlignedPrepared aligned =
                    KAIFaceImagePreparation.prepareAligned(image, face, pair);
            return new PreparedFace(aligned.prepared(), true);
        }
        KAIHaarFaceDetector.Detection geometry = face.toHaarCompatible();
        if (eyeDetector == null) return new PreparedFace(prepared, false);
        List<KAIHaarEyeDetector.EyeDetection> eyes = eyeDetector.detect(image, geometry);
        pair = eyePairSelector.select(geometry, eyes);
        if (pair == null) return new PreparedFace(prepared, false);
        KAIFaceImagePreparation.AlignedPrepared aligned =
                KAIFaceImagePreparation.prepareAligned(image, face, pair);
        return new PreparedFace(aligned.prepared(), true);
    }

    private static KAIHaarEyePairSelector.EyePair eyePairFromLandmarks(KAIFaceDetection face) {
        KAISFaceLandmarks5 lm = face.landmarks();
        if (lm == null) return null;
        float ax=lm.leftEyeX(), ay=lm.leftEyeY(), bx=lm.rightEyeX(), by=lm.rightEyeY();
        float lx=Math.min(ax,bx), rx=Math.max(ax,bx);
        float ly=ax<=bx?ay:by, ry=ax<=bx?by:ay;
        double dx=rx-lx, dy=ry-ly;
        if (!(dx > 0.0) || !Double.isFinite(dx) || !Double.isFinite(dy)) return null;
        double sep=dx/face.width(), vdr=Math.abs(dy)/face.height();
        double angle=Math.toDegrees(Math.atan2(dy,dx));
        if (sep < 0.12 || sep > 0.82 || vdr > 0.45 || Math.abs(angle) > 50.0) return null;
        int eyeBox=Math.max(2, Math.round(Math.min(face.width(),face.height())*0.06f));
        KAIHaarEyeDetector.EyeDetection left=new KAIHaarEyeDetector.EyeDetection(
                Math.max(0,Math.round(lx-eyeBox/2f)),Math.max(0,Math.round(ly-eyeBox/2f)),eyeBox,eyeBox,1,face.score());
        KAIHaarEyeDetector.EyeDetection right=new KAIHaarEyeDetector.EyeDetection(
                Math.max(0,Math.round(rx-eyeBox/2f)),Math.max(0,Math.round(ry-eyeBox/2f)),eyeBox,eyeBox,1,face.score());
        return new KAIHaarEyePairSelector.EyePair(left,right,angle,-angle,Math.hypot(dx,dy),sep,vdr,1.0,face.score());
    }

    private static BufferedImage read(Path p) throws Exception {
        if (p == null) throw new IllegalArgumentException("image path required");
        BufferedImage image = ImageIO.read(p.toFile());
        if (image == null) throw new IllegalArgumentException("unable to decode " + p);
        return image;
    }
}
