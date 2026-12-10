package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.ocr.KAIOcrEngine;
import cl.mc3d.kai.ocr.KAIOcrProfile;
import cl.mc3d.kai.ocr.KAIOcrRegion;
import cl.mc3d.kai.ocr.KAIOcrResult;
import cl.mc3d.kai.vision.KAIYoloObjectDetector;
import cl.mc3d.kai.vision.KAIVehicleDetection;
import cl.mc3d.kai.vision.KAIVehicleDetector;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * KAI-owned, server-only pipeline. Never executes on cameras and never publishes
 * functional capabilities to Falcon CSF. No final SKU decision or item count.
 *
 * Production construction and processing are fail-closed until the official
 * Marqo checkpoint, CPU parity and GPU routes are certified. Only the
 * package-private isolated QA constructor can execute with injected fixtures.
 * YOLOX, OCR, tracking and shared model instances are never modified or closed.
 */
public final class KAIMarqoSkuPipeline {
    @FunctionalInterface interface DetectionPort {
        KAIVehicleDetector.Result detect(BufferedImage image, Set<Integer> classIds,
                                         float confidence, float nmsIou) throws Exception;
    }
    record Encoding(float[] embedding, String route, boolean recoveredFromGpuFailure) {
        Encoding { embedding=embedding.clone(); }
        @Override public float[] embedding(){return embedding.clone();}
    }
    @FunctionalInterface interface EmbeddingPort { Encoding encode(BufferedImage crop) throws Exception; }
    @FunctionalInterface interface OcrPort { KAIOcrResult recognize(BufferedImage crop) throws Exception; }

    public enum State { CANDIDATE, CORROBORATED, UNKNOWN, AMBIGUOUS, CONFLICT, ERROR }
    public enum OcrEvidence { MATCH, MISMATCH, NONE, CONFLICT, FAILED }

    /** Class IDs belong to the configured server YOLOX model, not to Marqo or CSF. */
    public record Policy(Set<Integer> productClasses, float detectorConfidence, float nmsIou,
                         int maxDetections, int minimumSidePixels, int topK,
                         double minimumCosine, double minimumMargin, float minimumOcrConfidence) {
        public Policy {
            if (productClasses == null || productClasses.isEmpty() || productClasses.size() > 128 ||
                    productClasses.stream().anyMatch(v -> v == null || v < 0) ||
                    !Float.isFinite(detectorConfidence) || detectorConfidence <= 0 || detectorConfidence > 1 ||
                    !Float.isFinite(nmsIou) || nmsIou <= 0 || nmsIou >= 1 ||
                    maxDetections < 1 || maxDetections > 100 || minimumSidePixels < 1 || minimumSidePixels > 1024 ||
                    topK < 2 || topK > 30 || !Double.isFinite(minimumCosine) ||
                    minimumCosine < -1 || minimumCosine > 1 || !Double.isFinite(minimumMargin) ||
                    minimumMargin < 0 || minimumMargin > 2 || !Float.isFinite(minimumOcrConfidence) ||
                    minimumOcrConfidence < 0 || minimumOcrConfidence > 1)
                throw new IllegalArgumentException("MARQO_SKU_PIPELINE_INVALID_POLICY");
            productClasses = Set.copyOf(productClasses);
        }
    }

    /** Bounding boxes always refer to the original frame; all results are advisory. */
    public record ObjectResult(int ordinal, KAIVehicleDetection detection, State state,
                               OcrEvidence ocrEvidence, List<KAIMarqoSkuCatalog.Candidate> candidates,
                               List<String> ocrGtins, long catalogVersion, String executionRoute,
                               boolean recoveredFromGpuFailure, String failureCode) {
        public ObjectResult {
            candidates = List.copyOf(candidates);
            ocrGtins = List.copyOf(ocrGtins);
        }
    }
    public record Batch(List<ObjectResult> objects, int detectionsSeen, int detectionsSkipped,
                        String detectorBackend, long catalogVersion, boolean finalSkuDecision,
                        boolean trackingOrCountingPerformed) {
        public Batch { objects = List.copyOf(objects); }
    }

    private static final Pattern POSSIBLE_GTIN = Pattern.compile("(?<![0-9])(?:[0-9][\\s-]?){7,13}[0-9](?![0-9])");
    private static final int MAX_IMAGE_SIDE=8192;
    private static final long MAX_IMAGE_PIXELS=32_000_000L;
    private final DetectionPort detector;
    private final EmbeddingPort embedder;
    private final OcrPort ocr;
    private final KAIMarqoSkuCatalog catalog;
    private final Policy policy;
    private final boolean fixtureOnly;

    /** Binds to actual KAI runtime contracts; refuses inference while uncertified. */
    public static KAIMarqoSkuPipeline fromKAI(KAIYoloObjectDetector yolo,
                                               KAIMarqoExecutionRouter marqo,
                                               KAIOcrEngine ocr,
                                               KAIMarqoSkuCatalog catalog, Policy policy) {
        Objects.requireNonNull(yolo,"yolo");
        Objects.requireNonNull(marqo,"marqo");
        Objects.requireNonNull(ocr,"ocr");
        // Deliberately do not open models, call capture devices, or publish CSF metadata.
        return new KAIMarqoSkuPipeline(yolo::detect, crop -> {
                    var result=marqo.encode(crop);
                    return new Encoding(result.embedding(),result.route().name(),result.recoveredFromGpuFailure());
                }, crop -> ocr.recognize(crop,KAIOcrProfile.GENERAL),catalog,policy,false);
    }

    /** Only accessible inside the KAI Marqo package by deterministic self-tests. */
    KAIMarqoSkuPipeline(DetectionPort detector,EmbeddingPort embedder,OcrPort ocr,
                        KAIMarqoSkuCatalog catalog,Policy policy,boolean fixtureOnly) {
        this.detector=Objects.requireNonNull(detector,"detector");
        this.embedder=Objects.requireNonNull(embedder,"embedder");
        this.ocr=Objects.requireNonNull(ocr,"ocr");
        this.catalog=Objects.requireNonNull(catalog,"catalog");
        this.policy=Objects.requireNonNull(policy,"policy");
        this.fixtureOnly=fixtureOnly;
    }

    /** One source image is processed once. No tracker IDs or inventory events are issued. */
    public Batch analyze(BufferedImage frame) throws IOException {
        if (!fixtureOnly) KAIMarqoAvailability.requireAvailable();
        if (frame==null || frame.getWidth()<1 || frame.getHeight()<1 ||
            frame.getWidth()>MAX_IMAGE_SIDE || frame.getHeight()>MAX_IMAGE_SIDE ||
            (long)frame.getWidth()*frame.getHeight()>MAX_IMAGE_PIXELS)
            throw new IllegalArgumentException("MARQO_SKU_PIPELINE_INVALID_FRAME");
        KAIVehicleDetector.Result raw;
        try {
            raw=Objects.requireNonNull(detector.detect(frame,policy.productClasses(),
                    policy.detectorConfidence(),policy.nmsIou()),"detector result");
        } catch (Exception ex) { throw new IOException("MARQO_SKU_DETECTOR_FAILED",ex); }
        List<KAIVehicleDetection> boxes=raw.detections();
        List<ObjectResult> results=new ArrayList<>();
        int skipped=0;
        for (int i=0;i<boxes.size();i++) {
            KAIVehicleDetection det=boxes.get(i);
            if (results.size()>=policy.maxDetections() || !policy.productClasses().contains(det.classId()) ||
                det.confidence()<policy.detectorConfidence()) {skipped++;continue;}
            // Detector coordinates may slightly extend outside the original image.
            int x=Math.max(0,det.x()),y=Math.max(0,det.y());
            int endX=(int)Math.min(frame.getWidth(),(long)det.x()+det.width());
            int endY=(int)Math.min(frame.getHeight(),(long)det.y()+det.height());
            int width=endX-x,height=endY-y;
            if (width<policy.minimumSidePixels() || height<policy.minimumSidePixels()) {skipped++;continue;}
            BufferedImage crop=new BufferedImage(width,height,BufferedImage.TYPE_INT_RGB);
            Graphics2D g=crop.createGraphics();
            try {g.drawImage(frame,0,0,width,height,x,y,endX,endY,null);}finally{g.dispose();}
            results.add(evaluate(i,det,crop));
        }
        // Snapshot version is diagnostic only; writes can advance between objects.
        return new Batch(results,boxes.size(),skipped,raw.backend(),catalog.version(),false,false);
    }

    private ObjectResult evaluate(int ordinal,KAIVehicleDetection detection,BufferedImage crop) {
        KAIMarqoSkuCatalog.Lookup lookup;
        Encoding encoded;
        try {
            encoded=Objects.requireNonNull(embedder.encode(crop),"embedding");
            lookup=catalog.search(encoded.embedding(),policy.topK(),policy.minimumCosine(),policy.minimumMargin());
        } catch (Exception ex) {
            return new ObjectResult(ordinal,detection,State.ERROR,OcrEvidence.FAILED,
                    List.of(),List.of(),catalog.version(),"UNAVAILABLE",false,"EMBEDDING_OR_CATALOG_FAILED");
        }
        KAIOcrResult text;
        try { text=Objects.requireNonNull(ocr.recognize(crop),"OCR result"); }
        catch (Exception ex) {
            return new ObjectResult(ordinal,detection,State.ERROR,OcrEvidence.FAILED,
                    lookup.candidates(),List.of(),lookup.catalogVersion(),encoded.route(),encoded.recoveredFromGpuFailure(),"OCR_FAILED");
        }
        Set<String> codes=validGtins(text,policy.minimumOcrConfidence());
        List<String> observed=List.copyOf(codes);
        // No acceptance of UNKNOWN / AMBIGUOUS merely because a barcode looks good.
        if(lookup.status()==KAIMarqoSkuCatalog.RetrievalStatus.UNKNOWN)
            return new ObjectResult(ordinal,detection,State.UNKNOWN,OcrEvidence.NONE,
                    lookup.candidates(),observed,lookup.catalogVersion(),encoded.route(),encoded.recoveredFromGpuFailure(),"");
        if(lookup.status()==KAIMarqoSkuCatalog.RetrievalStatus.AMBIGUOUS)
            return new ObjectResult(ordinal,detection,State.AMBIGUOUS,OcrEvidence.NONE,
                    lookup.candidates(),observed,lookup.catalogVersion(),encoded.route(),encoded.recoveredFromGpuFailure(),"");
        KAIMarqoSkuCatalog.Candidate top=lookup.candidates().get(0);
        String expected=digits(top.barcode());
        if(codes.size()>1 || (codes.size()==1 && expected.isEmpty()))
            return new ObjectResult(ordinal,detection,State.CONFLICT,OcrEvidence.CONFLICT,
                    lookup.candidates(),observed,lookup.catalogVersion(),encoded.route(),encoded.recoveredFromGpuFailure(),"");
        if(codes.isEmpty())
            return new ObjectResult(ordinal,detection,State.CANDIDATE,OcrEvidence.NONE,
                    lookup.candidates(),observed,lookup.catalogVersion(),encoded.route(),encoded.recoveredFromGpuFailure(),"");
        if(!validGtin(expected) || !codes.contains(expected))
            return new ObjectResult(ordinal,detection,State.CONFLICT,OcrEvidence.MISMATCH,
                    lookup.candidates(),observed,lookup.catalogVersion(),encoded.route(),encoded.recoveredFromGpuFailure(),"");
        // Barcode is used as independent supporting evidence, not as an
        // authorization to decrement/increment inventory or count an item.
        return new ObjectResult(ordinal,detection,State.CORROBORATED,OcrEvidence.MATCH,
                lookup.candidates(),observed,lookup.catalogVersion(),encoded.route(),encoded.recoveredFromGpuFailure(),"");
    }

    /** OCR digits are evidence only if a complete GTIN with a valid check digit. */
    static Set<String> validGtins(KAIOcrResult result,float minimumConfidence) {
        Set<String> codes=new LinkedHashSet<>();
        for(KAIOcrRegion region:result.regions()) {
            if(region.confidence()<minimumConfidence)continue;
            Matcher matcher=POSSIBLE_GTIN.matcher(region.text());
            while(matcher.find()) {
                String code=digits(matcher.group());
                if(validGtin(code))codes.add(code);
            }
        }
        return codes;
    }
    private static String digits(String input) {
        return input==null ? "" : input.replaceAll("[^0-9]", "");
    }
    static boolean validGtin(String code) {
        if(code==null || !(code.length()==8 ||code.length()==12||code.length()==13||code.length()==14) ||
                !code.matches("[0-9]+"))return false;
        int sum=0;boolean weightThree=true;
        for(int i=code.length()-2;i>=0;i--) {
            sum+=(code.charAt(i)-'0')*(weightThree?3:1);
            weightThree=!weightThree;
        }
        return ((10-sum%10)%10)==code.charAt(code.length()-1)-'0';
    }
}
