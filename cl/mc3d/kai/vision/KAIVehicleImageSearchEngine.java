package cl.mc3d.kai.vision;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Objects;

/**
 * Vehicle Probe -> YOLOX detections in Target -> Vehicle Re-ID ranking.
 * V6.32.0 adds a cheap probe-colour prefilter after YOLOX and before
 * expensive Vehicle Re-ID. Bboxes are always in original Target coordinates.
 */
public final class KAIVehicleImageSearchEngine {
    public record Probe(float[] embedding,
                        int dimensions,
                        double embeddingMs,
                        String backend,
                        KAIVehicleVisualPrefilter.Signature visualSignature) {
        public Probe {
            if (embedding == null || embedding.length == 0) throw new IllegalArgumentException("probe embedding required");
            embedding = embedding.clone();
            if (dimensions != embedding.length) throw new IllegalArgumentException("probe dimensions mismatch");
            backend = backend == null || backend.isBlank() ? "UNKNOWN" : backend;
        }
        /** Compatibility constructor for cached/pre-V6.32.0 probes. */
        public Probe(float[] embedding, int dimensions, double embeddingMs, String backend) {
            this(embedding, dimensions, embeddingMs, backend, null);
        }
        @Override public float[] embedding() { return embedding.clone(); }
        public Probe withVisualSignature(KAIVehicleVisualPrefilter.Signature signature) {
            if (signature == visualSignature) return this;
            return new Probe(embedding, dimensions, embeddingMs, backend, signature);
        }
    }

    public record Hit(int rank,
                      KAIVehicleDetection detection,
                      float cosineSimilarity,
                      float cosineDistance,
                      double cropEmbeddingMs,
                      String reIdBackend,
                      float colorSimilarity,
                      float relativeColorScore) {
        public Hit {
            Objects.requireNonNull(detection, "detection");
            reIdBackend = reIdBackend == null || reIdBackend.isBlank() ? "UNKNOWN" : reIdBackend;
        }
        public Hit(int rank, KAIVehicleDetection detection, float cosineSimilarity, float cosineDistance,
                   double cropEmbeddingMs, String reIdBackend) {
            this(rank, detection, cosineSimilarity, cosineDistance, cropEmbeddingMs, reIdBackend, Float.NaN, Float.NaN);
        }
    }

    public record Result(Probe probe,
                         List<Hit> hits,
                         KAIVehicleDetector.Result detectorResult,
                         KAIVehicleVisualPrefilter.Stats prefilterStats,
                         double reIdMs,
                         double totalMs,
                         KAIVehicleReIdModel.RuntimeDiagnostics reIdRuntime) {
        public Result {
            Objects.requireNonNull(probe, "probe");
            hits = hits == null ? List.of() : List.copyOf(hits);
            Objects.requireNonNull(detectorResult, "detectorResult");
            Objects.requireNonNull(prefilterStats, "prefilterStats");
            reIdRuntime = reIdRuntime == null ? KAIVehicleReIdModel.RuntimeDiagnostics.unknown() : reIdRuntime;
        }
        /** Compatibility constructor retained for focused tests / older callers. */
        public Result(Probe probe, List<Hit> hits, KAIVehicleDetector.Result detectorResult,
                      KAIVehicleVisualPrefilter.Stats prefilterStats, double reIdMs, double totalMs) {
            this(probe,hits,detectorResult,prefilterStats,reIdMs,totalMs,KAIVehicleReIdModel.RuntimeDiagnostics.unknown());
        }
    }

    interface EmbeddingProvider {
        KAIVehicleReIdModel.Embedding embed(BufferedImage image);
        default List<KAIVehicleReIdModel.Embedding> embedBatch(List<BufferedImage> images) {
            ArrayList<KAIVehicleReIdModel.Embedding> out=new ArrayList<>(images.size());
            for(BufferedImage image:images) out.add(embed(image));
            return List.copyOf(out);
        }
        default int preferredBatchSize(){ return 1; }
        default KAIVehicleReIdModel.RuntimeDiagnostics runtimeDiagnostics(){ return KAIVehicleReIdModel.RuntimeDiagnostics.unknown(); }
    }

    private final KAIVehicleDetector detector;
    private final EmbeddingProvider embedder;
    private final float cropPaddingFraction;

    public KAIVehicleImageSearchEngine(KAIVehicleDetector detector, KAIVehicleReIdModel model) {
        this(detector, new EmbeddingProvider(){
            @Override public KAIVehicleReIdModel.Embedding embed(BufferedImage image){ return model.embed(image); }
            @Override public List<KAIVehicleReIdModel.Embedding> embedBatch(List<BufferedImage> images){ return model.embedBatch(images); }
            @Override public int preferredBatchSize(){ return model.preferredBatchSize(); }
            @Override public KAIVehicleReIdModel.RuntimeDiagnostics runtimeDiagnostics(){ return model.runtimeDiagnostics(); }
        }, Float.parseFloat(System.getProperty("kai.vehicle.search.cropPadding", "0.05")));
    }

    KAIVehicleImageSearchEngine(KAIVehicleDetector detector, EmbeddingProvider embedder, float cropPaddingFraction) {
        this.detector = Objects.requireNonNull(detector, "detector");
        this.embedder = Objects.requireNonNull(embedder, "embedder");
        if (!Float.isFinite(cropPaddingFraction) || cropPaddingFraction < 0f || cropPaddingFraction > 0.50f)
            throw new IllegalArgumentException("crop padding must be in [0,0.5]");
        this.cropPaddingFraction = cropPaddingFraction;
    }

    public Probe createProbe(BufferedImage probeImage) {
        Objects.requireNonNull(probeImage, "probeImage");
        long t0 = System.nanoTime();
        var e = embedder.embed(probeImage);
        double ms = (System.nanoTime() - t0) / 1e6;
        return new Probe(e.vector(), e.vector().length, ms, e.backend(), KAIVehicleVisualPrefilter.signature(probeImage));
    }

    public Result search(Probe probe, BufferedImage targetImage) {
        Objects.requireNonNull(probe, "probe");
        Objects.requireNonNull(targetImage, "targetImage");
        long all0 = System.nanoTime();
        KAIVehicleReIdModel.RuntimeDiagnostics runtimeBefore = embedder.runtimeDiagnostics();
        KAIVehicleDetector.Result dr = detector.detect(targetImage);
        float[] probeVector = probe.embedding();

        KAIVehicleVisualPrefilter.Selection prefilter = KAIVehicleVisualPrefilter.select(
                probe.visualSignature(), targetImage, dr.detections());
        List<KAIVehicleVisualPrefilter.ScoredDetection> selected=prefilter.selected();
        long re0 = System.nanoTime();
        ArrayList<KAIVehicleDetection> detections=new ArrayList<>(selected.size());
        ArrayList<BufferedImage> crops=new ArrayList<>(selected.size());
        for(KAIVehicleVisualPrefilter.ScoredDetection sd:selected){
            KAIVehicleDetection d=sd.detection();
            detections.add(d);
            crops.add(crop(targetImage,d,cropPaddingFraction));
        }

        int preferred=Math.max(1,embedder.preferredBatchSize());
        int configured=Math.max(1,Integer.getInteger("kai.vehicle.search.reidBatch",preferred));
        int initialBatchSize=Math.max(1,Math.min(configured,preferred));
        ArrayList<KAIVehicleReIdModel.Embedding> embeddings=new ArrayList<>(crops.size());
        int physicalBatches=0;
        boolean batchFallback=false;
        int start=0;
        while(start<crops.size()){
            int livePreferred=Math.max(1,embedder.preferredBatchSize());
            int liveBatchSize=Math.max(1,Math.min(configured,livePreferred));
            int end=Math.min(crops.size(),start+liveBatchSize);
            List<BufferedImage> batch=crops.subList(start,end);
            long b0=System.nanoTime();
            try{
                List<KAIVehicleReIdModel.Embedding> got=(batch.size()==1)?List.of(embedder.embed(batch.get(0))):embedder.embedBatch(batch);
                if(got.size()!=batch.size()) throw new IllegalStateException("Vehicle Re-ID batch size mismatch: requested="+batch.size()+" got="+got.size());
                embeddings.addAll(got);
                boolean physical=batch.size()>1 && got.get(0).backend().contains("_BATCH_");
                if(physical) physicalBatches++; else if(batch.size()>1) batchFallback=true;
                if(batch.size()>1) System.out.printf(Locale.ROOT,
                        "[KAI-VEHICLE-REID-BATCH] status=%s size=%d wall.ms=%.3f backend=%s version=V6.32.0%n",
                        physical?"PHYSICAL":"SEQUENTIAL_CONTROL",batch.size(),(System.nanoTime()-b0)/1e6,got.get(0).backend());
            }catch(Throwable ex){
                batchFallback=true;
                System.out.printf(Locale.ROOT,
                        "[KAI-VEHICLE-REID-BATCH] status=FALLBACK size=%d reason=%s action=SEQUENTIAL version=V6.32.0%n",
                        batch.size(),oneLine(ex));
                for(BufferedImage image:batch) embeddings.add(embedder.embed(image));
            }
            start=end;
        }

        List<Hit> unsorted = new ArrayList<>(detections.size());
        for(int i=0;i<detections.size();i++){
            KAIVehicleDetection d=detections.get(i);
            KAIVehicleReIdModel.Embedding e=embeddings.get(i);
            if(e.vector().length!=probe.dimensions())
                throw new IllegalArgumentException("Vehicle Re-ID embedding dimension changed: probe="+probe.dimensions()+" target="+e.vector().length);
            float sim=KAIVehicleReIdModel.cosine(probeVector,e.vector());
            double logicalMs=e.preprocessMs()+e.inferenceMs();
            KAIVehicleVisualPrefilter.ScoredDetection sd=selected.get(i);
            unsorted.add(new Hit(0,d,sim,1f-sim,logicalMs,e.backend(),sd.colorSimilarity(),sd.relativeColorScore()));
        }
        double reIdMs = (System.nanoTime() - re0) / 1e6;
        if(crops.size()>1 && (initialBatchSize>1 || physicalBatches>0 || batchFallback)) System.out.printf(Locale.ROOT,
                "[KAI-VEHICLE-REID-BATCH] RESULT candidates=%d preferred.initial=%d preferred.final=%d configured=%d effective.initial=%d physicalBatches=%d fallback=%s wall.ms=%.3f version=V6.32.0%n",
                crops.size(),preferred,Math.max(1,embedder.preferredBatchSize()),configured,initialBatchSize,physicalBatches,batchFallback,reIdMs);

        unsorted.sort(Comparator
                .comparingDouble((Hit h) -> h.cosineSimilarity()).reversed()
                .thenComparing(Comparator.comparingDouble((Hit h) -> h.detection().confidence()).reversed())
                .thenComparingInt(h -> h.detection().x())
                .thenComparingInt(h -> h.detection().y()));
        List<Hit> ranked = new ArrayList<>(unsorted.size());
        for (int i = 0; i < unsorted.size(); i++) {
            Hit h = unsorted.get(i);
            ranked.add(new Hit(i + 1, h.detection(), h.cosineSimilarity(), h.cosineDistance(), h.cropEmbeddingMs(),
                    h.reIdBackend(), h.colorSimilarity(), h.relativeColorScore()));
        }
        KAIVehicleReIdModel.RuntimeDiagnostics runtimeDelta = embedder.runtimeDiagnostics().delta(runtimeBefore);
        return new Result(probe, ranked, dr, prefilter.stats(), reIdMs, (System.nanoTime() - all0) / 1e6, runtimeDelta);
    }

    public Result search(BufferedImage probeImage, BufferedImage targetImage) {
        Probe probe = createProbe(probeImage);
        return search(probe, targetImage);
    }

    static BufferedImage crop(BufferedImage source, KAIVehicleDetection d, float paddingFraction) {
        int px = Math.round(d.width() * paddingFraction);
        int py = Math.round(d.height() * paddingFraction);
        int x1 = Math.max(0, d.x() - px);
        int y1 = Math.max(0, d.y() - py);
        int x2 = Math.min(source.getWidth(), d.x2() + px);
        int y2 = Math.min(source.getHeight(), d.y2() + py);
        if (x2 <= x1 || y2 <= y1) throw new IllegalArgumentException("empty vehicle crop after clipping");
        BufferedImage out = new BufferedImage(x2 - x1, y2 - y1, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = out.createGraphics();
        try { g.drawImage(source, 0, 0, out.getWidth(), out.getHeight(), x1, y1, x2, y2, null); }
        finally { g.dispose(); }
        return out;
    }

    private static String oneLine(Throwable t){
        Throwable r=t;while(r.getCause()!=null)r=r.getCause();
        return (r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');
    }
}
