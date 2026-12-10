package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.ocr.KAIOcrRegion;
import cl.mc3d.kai.ocr.KAIOcrResult;
import cl.mc3d.kai.vision.KAIVehicleDetection;
import cl.mc3d.kai.vision.KAIVehicleDetector;
import cl.mc3d.kai.vision.KAIVehicleTracker;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.Polygon;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Iteration 13: repeatable OFFLINE evaluation of server-side integration using
 * real KAI-Vision pipeline, SKU catalog and KAIVehicleTracker contracts.
 *
 * Detector/encoder/OCR are deliberate *fixtures*, not real YOLOX/Marqo/PaddleOCR,
 * and the result MUST NOT be presented as a physical SKU or tracking certificate.
 * No camera inputs, CSF capability publication, model writes or inventory events.
 * No production availability gate is lifted by these tests.
 */
public final class KAIMarqoConveyorQaSelfTest {
    private KAIMarqoConveyorQaSelfTest() { }
    private static final int PRODUCT_CLASS = 39;
    private static final String RED_GTIN = "7801234567894";
    private static final String BLUE_GTIN = "7801234567887";
    private static int checks;
    private static void ok(boolean value, String message) {
        if (!value) throw new AssertionError(message);
        checks++;
    }
    private static float[] basis(int axis) {
        float[] b = new float[768];b[axis] = 1f;return b;
    }
    private static KAIOcrResult ocrText(String string) {
        var polygon = new Polygon(new int[]{0,2,2,0}, new int[]{0,0,2,2}, 4);
        return new KAIOcrResult(List.of(new KAIOcrRegion(polygon,string,.99f,0,null)),
                "PaddleOCR/FIXTURE", "CPU",0,0,0,0);
    }
    private static KAIVehicleDetection box(int x,int y) {
        return new KAIVehicleDetection(x,y,16,16,.98f,PRODUCT_CLASS,"product");
    }
    private static KAIVehicleDetector.Result detected(List<KAIVehicleDetection> ds) {
        return new KAIVehicleDetector.Result(ds,0,0,0,"YOLOX/FIXTURE",640,640);
    }
    private static Color color(int id) {
        return switch (id) {
            case 0 -> new Color(220,0,0);
            case 1 -> new Color(0,0,220);
            default -> new Color(0,220,0);
        };
    }
    private static int colorId(BufferedImage crop) {
        int rgb=crop.getRGB(crop.getWidth()/2,crop.getHeight()/2);
        int r=(rgb>>>16)&255, g=(rgb>>>8)&255, b=rgb&255;
        return r>g && r>b ? 0 : (b>r && b>g ? 1 : 2);
    }
    private static BufferedImage frame(List<KAIVehicleDetection> ds) {
        BufferedImage image=new BufferedImage(90,95,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=image.createGraphics();
        try {
            g.setColor(Color.BLACK);g.fillRect(0,0,90,95);
            for (int i=0;i<ds.size();i++) {
                var d=ds.get(i);g.setColor(color(i));g.fillRect(d.x(),d.y(),d.width(),d.height());
            }
        } finally {g.dispose();}
        return image;
    }
    private static KAIMarqoSkuPipeline.Policy policy() {
        return new KAIMarqoSkuPipeline.Policy(Set.of(PRODUCT_CLASS),.5f,.45f,20,3,3,.80,.02,.8f);
    }
    private static final class QaTracking {
        record TrackEvidence(int previousX,int confirmations,String sku,boolean tainted) { }
        private final KAIVehicleTracker tracker = new KAIVehicleTracker();
        private final Map<Long,TrackEvidence> tracks = new HashMap<>();
        private final Map<String,Integer> counts=new HashMap<>();
        private final Set<Long> counted=new java.util.HashSet<>();
        private long lastUs=-1;
        private int attemptedCrossings;
        /** QA-only counters, not a production tracking or counting service. */
        void observe(long timeUs,KAIMarqoSkuPipeline.Batch batch,int lineX) {
            if(timeUs<=lastUs)throw new IllegalArgumentException("QA_NONMONOTONIC_TIMESTAMP");
            lastUs=timeUs;
            var objects=batch.objects();
            var detections=objects.stream().map(KAIMarqoSkuPipeline.ObjectResult::detection).toList();
            var update=tracker.update(timeUs,detections);
            var byDetection=new IdentityHashMap<KAIVehicleDetection,KAIMarqoSkuPipeline.ObjectResult>();
            for(var o:objects)byDetection.put(o.detection(),o);
            for(long expired:update.expiredTrackIds())tracks.remove(expired);
            for(var observation:update.observations()) {
                var result=byDetection.get(observation.detection());
                if(result==null)throw new AssertionError("QA_MISSING_DETECTION_ASSOCIATION");
                long id=observation.trackId();
                int x=observation.detection().x()+observation.detection().width()/2;
                var previous=tracks.get(id);
                boolean corroborated=result.state()==KAIMarqoSkuPipeline.State.CORROBORATED &&
                        !result.candidates().isEmpty();
                String sku=corroborated ? result.candidates().get(0).sku() : "";
                int confirmed=(corroborated && previous!=null && previous.sku().equals(sku))
                        ? previous.confirmations()+1 : corroborated ? 1 : 0;
                boolean tainted=(previous!=null && previous.tainted()) ||
                        result.state()==KAIMarqoSkuPipeline.State.CONFLICT ||
                        (previous!=null && !previous.sku().isEmpty() &&
                                corroborated && !previous.sku().equals(sku));
                if(previous!=null && previous.previousX()<lineX && x>=lineX) {
                    attemptedCrossings++;
                    if(!tainted && corroborated && confirmed>=2 && counted.add(id))
                        counts.merge(sku,1,Integer::sum);
                }
                tracks.put(id,new TrackEvidence(x,confirmed,sku,tainted));
            }
        }
        int count(String sku) { return counts.getOrDefault(sku,0); }
        int total() {return counts.values().stream().mapToInt(Integer::intValue).sum();}
    }
    private static KAIMarqoSkuPipeline newPipeline(KAIMarqoSkuCatalog catalog,
                KAIMarqoSkuPipeline.DetectionPort det,KAIMarqoSkuPipeline.OcrPort ocr) {
        return new KAIMarqoSkuPipeline(det,
                crop->new KAIMarqoSkuPipeline.Encoding(basis(colorId(crop)),"CPU",false),
                ocr,catalog,policy(),true);
    }
    private static void crossingFixture(KAIMarqoSkuCatalog catalog) throws Exception {
        var current=new AtomicInteger();
        List<List<KAIVehicleDetection>> boxes=new ArrayList<>();
        for(int x:new int[]{8,20,30,35,39})
            boxes.add(List.of(box(x,5),box(x,32),box(x,59)));
        KAIMarqoSkuPipeline.DetectionPort det=(image,classes,confidence,nms)->detected(boxes.get(current.get()));
        KAIMarqoSkuPipeline.OcrPort ocr=crop->{
            int id=colorId(crop);
            // The blue product displays the WRONG but valid GTIN on the line-crossing frame.
            if(id==1 && current.get()==2)return ocrText(RED_GTIN);
            return ocrText(id==0?RED_GTIN:id==1?BLUE_GTIN:"unlisted");
        };
        var pipeline=newPipeline(catalog,det,ocr);
        var qa=new QaTracking();
        long timestamp=1_000_000;
        int corroborated=0,conflicts=0,unknowns=0;
        for(int i=0;i<boxes.size();i++) {
            current.set(i);
            var batch=pipeline.analyze(frame(boxes.get(i)));
            ok(batch.detectionsSeen()==3 && batch.objects().size()==3,"three server detections");
            ok(!batch.finalSkuDecision()&&!batch.trackingOrCountingPerformed(),"pipeline remains evidence-only");
            for(var o:batch.objects()) {
                if(o.state()==KAIMarqoSkuPipeline.State.CORROBORATED)corroborated++;
                if(o.state()==KAIMarqoSkuPipeline.State.CONFLICT)conflicts++;
                if(o.state()==KAIMarqoSkuPipeline.State.UNKNOWN)unknowns++;
            }
            qa.observe(timestamp,batch,35);timestamp+=100_000;
        }
        ok(qa.attemptedCrossings==3,"three tracks crossed once");
        ok(qa.count("SKU-RED")==1,"red object counted once after two corroborations");
        ok(qa.count("SKU-BLUE")==0,"conflicting GTIN never counts");
        ok(qa.total()==1,"unknown and conflict excluded");
        ok(conflicts==1,"mismatched valid GTIN detected");
        ok(unknowns==5,"unknown visual embedding rejected every frame");
        ok(corroborated>=8,"other observations corroborated by catalog and OCR");
        try {qa.observe(timestamp-200000, pipeline.analyze(frame(boxes.get(4))),35);
            throw new AssertionError("out-of-order timestamp accepted");
        } catch(IllegalArgumentException expected){ok(true,"reject out-of-order server frames");}
        System.out.println("[KAI-MARQO-ITER13] crossing=PASS tracks=3 counted=1 conflict=1 unknown=1 no_double_count=true");
    }
    private static void concurrentFixture(KAIMarqoSkuCatalog catalog) throws Exception {
        var ds=List.of(box(10,5));
        var img=frame(ds);
        var pipeline=newPipeline(catalog,(image,classes,confidence,nms)->detected(ds),
                crop->ocrText(RED_GTIN));
        // Warmup avoids interpreting first-use class loading as steady-state latency.
        ok(pipeline.analyze(img).objects().get(0).state()==KAIMarqoSkuPipeline.State.CORROBORATED,
                "warmup corroborated");
        List<Long> durations=Collections.synchronizedList(new ArrayList<>());
        var executor=Executors.newFixedThreadPool(4);
        try {
            List<Future<Integer>> futures=new ArrayList<>();
            for(int worker=0;worker<4;worker++)futures.add(executor.submit((Callable<Integer>)()->{
                int count=0;
                for(int j=0;j<30;j++) {
                    long start=System.nanoTime();
                    var result=pipeline.analyze(img);
                    durations.add(System.nanoTime()-start);
                    if(result.objects().size()!=1 || result.objects().get(0).state()!=
                          KAIMarqoSkuPipeline.State.CORROBORATED)
                        throw new AssertionError("concurrent SKU retrieval became unstable");
                    count++;
                }
                return count;
            }));
            int total=0;
            for(var f:futures)total+=f.get();
            ok(total==120 && durations.size()==120,"120 concurrent pipeline invocations stable");
        } finally {executor.shutdownNow();}
        Collections.sort(durations);
        long p50=durations.get((int)Math.ceil(durations.size()*.50)-1)/1_000_000;
        long p95=durations.get((int)Math.ceil(durations.size()*.95)-1)/1_000_000;
        ok(p95<5000,"synthetic QA p95 under permissive 5s guard");
        ok(catalog.referenceCount()==2,"concurrency does not mutate catalog");
        System.out.println("[KAI-MARQO-ITER13] concurrency=PASS tasks=120 threads=4 " +
                "fixture_p50_ms="+p50+" fixture_p95_ms="+p95+" (NOT_MODEL_PERFORMANCE)");
    }
    public static void main(String[] args) throws Exception {
        Path dir=Files.createTempDirectory("kai-marqo-iter13-");
        Path index=dir.resolve("catalog.idx");
        try {
            var catalog=KAIMarqoSkuCatalog.open(index,"a".repeat(64));
            catalog.upsert(new KAIMarqoSkuCatalog.Reference("SKU-RED","red","Red Item",RED_GTIN,basis(0)));
            catalog.upsert(new KAIMarqoSkuCatalog.Reference("SKU-BLUE","blue","Blue Item",BLUE_GTIN,basis(1)));
            crossingFixture(catalog);
            concurrentFixture(catalog);
            ok(catalog.skuCount()==2,"catalog unchanged");
            ok(!KAIMarqoAvailability.available(),"no synthetic certificate unlocks production");
            System.out.println("[KAI-MARQO-ITER13] PASS checks="+checks+
                " simulation=true modelCertified=false physicalCuda=false production=false owner=KAI");
        } finally {
            Files.deleteIfExists(index);Files.deleteIfExists(dir);
        }
    }
}
