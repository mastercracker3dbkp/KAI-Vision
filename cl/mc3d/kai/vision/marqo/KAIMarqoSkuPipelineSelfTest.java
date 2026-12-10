package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.ocr.KAIOcrRegion;
import cl.mc3d.kai.ocr.KAIOcrResult;
import cl.mc3d.kai.vision.KAIVehicleDetection;
import cl.mc3d.kai.vision.KAIVehicleDetector;
import java.awt.Polygon;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/** End-to-end synthetic adapter tests; no official Marqo weights and no real CUDA. */
public final class KAIMarqoSkuPipelineSelfTest {
    private static int passed;
    private static void ok(boolean yes,String description) {
        if(!yes)throw new AssertionError(description);
        passed++;
    }
    @FunctionalInterface interface Test {void run() throws Exception;}
    private static void rejects(Class<? extends Throwable> type,Test t,String message)throws Exception {
        try { t.run(); }catch(Throwable ex){
            if(type.isInstance(ex)){passed++;return;}
            throw new AssertionError(message+": "+ex,ex);
        }
        throw new AssertionError(message+": missing "+type);
    }
    private static final int PRODUCT_CLASS=39;
    private static final String CODE="7801234567894";
    private static final String OTHER="7801234567887";
    private static BufferedImage image(){return new BufferedImage(60,40,BufferedImage.TYPE_INT_RGB);}
    private static KAIVehicleDetection det(int x,int y,int w,int h,float confidence,int cls){
        return new KAIVehicleDetection(x,y,w,h,confidence,cls,"product");
    }
    private static KAIVehicleDetector.Result detect(KAIVehicleDetection... ds){
        return new KAIVehicleDetector.Result(List.of(ds),1,2,1,"YOLOX/QA",640,640);
    }
    private static KAIOcrResult text(String value,float confidence){
        KAIOcrRegion region=new KAIOcrRegion(new Polygon(new int[]{0,4,4,0},new int[]{0,0,4,4},4),
                value,confidence,0,null);
        return new KAIOcrResult(List.of(region),"OCR/QA","CPU",1,0,1,2);
    }
    private static float[] vector(int axis){float[] v=new float[768];v[axis]=1;return v;}
    private static KAIMarqoSkuCatalog.Reference ref(String sku,int axis,String barcode){
        return new KAIMarqoSkuCatalog.Reference(sku,"PHOTO","Item "+sku,barcode,vector(axis));
    }
    private static KAIMarqoSkuPipeline.Policy policy(){
        return new KAIMarqoSkuPipeline.Policy(Set.of(PRODUCT_CLASS),.50f,.45f,10,3,3,.8,.02,.80f);
    }
    private static KAIMarqoSkuPipeline pipeline(KAIMarqoSkuCatalog catalog,
                 KAIMarqoSkuPipeline.DetectionPort detector, KAIMarqoSkuPipeline.EmbeddingPort embed,
                 KAIMarqoSkuPipeline.OcrPort ocr,boolean fixture){
        return new KAIMarqoSkuPipeline(detector,embed,ocr,catalog,policy(),fixture);
    }
    private static KAIMarqoSkuPipeline.EmbeddingPort embedding(int axis){
        return x->new KAIMarqoSkuPipeline.Encoding(vector(axis),"CPU",false);
    }
    private static KAIMarqoSkuPipeline.DetectionPort detection(KAIVehicleDetection... boxes){
        return (img,classes,conf,nms)->detect(boxes);
    }
    private static KAIMarqoSkuPipeline.OcrPort ocr(String result,float confidence){
        return x->text(result,confidence);
    }
    public static void main(String[] args)throws Exception {
        Path dir=Files.createTempDirectory("kai-marqo-iter8-");
        try {
            KAIMarqoSkuCatalog catalog=KAIMarqoSkuCatalog.open(dir.resolve("catalog.idx"),"a".repeat(64));
            catalog.upsert(ref("SKU-A",0,CODE));catalog.upsert(ref("SKU-B",1,OTHER));
            ok(KAIMarqoSkuPipeline.validGtin(CODE),"EAN13 checksum valid");
            ok(KAIMarqoSkuPipeline.validGtin("12345670"),"EAN8 checksum valid");
            ok(KAIMarqoSkuPipeline.validGtin("012345678905"),"UPC checksum valid");
            ok(KAIMarqoSkuPipeline.validGtin("00012345678905"),"GTIN14 checksum valid");
            ok(!KAIMarqoSkuPipeline.validGtin("7801234567890"),"invalid checksum rejected");
            ok(!KAIMarqoSkuPipeline.validGtin("780123456789"),"invalid-length 12-digit invalid checksum");
            var full=detection(det(5,7,30,20,.99f,PRODUCT_CLASS));
            var candidate=pipeline(catalog,full,embedding(0),ocr("brand name",1),true).analyze(image());
            ok(candidate.objects().size()==1 && candidate.objects().get(0).state()==KAIMarqoSkuPipeline.State.CANDIDATE,
                    "visual candidate without OCR evidence not confirmed");
            ok(!candidate.finalSkuDecision()&&!candidate.trackingOrCountingPerformed(),"never decides or counts");
            ok(candidate.objects().get(0).candidates().get(0).sku().equals("SKU-A"),"SKU retrieved");
            var verified=pipeline(catalog,full,embedding(0),ocr("EAN: "+CODE,.99f),true).analyze(image()).objects().get(0);
            ok(verified.state()==KAIMarqoSkuPipeline.State.CORROBORATED &&
                    verified.ocrEvidence()==KAIMarqoSkuPipeline.OcrEvidence.MATCH,"GTIN adds corroboration");
            ok(verified.catalogVersion()==catalog.version(),"catalog version returned");
            ok(verified.ocrGtins().contains(CODE),"only valid GTIN retained");
            var mismatch=pipeline(catalog,full,embedding(0),ocr(OTHER,.99f),true).analyze(image()).objects().get(0);
            ok(mismatch.state()==KAIMarqoSkuPipeline.State.CONFLICT &&
                    mismatch.ocrEvidence()==KAIMarqoSkuPipeline.OcrEvidence.MISMATCH,"wrong GTIN conflicts");
            var many=pipeline(catalog,full,embedding(0),ocr(CODE+" / "+OTHER,.99f),true).analyze(image()).objects().get(0);
            ok(many.state()==KAIMarqoSkuPipeline.State.CONFLICT &&
                    many.ocrEvidence()==KAIMarqoSkuPipeline.OcrEvidence.CONFLICT,"several GTIN conflict");
            var low=pipeline(catalog,full,embedding(0),ocr(CODE,.4f),true).analyze(image()).objects().get(0);
            ok(low.state()==KAIMarqoSkuPipeline.State.CANDIDATE,"low OCR confidence ignored");
            var badCheck=pipeline(catalog,full,embedding(0),ocr("7801234567890",1),true).analyze(image()).objects().get(0);
            ok(badCheck.state()==KAIMarqoSkuPipeline.State.CANDIDATE,"invalid OCR check digit ignored");
            var unknown=pipeline(catalog,full,embedding(6),ocr(CODE,1),true).analyze(image()).objects().get(0);
            ok(unknown.state()==KAIMarqoSkuPipeline.State.UNKNOWN,"OCR cannot elevate unknown vector");
            float[] tie=vector(0);tie[1]=1;
            var ambiguous=new KAIMarqoSkuPipeline(full,x->new KAIMarqoSkuPipeline.Encoding(tie,"CPU",false),
                    ocr(CODE,1),catalog,
                    new KAIMarqoSkuPipeline.Policy(Set.of(PRODUCT_CLASS),.5f,.45f,10,3,3,.65,.02,.8f),true)
                    .analyze(image()).objects().get(0);
            ok(ambiguous.state()==KAIMarqoSkuPipeline.State.AMBIGUOUS,"OCR cannot elevate ambiguous vector");
            var clipped=pipeline(catalog,detection(det(55,30,20,20,.9f,PRODUCT_CLASS)),
                    crop->{ok(crop.getWidth()==5 && crop.getHeight()==10,"crop clipped inside frame");
                          return new KAIMarqoSkuPipeline.Encoding(vector(0),"CPU",false);},
                    ocr(CODE,1),true).analyze(image());
            ok(clipped.objects().size()==1,"clipped detection processed");
            AtomicInteger calls=new AtomicInteger();
            var filtered=pipeline(catalog,detection(det(0,0,10,10,.9f,2),
                    det(0,0,10,10,.3f,PRODUCT_CLASS),det(0,0,1,1,.9f,PRODUCT_CLASS),
                    det(2,2,10,10,.9f,PRODUCT_CLASS)),
                    crop->{calls.incrementAndGet();return new KAIMarqoSkuPipeline.Encoding(vector(0),"CUDA_HYBRID",true);},
                    ocr(CODE,1),true).analyze(image());
            ok(filtered.objects().size()==1&&filtered.detectionsSkipped()==3&&calls.get()==1,"skip class confidence and tiny ROI");
            ok(filtered.objects().get(0).executionRoute().equals("CUDA_HYBRID")&&
                    filtered.objects().get(0).recoveredFromGpuFailure(),"CUDA fallback route propagated");
            var embeddingError=pipeline(catalog,full,x->{throw new IOException("internal");},ocr(CODE,1),true).analyze(image()).objects().get(0);
            ok(embeddingError.state()==KAIMarqoSkuPipeline.State.ERROR &&
                    embeddingError.failureCode().equals("EMBEDDING_OR_CATALOG_FAILED"),"embedding failure isolated");
            var ocrError=pipeline(catalog,full,embedding(0),x->{throw new IllegalStateException("oops");},true).analyze(image()).objects().get(0);
            ok(ocrError.state()==KAIMarqoSkuPipeline.State.ERROR &&
                    ocrError.failureCode().equals("OCR_FAILED"),"OCR failure isolated");
            rejects(IOException.class,()->pipeline(catalog,(image,ids,dc,nms)->{throw new IOException("oops");},
                    embedding(0),ocr(CODE,1),true).analyze(image()),"detector failure fail-closed");
            rejects(IllegalStateException.class,()->pipeline(catalog,full,embedding(0),ocr(CODE,1),false).analyze(image()),
                    "production gate cannot be bypassed by setting property");
            System.setProperty(KAIMarqoAvailability.OPT_IN_PROPERTY,"true");
            try { rejects(IllegalStateException.class,()->pipeline(catalog,full,embedding(0),ocr(CODE,1),false).analyze(image()),
                "property opt-in still blocked"); }finally {System.clearProperty(KAIMarqoAvailability.OPT_IN_PROPERTY);}
            rejects(IllegalArgumentException.class,()->new KAIMarqoSkuPipeline.Policy(Set.of(),.5f,.5f,1,3,2,.8,.02,.8f),"missing class IDs rejected");
            rejects(IllegalArgumentException.class,()->new KAIMarqoSkuPipeline.Policy(Set.of(PRODUCT_CLASS),.5f,.5f,1,3,1,.8,.02,.8f),"top K must compare competitors");
            rejects(IllegalArgumentException.class,()->pipeline(catalog,full,embedding(0),ocr(CODE,1),true)
                    .analyze(new BufferedImage(8193,1,BufferedImage.TYPE_INT_RGB)),
                    "oversized source rejected");
            ok(catalog.referenceCount()==2,"existing catalog not mutated");
            System.out.println("[KAI-MARQO-ITER8] PASS assertions="+passed+" inferProduction=false counting=false owner=KAI");
        } finally {
            // Temporary fixture only, never delete a persisted real product catalog.
            Files.deleteIfExists(dir.resolve("catalog.idx"));
            Files.deleteIfExists(dir);
        }
    }
}
