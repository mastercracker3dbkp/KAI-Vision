package cl.mc3d.kai.vision.marqo;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;

/** Executes without official Marqo weights; tests only KAI's new catalog module. */
public final class KAIMarqoSkuCatalogSelfTest {
    private static int passed;
    private static final String SHA_A="a".repeat(64), SHA_B="b".repeat(64);
    private static void ok(boolean expression,String name) {
        if(!expression)throw new AssertionError(name);
        passed++;
    }
    private static void expect(Class<? extends Throwable> kind,TestCase body,String name) throws Exception {
        try {body.run();}catch(Throwable ex){
            if(kind.isInstance(ex)){passed++;return;}
            throw new AssertionError(name+": got "+ex,ex);
        }
        throw new AssertionError(name+": expected "+kind.getName());
    }
    @FunctionalInterface private interface TestCase {void run() throws Exception;}
    private static float[] basis(int axis){float[] v=new float[768];v[axis]=1;return v;}
    private static KAIMarqoSkuCatalog.Reference ref(String sku,String id,int axis) {
        return new KAIMarqoSkuCatalog.Reference(sku,id,"Nombre "+sku,"7801234567890",basis(axis));
    }
    public static void main(String[] args) throws Exception {
        Path dir=Files.createTempDirectory("kai-vision-marqo-sku-");Path file=dir.resolve("sku.idx");
        KAIMarqoSkuCatalog db=KAIMarqoSkuCatalog.open(file,SHA_A);
        ok(db.referenceCount()==0&&db.version()==0&&db.indexKind().equals("EXACT_COSINE"),"initial-empty");
        var empty=db.search(basis(1),5,.85,.03);
        ok(empty.status()==KAIMarqoSkuCatalog.RetrievalStatus.UNKNOWN&&empty.candidates().isEmpty(),"unknown-empty");
        db.upsert(ref("SKU-1","IMG-A",0)); db.upsert(ref("SKU-1","IMG-B",1)); db.upsert(ref("SKU-2","IMG-C",2));
        ok(db.referenceCount()==3&&db.skuCount()==2&&db.version()==3,"sku-and-samples");
        var first=db.search(basis(1),10,.85,.04);
        ok(first.status()==KAIMarqoSkuCatalog.RetrievalStatus.MATCH_CANDIDATE &&
            first.candidates().size()==2 && first.candidates().get(0).sku().equals("SKU-1")&&
            first.candidates().get(0).sampleId().equals("IMG-B"),"cosine-best-sample-per-sku");
        ok(db.search(basis(12),5,.85,.02).status()==KAIMarqoSkuCatalog.RetrievalStatus.UNKNOWN,"unknown-threshold");
        float[] tie=basis(1);tie[2]=1;
        ok(db.search(tie,1,.6,.05).status()==KAIMarqoSkuCatalog.RetrievalStatus.AMBIGUOUS,"ties-use-all-skus-even-topk-1");
        KAIMarqoSkuCatalog reloaded=KAIMarqoSkuCatalog.open(file,SHA_A);
        ok(reloaded.version()==3&&reloaded.referenceCount()==3&&reloaded.search(basis(2),2,.5,.01).candidates().get(0).sku().equals("SKU-2"),"durable-reload");
        expect(IOException.class,()->KAIMarqoSkuCatalog.open(file,SHA_B),"other-weights-reindex-required");
        float[] source=basis(17);var item=new KAIMarqoSkuCatalog.Reference("SKU-3","IMG-X","Nombre", "", source);
        source[17]=0;float[] leaked=item.embedding();leaked[17]=0;
        db.upsert(item);
        ok(db.search(basis(17),2,.9,.01).candidates().get(0).sku().equals("SKU-3"),"defensive-vector-copy");
        expect(IllegalArgumentException.class,()->db.upsert(new KAIMarqoSkuCatalog.Reference("X","a","x","",new float[768])),"zero-vector-rejected");
        float[] nan=basis(1);nan[4]=Float.NaN;
        expect(IllegalArgumentException.class,()->db.search(nan,2,.7,.03),"nonfinite-rejected");
        expect(IllegalArgumentException.class,()->db.search(basis(1),2,Double.NaN,.03),"bad-threshold-rejected");
        expect(IllegalArgumentException.class,()->db.search(basis(1),0,.7,.03),"invalid-topk-rejected");
        expect(IllegalArgumentException.class,()->db.replaceAll(List.of(ref("SKU-1","IMG-A",0),ref("SKU-1","IMG-A",1))),"duplicate-sample-rejected");
        ok(db.removeSku("SKU-1")==2&&db.skuCount()==2,"remove-all-sku-references");
        ok(!db.remove("SKU-1","IMG-A")&&db.remove("SKU-3","IMG-X"),"remove-idempotent");
        db.replaceAll(List.of(ref("REFRESH-1","PHOTO-1",9),ref("REFRESH-2","PHOTO-2",10)));
        ok(db.referenceCount()==2&&db.skuCount()==2&&db.search(basis(9),3,.8,.05).candidates().get(0).sku().equals("REFRESH-1"),"atomic-full-refresh");
        var version=db.version();
        Path unavailable=dir.resolve("unavailable-dir");Files.createDirectory(unavailable);
        KAIMarqoSkuCatalog badStorage=KAIMarqoSkuCatalog.open(unavailable.resolve("index"),SHA_A);
        Files.createDirectory(unavailable.resolve("index"));
        expect(IOException.class,()->badStorage.upsert(ref("SKU-FAILED","IMG-1",4)),"write-failure");
        ok(badStorage.version()==0&&badStorage.referenceCount()==0,"failed-commit-does-not-publish");
        CountDownLatch start=new CountDownLatch(1);AtomicReference<Throwable> failure=new AtomicReference<>();
        Thread thread=new Thread(()->{try {start.await();for(int i=0;i<200;i++) {
            var result=db.search(basis(9),2,.8,.05);
            if(result.candidates().isEmpty())throw new AssertionError("missing-snapshot");
        }} catch(Throwable ex) {failure.set(ex);}});
        thread.start();start.countDown();for(int i=0;i<20;i++) db.upsert(ref("NEW-"+i,"IMG",20+i));
        thread.join(10000);
        ok(!thread.isAlive()&&failure.get()==null&&db.version()==version+20,"concurrent-snapshot-search");
        byte[] corrupted=Files.readAllBytes(file);corrupted[corrupted.length-1]^=1;Files.write(file,corrupted);
        expect(IOException.class,()->KAIMarqoSkuCatalog.open(file,SHA_A),"tamper-detected-checksum");
        expect(IllegalArgumentException.class,()->KAIMarqoSkuCatalog.open(file,"not-sha"),"fingerprint-required");
        ok(KAIMarqoSkuKaiCapability.descriptor().id().equals(KAIMarqoSkuKaiCapability.ID) &&
            !KAIMarqoSkuKaiCapability.descriptor().plannerVisible() &&
            !KAIMarqoSkuKaiCapability.imageInferenceEnabled(),"kai-owns-hidden-sku-capability");
        System.out.println("[KAI-MARQO-ITER7] PASS assertions="+passed+" reference-count="+db.referenceCount()+" version="+db.version()+" image-inference-enabled=false owner=KAI");
    }
}
