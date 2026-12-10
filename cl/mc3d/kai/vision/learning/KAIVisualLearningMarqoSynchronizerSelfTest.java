package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HexFormat;
import java.util.List;
import javax.imageio.ImageIO;

/** Real Java image/catalog/sidecar/repository integration test, no stubs. */
public final class KAIVisualLearningMarqoSynchronizerSelfTest {
    private static int checks;
    private static final String CP = "b".repeat(64);
    private record Row(String sku, String ref, String title, String gtin, Path path) {}
    public static void main(String[] args) throws Exception {
        Path home=Files.createTempDirectory("kai-marqo-autoimport-");
        Path catalogFile=home.resolve("cars.kaimsku");
        Path sidecar=home.resolve("cars.kaimsku.images.tsv");
        Path car1=home.resolve("toyota-front.png"), car2=home.resolve("toyota-side.png");
        Path lemon=home.resolve("lemon.png"), extra=home.resolve("extra.png");
        picture(car1, 0xff214c7e); picture(car2, 0xff45772a);
        picture(lemon,0xfff7d91e); picture(extra,0xff777777);
        var cat=KAIMarqoSkuCatalog.open(catalogFile,CP);
        cat.upsert(ref("TOYOTA-COROLLA", "front", "Toyota Corolla", "", 0));
        cat.upsert(ref("TOYOTA-COROLLA", "side", "Toyota Corolla", "", 1));
        var rows=new ArrayList<Row>();
        rows.add(new Row("TOYOTA-COROLLA","front","Toyota Corolla","",car1));
        rows.add(new Row("TOYOTA-COROLLA","side","Toyota Corolla","",car2));
        write(sidecar,rows,true);
        var repo=new KAIVisualLearningRepository(home.resolve("learning"));
        var sync=new KAIVisualLearningMarqoSynchronizer(catalogFile,CP,repo);
        var first=sync.synchronize();
        eq(first.imported(),2,"two committed vehicle views imported");
        eq(first.repositoryRevision(),1L,"one atomic revision for batch");
        eq(first.importedImageIds().size(),2,"stable IDs for two photos");
        var snap=repo.current();
        eq(snap.samples().size(),2,"dataset image count");
        eq(snap.sourceLinks().size(),2,"catalog provenance links");
        eq(snap.categories().size(),0,"no invented category labels");
        eq(snap.samples().get(0).review(),KAIVisualLearningRepository.Review.DRAFT,"draft default");
        eq(snap.samples().get(0).split(),KAIVisualLearningRepository.Split.UNASSIGNED,"no data leakage into test");
        eq(snap.samples().get(0).boxes().size(),0,"no invented bounding boxes");
        eq(snap.samples().get(0).groupId(),snap.samples().get(1).groupId(),"same SKU split group");
        repo.verifyAssets(snap); ok("all imported bytes match content-addressed assets");
        var repeat=sync.synchronize();
        eq(repeat.imported(),0,"repeated sync is idempotent");
        eq(repo.current().revision(),1L,"idempotent sync creates no revision");
        eq(repeat.count(KAIVisualLearningMarqoDiscovery.State.IMPORTED),2L,"two existing views retained");
        // Existing review/holdout samples must not be modified by subsequent imports.
        var editor=repo.edit();
        editor.putCategory("car","Car");
        editor.putBox(snap.samples().get(0).id(),new KAIVisualLearningRepository.Box("verified","car",1,1,5,5));
        editor.setSplit(snap.samples().get(0).id(),KAIVisualLearningRepository.Split.TEST);
        editor.setReview(snap.samples().get(0).id(),KAIVisualLearningRepository.Review.APPROVED);
        editor.commit();
        cat.upsert(ref("LEMON-001","main","Limon","78000001",2));
        rows.add(new Row("LEMON-001","main","Limon","78000001",lemon));
        write(sidecar,rows,true);
        var second=sync.synchronize();
        eq(second.imported(),1,"new fruit imported");
        eq(second.count(KAIVisualLearningMarqoDiscovery.State.IMPORTED),2L,"previous links preserved");
        var previous=repo.current().samples().stream().filter(s->s.id().equals(snap.samples().get(0).id())).findFirst().orElseThrow();
        eq(previous.review(),KAIVisualLearningRepository.Review.APPROVED,"review preserved");
        eq(previous.split(),KAIVisualLearningRepository.Split.TEST,"holdout split preserved");
        eq(previous.boxes().size(),1,"manual annotation preserved");
        // A committed V1 sidecar must not silently authorize an import.
        cat.upsert(ref("BOLT-001","main","Bolt","",3));
        rows.add(new Row("BOLT-001","main","Bolt","",extra));
        write(sidecar,rows,false);
        var v1=sync.synchronize();
        eq(v1.imported(),0,"V1 not used for unverified import");
        eq(v1.count(KAIVisualLearningMarqoDiscovery.State.PHOTO_UNVERIFIED),4L,"V1 visible as blocked");
        write(sidecar,rows,true);
        // SHA mismatch blocks the altered photograph (does not repair labels).
        String original=sha(extra);
        picture(extra,0xfff2afc9);
        var changed=sync.synchronize();
        eq(changed.imported(),0,"mutated photo not imported");
        eq(changed.count(KAIVisualLearningMarqoDiscovery.State.PHOTO_CHANGED),1L,"mutation diagnosed");
        eq(repo.current().sourceLinks().size(),3,"no counterfeit link committed");
        write(sidecar,rows,true);
        var fourth=sync.synchronize();
        eq(fourth.imported(),1,"verified photo imported after sidecar recommit");
        eq(repo.current().sourceLinks().size(),4,"four genuine photo references");
        eq(original.equals(sha(extra)),false,"photo really changed");
        eq(sync.synchronize().imported(),0,"second replay idempotent");
        // Direct verified bridge rejects stale photos, metadata and dataset revision.
        cat.upsert(ref("EXTRA-001","extra","New cargo","",4));
        rows.add(new Row("EXTRA-001","extra","New cargo","",extra));
        write(sidecar,rows,true);
        var bridge=new KAIVisualLearningMarqoBridge(repo,catalogFile,CP);
        String sidecarPinned=sha(sidecar);
        long rev=repo.current().revision();
        var proposed=new KAIVisualLearningMarqoBridge.ReferencePhoto("EXTRA-001","extra",extra,
                "mq-direct-case","mqg-direct-case");
        var verified=List.of(new KAIVisualLearningMarqoBridge.VerifiedReferencePhoto(proposed,sha(extra)));
        picture(extra,0xff182b3c);
        expect(() -> bridge.importVerifiedReferencePhotos(verified,sidecar,sidecarPinned,rev),
                "stale photo rejected before commit");
        eq(repo.current().revision(),rev,"HEAD unchanged after photo race");
        write(sidecar,rows,true);
        expect(() -> bridge.importVerifiedReferencePhotos(verified,sidecar,sidecarPinned,rev),
                "changed sidecar rejected before commit");
        eq(repo.current().revision(),rev,"HEAD unchanged after sidecar race");
        // Force stale repository revision by an independent legitimate edit.
        var bridge2=new KAIVisualLearningMarqoBridge(repo,catalogFile,CP);
        var ed2=repo.edit();ed2.putCategory("misc","Misc");ed2.commit();
        expectConcurrent(() -> bridge2.importVerifiedReferencePhotos(
                List.of(new KAIVisualLearningMarqoBridge.VerifiedReferencePhoto(proposed,sha(extra))),
                sidecar,sha(sidecar),rev),"stale repository rejected");
        eq(sync.synchronize().imported(),1,"latest committed source imported by retry");
        // sidecar checkpoint mismatch: hard failure, no mutation.
        String m=Files.readString(sidecar);
        Files.writeString(sidecar,m.replace("SHA256\t"+CP,"SHA256\t"+"e".repeat(64)));
        long stable=repo.current().revision();
        expect(() -> sync.synchronize(),"checkpoint mismatch rejected");
        eq(repo.current().revision(),stable,"checkpoint fault does not publish");
        // No implicit modification of original catalog or source photos.
        eq(cat.references().size(),5,"all Marqo references retained");
        eq(repo.current().samples().size(),5,"five imported learning images");
        // The optional background worker must surface faults, recover, and stop.
        var notified = new java.util.concurrent.CountDownLatch(1);
        var observed = new java.util.concurrent.atomic.AtomicReference<KAIVisualLearningMarqoSyncService.Outcome>();
        try (var worker = new KAIVisualLearningMarqoSyncService(sync,
                java.time.Duration.ofSeconds(1), outcome -> {
                    observed.set(outcome);
                    notified.countDown();
                })) {
            eq(notified.await(3,java.util.concurrent.TimeUnit.SECONDS),true,"periodic worker invoked");
            eq(observed.get().succeeded(),false,"worker reports invalid checkpoint");
            Files.writeString(sidecar,m); // Repair catalog metadata for next run.
            long deadline=System.nanoTime()+java.util.concurrent.TimeUnit.SECONDS.toNanos(4);
            while ((observed.get()==null || !observed.get().succeeded()) && System.nanoTime()<deadline)
                Thread.sleep(100);
            eq(observed.get().succeeded(),true,"periodic worker recovers after correction");
            eq(repo.current().revision(),stable,"periodic idempotence");
        }
        System.out.println("[KAI-VISION-MARQO-SYNCHRONIZER] PASS checks="+checks+
                " javaOnly=true transactional=true noAutoBoxes=true readOnlyMarqo=true");
    }
    private static KAIMarqoSkuCatalog.Reference ref(String sku,String sample,String title,String barcode,int idx){
        var v=new float[KAIMarqoSkuCatalog.DIMENSIONS];v[idx]=1;
        return new KAIMarqoSkuCatalog.Reference(sku,sample,title,barcode,v);
    }
    private static void write(Path path,List<Row> rows,boolean v2) throws Exception {
        var content=new StringBuilder("KAI-MARQO-CATALOG-IMAGES\t"+(v2?"2":"1")+"\nSHA256\t"+CP+"\n");
        for(var row:rows) {
            content.append(enc(row.sku())).append('\t').append(enc(row.ref())).append('\t')
                   .append(enc(row.title())).append('\t').append(enc(row.gtin())).append('\t')
                   .append(enc(row.path().toAbsolutePath().normalize().toString()));
            if(v2) content.append('\t').append(Files.exists(row.path())?sha(row.path()):"");
            content.append('\n');
        }
        Files.writeString(path,content,StandardCharsets.UTF_8);
    }
    private static String sha(Path path) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(path)));
    }
    private static String enc(String v) {return Base64.getUrlEncoder().withoutPadding().encodeToString(v.getBytes(StandardCharsets.UTF_8));}
    private static void picture(Path p,int argb) throws IOException {
        var img=new BufferedImage(16,12,BufferedImage.TYPE_INT_RGB);
        for (int y=0;y<img.getHeight();y++) for(int x=0;x<img.getWidth();x++)img.setRGB(x,y,argb);
        if(!ImageIO.write(img,"png",p.toFile()))throw new IOException("No PNG writer");
    }
    private static void ok(String msg){checks++;}
    private static void eq(Object a,Object b,String msg){if(!a.equals(b))throw new AssertionError(msg+": "+a+" != "+b);checks++;}
    @FunctionalInterface private interface Action {void run() throws Exception;}
    private static void expect(Action action,String msg) throws Exception {
        try {action.run();} catch (IOException ex) { checks++;return; }
        throw new AssertionError(msg);
    }
    private static void expectConcurrent(Action action,String msg) throws Exception {
        try {action.run();} catch (java.util.ConcurrentModificationException ex) { checks++;return; }
        throw new AssertionError(msg);
    }
}
