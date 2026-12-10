package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.Base64;
import java.util.HexFormat;
import javax.imageio.ImageIO;

/** On-disk catalog + metadata test, never relies on mock JSON or invented detections. */
public final class KAIVisualLearningMarqoMetadataSelfTest {
    private static final String CHECKPOINT = "8".repeat(64);
    private static int checks;
    public static void main(String[] ignored) throws Exception {
        Path home = Files.createTempDirectory("kai-marqo-metadata-");
        try {
            Path catalog = home.resolve("cars.kaimsku");
            Path manifest = home.resolve("cars.kaimsku.images.tsv");
            Path toyota = home.resolve("toyota-front.png");
            Path second = home.resolve("toyota-side.png");
            picture(toyota,0xff446688);picture(second,0xffbb8877);
            var marqo=KAIMarqoSkuCatalog.open(catalog,CHECKPOINT);
            marqo.upsert(ref("COROLLA-01","front","Toyota Corolla","",0));
            marqo.upsert(ref("COROLLA-01","side","Toyota Corolla","",1));
            Files.writeString(manifest, manifest(toyota, second, false),StandardCharsets.UTF_8);
            var repo=new KAIVisualLearningRepository(home.resolve("dataset"));
            var view=new KAIVisualLearningMarqoMetadata(catalog,CHECKPOINT,repo);
            var pending=view.scan();
            eq(pending.articles().size(),1,"one article before sync");
            eq(pending.articles().get(0).pending(),2,"two pending images");
            eq(pending.articles().get(0).imported(),0,"no imports before sync");
            eq(pending.articles().get(0).catalogTitle(),"Toyota Corolla","original catalog title retained");
            eq(pending.articles().get(0).readyForProposal(),false,"not ready before import");
            var sync=new KAIVisualLearningMarqoSynchronizer(catalog,CHECKPOINT,repo);
            eq(sync.synchronize().imported(),2,"two images actually imported");
            var imported=view.scan();
            eq(imported.repositoryRevision(),1L,"metadata includes committed revision");
            eq(imported.importedReferences(),2,"two imported references");
            eq(imported.articles().get(0).pending(),0,"no pending references");
            eq(imported.articles().get(0).blocked(),0,"no blocked references");
            eq(imported.articles().get(0).readyForProposal(),true,"available for proposal only");
            eq(repo.current().categories().size(),0,"no inferred YOLOX class");
            eq(repo.current().samples().get(0).boxes().size(),0,"no invented YOLOX boxes");
            eq(repo.current().samples().get(0).review(),KAIVisualLearningRepository.Review.DRAFT,"remains draft");
            check(imported.articles().get(0).references().stream().allMatch(
                  r -> r.status()==KAIVisualLearningMarqoMetadata.ReferenceStatus.IMPORTED &&
                       !r.imageId().isBlank()),"provenance IDs available");
            check(imported.catalogSha256().matches("[0-9a-f]{64}"),"catalog SHA pinned");
            check(imported.articles().get(0).references().stream().allMatch(
                    r -> imported.catalogSha256().equals(r.sourceCatalogSha256()) &&
                         imported.catalogVersion()==r.sourceCatalogVersion() &&
                         CHECKPOINT.equals(r.sourceCheckpointSha256())),"per-photo original provenance pinned");
            check(imported.checkpointSha256().equals(CHECKPOINT),"checkpoint SHA pinned");
            eq(sync.synchronize().imported(),0,"idempotent after success");
            picture(second,0xffabcdee); // source changed: corpus unchanged; metadata reports blocked
            var blocked=view.scan();
            eq(blocked.articles().get(0).blocked(),1,"modified source excluded");
            eq(blocked.articles().get(0).imported(),1,"unchanged source remains visible");
            eq(repo.current().revision(),1L,"no corpus mutation by metadata scan");
            eq(view.scan().repositoryRevision(),1L,"repeated scan is read-only");
            System.out.println("[KAI-VISION-MARQO-METADATA] PASS checks="+checks+
                    " noInventedLabels=true readOnly=true sourceShaPinned=true");
        } finally {
            try (var paths=Files.walk(home)) {
                paths.sorted(java.util.Comparator.reverseOrder()).forEach(p->{try{Files.deleteIfExists(p);}catch(Exception ignored2){}});
            }
        }
    }
    private static KAIMarqoSkuCatalog.Reference ref(String sku,String sample,String title,String barcode,int idx){
        float[] e=new float[KAIMarqoSkuCatalog.DIMENSIONS]; e[idx]=1;
        return new KAIMarqoSkuCatalog.Reference(sku,sample,title,barcode,e);
    }
    private static String manifest(Path front,Path side, boolean unused) throws Exception {
        return "KAI-MARQO-CATALOG-IMAGES\t2\nSHA256\t"+CHECKPOINT+"\n"
                + line("COROLLA-01","front","Toyota Corolla","",front)
                + line("COROLLA-01","side","Toyota Corolla","",side);
    }
    private static String line(String sku,String sample,String title,String barcode,Path photo) throws Exception {
        return enc(sku)+"\t"+enc(sample)+"\t"+enc(title)+"\t"+enc(barcode)+"\t"+enc(photo.toString())+"\t"+sha(photo)+"\n";
    }
    private static String enc(String x){return Base64.getUrlEncoder().withoutPadding().encodeToString(x.getBytes(StandardCharsets.UTF_8));}
    private static String sha(Path p)throws Exception{return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(p)));}
    private static void picture(Path p,int color)throws Exception{
        var b=new BufferedImage(20,16,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<16;y++)for(int x=0;x<20;x++)b.setRGB(x,y,color);
        if(!ImageIO.write(b,"png",p.toFile()))throw new java.io.IOException("Missing PNG writer");
    }
    private static void check(boolean ok,String name){if(!ok)throw new AssertionError(name);checks++;}
    private static void eq(Object got,Object expected,String name){check(got.equals(expected),name+" got="+got+" expected="+expected);}
}
