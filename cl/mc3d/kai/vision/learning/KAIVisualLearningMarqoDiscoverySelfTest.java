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

/** Iteration 1: uses the exact committed Swing V1/V2 sidecar wire format. */
public final class KAIVisualLearningMarqoDiscoverySelfTest {
    private static int checks;
    public static void main(String[] args) throws Exception {
        Path root=Files.createTempDirectory("kai-marqo-discovery-");
        Path catalogFile=root.resolve("vehicles.kaimsku");
        Path sedan=root.resolve("sedan.png"), pickup=root.resolve("pickup.png");
        Path lemon=root.resolve("lemon.png"), orphan=root.resolve("orphan.png");
        photo(sedan,0xff113355); photo(pickup,0xff447799);
        photo(lemon,0xffeedd22); photo(orphan,0xff334455);
        String checkpoint="a".repeat(64);
        var catalog=KAIMarqoSkuCatalog.open(catalogFile,checkpoint);
        catalog.upsert(ref("TOYOTA-COROLLA","frontal","Toyota Corolla","",0));
        Path manifest=catalogFile.resolveSibling("vehicles.kaimsku.images.tsv");
        List<Row> rows=new ArrayList<>();
        rows.add(new Row("TOYOTA-COROLLA","frontal","Toyota Corolla","",sedan));
        write(manifest,checkpoint,rows,true);
        var repo=new KAIVisualLearningRepository(root.resolve("learning"));
        var discovery=new KAIVisualLearningMarqoDiscovery(catalogFile,checkpoint,repo);
        var first=discovery.scan();
        eq(first.count(KAIVisualLearningMarqoDiscovery.State.NEW_SKU),1L,"new vehicle SKU");
        eq(first.repositoryRevision(),0L,"read-only repository HEAD");
        eq(first.catalogVersion(),1L,"pinned catalog version");
        eq(Files.readAllBytes(manifest)[0],(byte)'K',"manifest not altered");
        // Existing bridge intentionally imports images without inventing any training boxes.
        var bridge=new KAIVisualLearningMarqoBridge(repo,catalogFile,checkpoint);
        bridge.importReferencePhoto("TOYOTA-COROLLA","frontal",sedan,"corolla-front","corolla-group");
        eq(discovery.scan().count(KAIVisualLearningMarqoDiscovery.State.IMPORTED),1L,"idempotent discovery");
        eq(repo.current().samples().get(0).boxes().size(),0,"no inferred bounding boxes");
        catalog.upsert(ref("TOYOTA-COROLLA","side","Toyota Corolla","",1));
        catalog.upsert(ref("LEMON-001","main","Limon","7801234",2));
        rows.add(new Row("TOYOTA-COROLLA","side","Toyota Corolla","",pickup));
        rows.add(new Row("LEMON-001","main","Limon","7801234",lemon));
        write(manifest,checkpoint,rows,true);
        var updated=discovery.scan();
        eq(updated.count(KAIVisualLearningMarqoDiscovery.State.NEW_REFERENCE),1L,"new viewpoint for known vehicle");
        eq(updated.count(KAIVisualLearningMarqoDiscovery.State.NEW_SKU),1L,"new fruit SKU");
        eq(updated.count(KAIVisualLearningMarqoDiscovery.State.IMPORTED),1L,"existing vehicle retained");
        eq(updated.hasNewReferences(),true,"new references flagged");
        eq(repo.current().revision(),1L,"scan cannot import or mutate learning repository");
        // Photo content changed without committed reindex -> cannot learn it.
        photo(pickup,0xffdd8855);
        eq(discovery.scan().count(KAIVisualLearningMarqoDiscovery.State.PHOTO_CHANGED),1L,"changed photo caught");
        // V1 is readable but cannot authorize training input without SHA-256.
        write(manifest,checkpoint,rows,false);
        eq(discovery.scan().count(KAIVisualLearningMarqoDiscovery.State.PHOTO_UNVERIFIED),3L,"V1 marked unverified");
        write(manifest,checkpoint,rows,true);
        // Orphaned manifest row and missing photo remain non-eligible.
        rows.add(new Row("UNKNOWN-SKU","shot","Unknown","",orphan));
        Files.delete(lemon);
        write(manifest,checkpoint,rows,true);
        var partial=discovery.scan();
        eq(partial.count(KAIVisualLearningMarqoDiscovery.State.NOT_IN_CATALOG),1L,"orphan manifest ignored");
        eq(partial.count(KAIVisualLearningMarqoDiscovery.State.PHOTO_MISSING),1L,"missing source photo flagged");
        // Broken checkpoint reference is a hard error, not an empty catalog.
        Files.writeString(manifest,Files.readString(manifest).replace("SHA256\t"+checkpoint,
                    "SHA256\t"+"b".repeat(64)));
        expect(() -> discovery.scan(),"wrong weights rejected");
        write(manifest,checkpoint,rows,true);
        // Removal is only reported: old repository source provenance stays intact.
        catalog.removeSku("TOYOTA-COROLLA");
        var removed=discovery.scan();
        eq(removed.count(KAIVisualLearningMarqoDiscovery.State.REFERENCE_REMOVED),1L,"historic link marked removed");
        eq(repo.current().sourceLinks().size(),1,"historic learning provenance preserved");
        System.out.println("[KAI-VISION-MARQO-DISCOVERY] PASS checks="+checks+
                " readOnly=true weightsPinned=true javaOnly=true noAutoTraining=true");
    }
    private record Row(String sku,String sample,String title,String gtin,Path photo) {}
    private static void write(Path file,String checkpoint,List<Row> rows,boolean v2) throws Exception {
        var out=new StringBuilder("KAI-MARQO-CATALOG-IMAGES\t").append(v2?"2":"1")
                .append("\nSHA256\t").append(checkpoint).append('\n');
        for (Row row:rows) {
            out.append(enc(row.sku)).append('\t').append(enc(row.sample)).append('\t')
                    .append(enc(row.title)).append('\t').append(enc(row.gtin)).append('\t')
                    .append(enc(row.photo.toAbsolutePath().normalize().toString()));
            if (v2) out.append('\t').append(Files.exists(row.photo)?sha(row.photo):"");
            out.append('\n');
        }
        Files.writeString(file,out.toString(),StandardCharsets.UTF_8);
    }
    private static String enc(String val) {return Base64.getUrlEncoder().withoutPadding().encodeToString(val.getBytes(StandardCharsets.UTF_8));}
    private static String sha(Path path) throws Exception {return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(path)));}
    private static KAIMarqoSkuCatalog.Reference ref(String sku,String sample,String title,String barcode,int index) {
        var embedding=new float[KAIMarqoSkuCatalog.DIMENSIONS];embedding[index]=1;
        return new KAIMarqoSkuCatalog.Reference(sku,sample,title,barcode,embedding);
    }
    private static void photo(Path path,int argb) throws IOException {
        var image=new BufferedImage(12,12,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<12;y++)for(int x=0;x<12;x++)image.setRGB(x,y,argb);
        if(!ImageIO.write(image,"png",path.toFile()))throw new IOException("No PNG writer");
    }
    private static void eq(Object actual,Object expected,String msg) {
        if(!actual.equals(expected))throw new AssertionError(msg+": "+actual+" != "+expected);
        checks++;
    }
    private static void expect(Action action,String msg) throws Exception {
        try {action.run();}catch(IOException expected) {checks++;return;}
        throw new AssertionError(msg);
    }
    @FunctionalInterface private interface Action {void run() throws Exception;}
}
