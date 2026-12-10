package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.awt.Color;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import javax.imageio.ImageIO;

/** Real .kaimsku serialization + repository persistence; only the embeddings are synthetic. */
public final class KAIVisualLearningMarqoBridgeSelfTest {
    private static int assertions;
    public static void main(String[] args) throws Exception {
        Path tmp=Files.createTempDirectory("kai-vision-bridge-iter3-");
        Path catalogFile=tmp.resolve("products.kaimsku");
        Path photo1=tmp.resolve("apple.png"), photo2=tmp.resolve("person.png");
        create(photo1,Color.RED);create(photo2,Color.BLUE);
        String checkpoint="a".repeat(64);
        var catalog=KAIMarqoSkuCatalog.open(catalogFile,checkpoint);
        eq(catalog.referenceCount(),0,"new empty catalog");
        catalog.upsert(new KAIMarqoSkuCatalog.Reference("SKU-APPLE","a-01","Manzana","1234567890123",vector(0)));
        catalog.upsert(new KAIMarqoSkuCatalog.Reference("SKU-PERSON","p-01","Persona maqueta","",vector(1)));
        String initialHash=KAIMarqoSkuCatalog.fingerprintOfWeights(catalogFile);
        var repository=new KAIVisualLearningRepository(tmp.resolve("learning"));
        var bridge=new KAIVisualLearningMarqoBridge(repository,catalogFile,checkpoint);
        eq(bridge.catalogVersion(),2L,"catalog version captured");
        eq(bridge.catalogSha256(),initialHash,"catalog checksum captured");

        var batch=bridge.importReferencePhotos(List.of(
          new KAIVisualLearningMarqoBridge.ReferencePhoto("SKU-APPLE","a-01",photo1,"apple-001","g-apple"),
          new KAIVisualLearningMarqoBridge.ReferencePhoto("SKU-PERSON","p-01",photo2,"person-001","g-person")));
        eq(batch.importedImages(),2,"two references imported in one transaction");
        eq(batch.datasetRevision(),1L,"one dataset snapshot");
        eq(KAIMarqoSkuCatalog.fingerprintOfWeights(catalogFile),initialHash,"catalog remains unmodified");
        var reopen=new KAIVisualLearningRepository(repository.root());
        var snap=reopen.current();
        eq(snap.samples().size(),2,"two learning images persisted");
        eq(snap.sourceLinks().size(),2,"two provenance records persisted");
        eq(snap.samples().get(0).boxes().size(),0,"no fake bounding box generated");
        eq(snap.samples().get(0).review(),KAIVisualLearningRepository.Review.DRAFT,"never auto-approved");
        eq(snap.samples().get(0).split(),KAIVisualLearningRepository.Split.UNASSIGNED,"not secretly assigned to train");
        eq(snap.sourceLinks().get(0).sku(),"SKU-APPLE","sku stored separately from class");
        eq(snap.sourceLinks().get(0).referenceSampleId(),"a-01","reference sample preserved");
        eq(snap.sourceLinks().get(0).catalogSha256(),initialHash,"original catalog pinned");
        eq(snap.sourceLinks().get(0).checkpointSha256(),checkpoint,"checkpoint pinned");
        eq(snap.sourceLinks().get(0).imageSha256(),snap.samples().get(0).sha256(),"image bytes pinned");
        reopen.verifyAssets(snap);
        var inspect=bridge.verifyLinks(snap);
        eq(inspect.links().size(),2,"report contains each link");
        eq(inspect.links().get(0).status(),KAIVisualLearningMarqoBridge.LinkStatus.CURRENT,"live association verified");
        eq(inspect.links().get(1).status(),KAIVisualLearningMarqoBridge.LinkStatus.CURRENT,"second association verified");

        expect(IllegalArgumentException.class, ()->bridge.importReferencePhoto("SKU-APPLE","bad-id",photo1,"bad-001","g3"),
               "unknown reference blocked");
        eq(reopen.current().revision(),1L,"unknown ref did not commit");
        expect(IllegalArgumentException.class, ()->bridge.importReferencePhoto("SKU-APPLE","a-01",photo1,"apple-001","g3"),
               "duplicate learning sample blocked");
        eq(reopen.current().revision(),1L,"duplicate did not commit");
        expect(IOException.class, ()->new KAIVisualLearningMarqoBridge(reopen,catalogFile,"b".repeat(64)),
               "wrong original weights checksum rejected");

        // Manual editor doesn't lose the provenance and cannot silently approve unannotated photos.
        var edit=reopen.edit();
        edit.putCategory("fruit","Fruta");
        edit.putBox("apple-001",new KAIVisualLearningRepository.Box("box-a","fruit",1,1,8,8));
        edit.setReview("apple-001",KAIVisualLearningRepository.Review.APPROVED);
        var approved=edit.commit();
        eq(approved.sourceLinks().size(),2,"manual annotations retain both links");
        eq(approved.samples().get(0).review(),KAIVisualLearningRepository.Review.APPROVED,"approval only after manual box");
        eq(bridge.verifyLinks(approved).links().get(0).status(),KAIVisualLearningMarqoBridge.LinkStatus.CURRENT,
           "manual annotated revisions still point to original catalog");
        var oldSnap=reopen.revision(1);
        eq(oldSnap.sourceLinks().size(),2,"immutable old version retained");

        // Deletion removes associated provenance atomically; restore recreates source links.
        var removal=reopen.edit(); removal.removeImage("person-001"); var shorter=removal.commit();
        eq(shorter.sourceLinks().size(),1,"deleted image loses link");
        var restored=reopen.restore(2);
        eq(restored.sourceLinks().size(),2,"historic link restored");

        // Catalog file replaced with a newer valid snapshot does not retroactively alter dataset.
        catalog.upsert(new KAIMarqoSkuCatalog.Reference("SKU-BANANA","b-01","Banana","",vector(2)));
        eq(bridge.verifyLinks(restored).links().get(0).status(),
             KAIVisualLearningMarqoBridge.LinkStatus.CATALOG_CHANGED,"changed catalog detected");
        expect(IOException.class, ()->bridge.importReferencePhoto("SKU-APPLE","a-01",photo1,"new-001","g4"),
               "stale catalog cannot be used for new import");
        eq(reopen.current().revision(),4L,"stale catalog did not commit");
        var fresh=new KAIVisualLearningMarqoBridge(reopen,catalogFile,checkpoint);
        eq(fresh.catalogVersion(),3L,"new catalog revision reopened");
        eq(fresh.verifyLinks(restored).links().get(0).status(),
             KAIVisualLearningMarqoBridge.LinkStatus.CATALOG_CHANGED,"historical binding remains pinned");
        var newBatch=fresh.importReferencePhoto("SKU-BANANA","b-01",photo1,"banana-001","g5");
        eq(newBatch.datasetRevision(),5L,"new catalog imports remain versioned");
        var latest=reopen.current();
        eq(latest.sourceLinks().get(2).catalogVersion(),3L,"new provenance records updated catalog version");

        // A doctored asset must fail verification before a trainer can consume it.
        Path asset=reopen.assetPath(latest.samples().get(0));
        byte[] bytes=Files.readAllBytes(asset);
        Files.writeString(asset,"forged");
        expect(IOException.class,()->fresh.verifyLinks(latest),"tampered images rejected");
        Files.write(asset,bytes);
        eq(fresh.verifyLinks(latest).linkedImages(),3,"restored original bytes pass");
        // Fake/mismatched provenance fails closed.
        var fakeEdit=reopen.edit();
        expect(IllegalArgumentException.class,()->fakeEdit.putSourceLink(new KAIVisualLearningRepository.SourceLink(
          "apple-001","SKU-APPLE","a-01",KAIMarqoSkuCatalog.MODEL_ID,checkpoint,initialHash,2,"0".repeat(64))),
          "image hash mismatch rejected");
        expect(IllegalArgumentException.class,()->fakeEdit.putSourceLink(new KAIVisualLearningRepository.SourceLink(
          "not-in-dataset","SKU-APPLE","a-01",KAIMarqoSkuCatalog.MODEL_ID,checkpoint,initialHash,2,"0".repeat(64))),
          "missing image rejected");
        eq(reopen.current().revision(),5L,"rejected provenance did not mutate HEAD");
        System.out.println("[KAI-VISION-MARQO-LEARNING-BRIDGE] PASS checks="+assertions
             +" datasetRevision=5 catalogVersion=3 noAnnotationsInvented=true noCsf=true");
    }
    private static void create(Path path,Color color) throws IOException {
        BufferedImage b=new BufferedImage(18,12,BufferedImage.TYPE_INT_RGB);
        var g=b.createGraphics();try{g.setColor(color);g.fillRect(0,0,18,12);}finally{g.dispose();}
        if(!ImageIO.write(b,"png",path.toFile()))throw new IOException("Fixture image error");
    }
    private static float[] vector(int i) {float[] a=new float[KAIMarqoSkuCatalog.DIMENSIONS];a[i]=1;return a;}
    private static void eq(Object got,Object expected,String msg) {
        if(!Objects.equals(got,expected))throw new AssertionError(msg+" got="+got+" expected="+expected);
        assertions++;
    }
    private static void expect(Class<? extends Throwable> kind, Throwing run, String msg) throws Exception {
        try{run.run();}catch(Throwable ex){if(!kind.isInstance(ex))throw new AssertionError(msg+": "+ex,ex);assertions++;return;}
        throw new AssertionError(msg+" expected "+kind.getName());
    }
    @FunctionalInterface private interface Throwing { void run() throws Exception; }
}
