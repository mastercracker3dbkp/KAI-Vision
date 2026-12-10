package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Box;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Review;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Split;
import cl.mc3d.kai.vision.learning.KAIVisualLearningAssistedProposer.*;
import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/** Deterministic synthetic tests: no fake physical checkpoint, CUDA or model certification. */
public final class KAIVisualLearningAssistedProposerSelfTest {
    private static int checks;
    private static final String CHECKPOINT="a".repeat(64);
    private static final String CATALOG="b".repeat(64);
    public static void main(String[] args)throws Exception {
        Path dir=Files.createTempDirectory("kai-assist-region-");
        BufferedImage frame=new BufferedImage(120,90,BufferedImage.TYPE_INT_RGB);
        Path image=dir.resolve("frame.png");
        ImageIO.write(frame,"png",image.toFile());
        KAIVisualLearningRepository repository=new KAIVisualLearningRepository(dir.resolve("corpus"));
        var editor=repository.edit();
        editor.putCategory("plant","Planta");
        editor.importImage(image,"garden.001","gardenA");
        editor.importImage(image,"garden.holdout","gardenA");
        editor.putBox("garden.001",new Box("manual.1","plant",11,11,20,20));
        editor.setSplit("garden.001",Split.TRAIN);
        editor.setSplit("garden.holdout",Split.TRAIN);
        eq(editor.commit().revision(),1L,"Initial revision");
        var previous=repository.current();
        var source=previous.samples().get(0);
        Path catalogFile = dir.resolve("fixture.kaimsku");
        Files.writeString(catalogFile,"original-fixture-catalog-bytes");
        String actualCatalogSha = KAIMarqoSkuCatalog.fingerprintOfWeights(catalogFile);
        AtomicInteger detectorCalls=new AtomicInteger();
        AtomicInteger matcherCalls=new AtomicInteger();
        Detector detector=(picture,p)->{
            detectorCalls.incrementAndGet();
            eq(picture.getWidth(),120,"Detector receives full image");
            return new Detections(List.of(
                new Region(0,.95,5,5,21,31), // person: Marqo does not run
                new Region(4,.94,38,5,26,25), // match
                new Region(4,.84,78,5,26,25), // unknown
                new Region(4,.79,36,42,26,25),// ambiguous
                new Region(4,.69,77,42,26,25),// embedder error
                new Region(4,.98,114,0,80,30), // clipped to 6px, reject
                new Region(4,.10,20,70,22,18), // confidence too low
                new Region(9,.98,20,70,22,18)), "YOLOX/QA");
        };
        Matcher matcher=(crop,p)->{
            int n=matcherCalls.incrementAndGet();
            eq(crop.getWidth(),26,"Marqo crop width");
            eq(crop.getHeight(),25,"Marqo crop height");
            if (n==1)return new Match("MATCH_CANDIDATE","APPLE-01","front",.91,"CPU");
            if (n==2)return new Match("UNKNOWN","","",0,"CPU");
            if (n==3)return new Match("AMBIGUOUS","","",0,"CUDA_HYBRID");
            throw new IllegalStateException("Simulated model error");
        };
        var policy=new Policy(Set.of(0,4),Set.of(4),.3,.45,12,30,3,.70,.06);
        KAIVisualLearningAssistedProposer service=new KAIVisualLearningAssistedProposer(repository,
                detector,matcher,policy,"YOLOX-RETAIL-TEST",CHECKPOINT,actualCatalogSha,42,catalogFile);
        var output=service.propose("garden.001");
        eq(output.revision(),2L,"Committed exactly one revision");
        eq(output.rawRegions(),8,"Detector sees all raw proposals");
        eq(output.proposedRegions(),5,"Five clipped and selected detections");
        eq(output.visualCandidates(),1,"One Marqo candidate");
        eq(output.matcherErrors(),1,"Matcher failure recorded");
        eq(output.backend(),"YOLOX/QA","Detector backend pinned");
        eq(detectorCalls.get(),1,"Single detector invocation");
        eq(matcherCalls.get(),4,"Marqo only on configured classes");
        var proposals=repository.current().proposals();
        eq(proposals.size(),5,"Proposals persisted separately");
        eq(proposals.get(0).matchStatus(),"NOT_APPLICABLE","Human is not an SKU");
        eq(proposals.get(0).sku(),"","Person not auto assigned a SKU");
        eq(proposals.get(1).matchStatus(),"MATCH_CANDIDATE","One candidate");
        eq(proposals.get(1).sku(),"APPLE-01","SKU retained only as proposal");
        eq(proposals.get(1).referenceSampleId(),"front","Reference sample id");
        eq(proposals.get(1).cosine(),.91,"Cosine retained");
        eq(proposals.get(1).checkpointSha256(),CHECKPOINT,"Checkpoint provenance");
        eq(proposals.get(1).catalogSha256(),actualCatalogSha,"Catalog fingerprint");
        eq(proposals.get(1).catalogVersion(),42L,"Catalog version");
        eq(proposals.get(2).matchStatus(),"UNKNOWN","Unknown not an SKU");
        eq(proposals.get(3).matchStatus(),"AMBIGUOUS","Ambiguous not an SKU");
        eq(proposals.get(4).matchStatus(),"ERROR","Error not an SKU");
        eq(proposals.get(4).sku(),"","Failed matcher never assigns SKU");
        eq(proposals.get(1).imageSha256(),source.sha256(),"Pinned image bytes");
        eq(proposals.get(1).width(),26.0,"Real crop geometry");
        eq(repository.current().samples().get(0).boxes().size(),1,"Human approved boxes never mutated");
        eq(repository.current().samples().get(0).boxes().get(0).id(),"manual.1","Existing annotation unchanged");
        eq(repository.current().samples().get(0).review(),Review.DRAFT,"Never auto-approve image");
        eq(repository.current().sourceLinks().size(),0,"No invented Marqo catalog link");
        eq(repository.current().sceneLinks().size(),0,"No invented synthetic scene");
        eq(repository.revision(1).proposals().size(),0,"Older revision still intact");
        eq(repository.revision(2).proposals(),proposals,"Manifest read reconstructs proposals");
        repository.verifyAssets(repository.current()); checks++;
        var wrong=repository.edit();wrong.setSplit("garden.001",Split.VALIDATION);
        expect(IllegalStateException.class,wrong::commit,"Proposal cannot contaminate holdout");
        var approved=repository.edit();approved.setReview("garden.001",Review.APPROVED);
        expect(IllegalStateException.class,approved::commit,"Proposal requires review before approval");
        var forged=repository.edit();
        var p=proposals.get(1);
        expect(IllegalArgumentException.class,()->forged.putRegionProposal(new KAIVisualLearningRepository.RegionProposal(
                "forged","garden.holdout",p.imageSha256().replace('a','b'),p.detectorId(),p.detectorClassId(),
                p.detectorConfidence(),p.x(),p.y(),p.width(),p.height(),p.matchStatus(),p.sku(),
                p.referenceSampleId(),p.cosine(),p.checkpointSha256(),p.catalogSha256(),p.catalogVersion(),p.executionRoute())),
                "Forged image SHA rejected");
        expect(IllegalArgumentException.class,()->new KAIVisualLearningRepository.RegionProposal(
                "bad","garden.001",p.imageSha256(),p.detectorId(),p.detectorClassId(),p.detectorConfidence(),
                p.x(),p.y(),p.width(),p.height(),"UNKNOWN","SKU-NOT-ALLOWED","",0,"","",0,""),
                "Unknown result cannot assign SKU");
        var holdout=repository.edit();
        holdout.setSplit("garden.holdout",Split.VALIDATION);
        // Dataset splitting rules also protect correlated photographs from crossing holdout boundary.
        expect(IllegalStateException.class,holdout::commit,"Same scene group must not cross split");
        // Re-evaluation replaces suggestions but keeps the operator annotation unchanged.
        matcherCalls.set(0);
        var second=service.propose("garden.001");
        eq(second.revision(),3L,"Second detector pass creates new revision");
        eq(repository.current().proposals().size(),5,"No duplicate proposals after rerun");
        eq(repository.revision(2).proposals().size(),5,"Earlier suggestions remain historically readable");
        eq(repository.current().samples().get(0).boxes().size(),1,"Manually drawn box still intact");
        var reset=repository.edit();
        reset.clearRegionProposals("garden.001");
        reset.setReview("garden.001",Review.APPROVED);
        eq(reset.commit().proposals().size(),0,"Human workflow may clear proposals before approval");
        expect(IllegalStateException.class,()->service.propose("garden.001"),"Approved images cannot be proposed");
        var rewind=repository.restore(2);
        eq(rewind.proposals().size(),5,"Snapshot recovery restores advisory proposals");
        eq(rewind.samples().get(0).review(),Review.DRAFT,"Restore review state");
        Files.writeString(catalogFile,"modified-catalog-fixture");
        long stableRevision=repository.current().revision();
        expect(java.io.IOException.class,()->service.propose("garden.001"),
                "Mutated Marqo catalog must fail closed");
        eq(repository.current().revision(),stableRevision,"Catalog mutation cannot commit a dataset revision");
        System.out.println("[KAI-VISION-ASSISTED-PROPOSALS] PASS checks="+checks+
                " detectorCalls="+detectorCalls.get()+" noAutoLabels=true noCSF=true");
    }
    private static void eq(Object actual,Object expected,String message){
        if (!actual.equals(expected)) throw new AssertionError(message+" => "+actual+" != "+expected);
        checks++;
    }
    private static void expect(Class<? extends Throwable> expected, Action op, String message)throws Exception {
        try {op.run();}catch(Throwable t){if (!expected.isInstance(t))throw new AssertionError(message,t);checks++;return;}
        throw new AssertionError("Expected "+expected.getSimpleName()+": "+message);
    }
    @FunctionalInterface interface Action{void run()throws Exception;}
}
