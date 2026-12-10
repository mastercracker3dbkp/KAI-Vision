package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/** Isolated geometry + injected embedding fixtures; NOT real-camera precision certification. */
public final class KAIVisualLearningGeneralMarqoCandidatesSelfTest {
    private static int checks;
    private static final String SHA = "a".repeat(64);
    private static void ok(boolean good, String label) {if(!good) throw new AssertionError(label);checks++;}
    private static void eq(Object got, Object want, String label) {
        if(!got.equals(want))throw new AssertionError(label+": "+got+" != "+want);checks++;
    }
    @FunctionalInterface interface Action { void call() throws Exception; }
    private static void throwsType(Class<? extends Throwable> klass, Action a, String label)throws Exception {
        try{a.call();}catch(Throwable ex){if(!klass.isInstance(ex))throw new AssertionError(label,ex);checks++;return;}
        throw new AssertionError(label+" expected exception");
    }
    private static float[] basis(int axis){float[] a=new float[768];a[axis]=1;return a;}
    private static KAIVisualLearningGeneralMarqoCandidates.Encoded embed(int axis) {
        return new KAIVisualLearningGeneralMarqoCandidates.Encoded(basis(axis),"QA_FIXTURE_ONLY");
    }
    public static void main(String[] args)throws Exception {
        var folder=Files.createTempDirectory("kai-general-marqo-");
        var catalog=KAIMarqoSkuCatalog.open(folder.resolve("items.kaimsku"),SHA);
        catalog.upsert(new KAIMarqoSkuCatalog.Reference("TOYOTA-COROLLA", "front", "Toyota Corolla", "",basis(0)));
        catalog.upsert(new KAIMarqoSkuCatalog.Reference("FORD-RANGER", "front", "Ford Ranger", "",basis(1)));
        var policy=KAIVisualLearningGeneralMarqoCandidates.Policy.defaults();
        BufferedImage frame=new BufferedImage(320,240,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=frame.createGraphics();g.setColor(Color.GRAY);g.fillRect(0,0,320,240);
        g.setColor(Color.RED);g.fillRect(4,8,90,55);g.setColor(Color.BLUE);g.fillRect(160,70,100,65);g.dispose();
        var known = new KAIVisualLearningGeneralRegionFusion.KnownRegion(2,.96,4,8,90,55);
        var proposals=List.of(new KAIVisualLearningGeneralRegionProposer.Candidate(160,70,100,65,.72,
                KAIVisualLearningGeneralRegionProposer.Source.BORDER_CONTRAST));
        var regions=KAIVisualLearningGeneralRegionFusion.combine(List.of(known),proposals,320,240,10,.55);
        eq(regions.size(),2,"Known and unknown boxes survive");
        AtomicInteger calls=new AtomicInteger();
        var matcher=new KAIVisualLearningGeneralMarqoCandidates(catalog,policy,crop->{
            calls.incrementAndGet();ok(crop.getWidth()>0&&crop.getHeight()>0,"Crop valid");
            return embed(calls.get()==1?0:1);
        });
        var result=matcher.analyze(frame,regions);
        eq(result.suggestions().size(),2,"Two region hypotheses");
        eq(result.suggestions().get(0).state(),KAIVisualLearningGeneralMarqoCandidates.State.MATCH_CANDIDATE,
                "Known YOLOX candidate matched");
        eq(result.suggestions().get(0).candidates().get(0).sku(),"TOYOTA-COROLLA","Best catalog hypothesis");
        eq(result.suggestions().get(1).candidates().get(0).sku(),"FORD-RANGER","Second hypothesis");
        eq(result.suggestions().get(0).region().classId(),2,"YOLOX class preserved");
        eq(result.suggestions().get(0).region().evidence(),.96,"YOLOX score preserved");
        eq(result.suggestions().get(1).region().classId(),-1,"Unknown stays unknown in detector");
        ok(result.suggestions().stream().allMatch(x->!x.certifiedIdentity()&&x.confirmedSku().isBlank()),
                "No final SKU despite high cosine");
        ok(!result.finalIdentityDecision()&&!result.weightsUpdated()&&!result.annotationsCreated(),
                "No learning or publication side effects");
        eq(catalog.referenceCount(),2,"No catalog mutations");
        eq(result.catalogVersion(),catalog.version(),"Catalog version pinned");
        eq(result.checkpointSha256(),SHA,"Checkpoint pinned");
        var unknown=new KAIVisualLearningGeneralMarqoCandidates(catalog,policy,crop->embed(2));
        eq(unknown.analyze(frame,regions).suggestions().get(0).state(),
                KAIVisualLearningGeneralMarqoCandidates.State.UNKNOWN,"Unseen embedding stays unknown");
        var ambiguous=new KAIVisualLearningGeneralMarqoCandidates(catalog,
                new KAIVisualLearningGeneralMarqoCandidates.Policy(16,32,2_000_000,.04,5,.60,.05),crop->{
            float[] v=basis(0);v[1]=1;return new KAIVisualLearningGeneralMarqoCandidates.Encoded(v,"QA");
        });
        eq(ambiguous.analyze(frame,regions).suggestions().get(0).state(),
                KAIVisualLearningGeneralMarqoCandidates.State.AMBIGUOUS,"Tie stays ambiguous");
        var failure=new KAIVisualLearningGeneralMarqoCandidates(catalog,policy,crop->{throw new IOException("fail");});
        eq(failure.analyze(frame,regions).suggestions().get(0).state(),
                KAIVisualLearningGeneralMarqoCandidates.State.ERROR,"Encoder failure safely reported");
        var small=new KAIVisualLearningGeneralRegionFusion.Region(-1,.7,1,1,5,5,
                KAIVisualLearningGeneralRegionFusion.Origin.GENERAL_UNCLASSIFIED);
        int old=calls.get();
        eq(matcher.analyze(frame,List.of(small)).suggestions().get(0).state(),
                KAIVisualLearningGeneralMarqoCandidates.State.SKIPPED_TOO_SMALL,"Tiny crop skipped");
        eq(calls.get(),old,"No inference on tiny region");
        var outside=new KAIVisualLearningGeneralRegionFusion.Region(-1,.7,319,1,30,30,
                KAIVisualLearningGeneralRegionFusion.Origin.GENERAL_UNCLASSIFIED);
        throwsType(IllegalArgumentException.class,()->matcher.analyze(frame,List.of(outside)),"No outside crop");
        // Region ceiling explicitly configured to 1, not an arbitrary global cap.
        var strict=new KAIVisualLearningGeneralMarqoCandidates(catalog,
                new KAIVisualLearningGeneralMarqoCandidates.Policy(16,1,500000,.04,2,.8,.05),crop->embed(0));
        throwsType(IllegalArgumentException.class,()->strict.analyze(frame,regions),"Region cap enforced");
        var smallBudget=new KAIVisualLearningGeneralMarqoCandidates(catalog,
                new KAIVisualLearningGeneralMarqoCandidates.Policy(16,10,64,.04,2,.8,.05),crop->embed(0));
        eq(smallBudget.analyze(frame,regions).suggestions().get(0).failureCode(),
                "CROP_PIXEL_LIMIT","Memory cap enforced");
        var changed=new KAIVisualLearningGeneralMarqoCandidates(catalog,policy,crop->{
            catalog.upsert(new KAIMarqoSkuCatalog.Reference("NEW-SKU","view","New item","",basis(4)));
            return embed(0);
        });
        throwsType(IOException.class,()->changed.analyze(frame,regions),"Concurrent catalog update rejected");
        throwsType(IllegalArgumentException.class,()->new KAIVisualLearningGeneralMarqoCandidates.Policy(
                16,0,1000,0,2,.8,.05),"Invalid policy rejected");
        throwsType(NullPointerException.class,()->KAIVisualLearningGeneralMarqoCandidates.fromKAI(
                null,catalog,"b".repeat(64),policy),"Router required");
        // Do not bypass Marqo's production readiness guard even with real router wiring.
        System.out.println("[KAI-GENERAL-MARQO-ITER5] PASS checks="+checks+
                " mode=QA_FIXTURE_ONLY visualCertified=false noWrites=true");
    }
}
