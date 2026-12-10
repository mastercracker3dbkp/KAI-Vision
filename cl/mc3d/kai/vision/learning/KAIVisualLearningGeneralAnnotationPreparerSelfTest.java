package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralRegionFusion.Origin;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralRegionFusion.Region;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralMarqoCandidates.Batch;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralMarqoCandidates.State;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralMarqoCandidates.Suggestion;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.RegionProposal;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Split;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Review;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;

/** Synthetic offline QA. Does not certify YOLOX/Marqo embeddings on real frames. */
public final class KAIVisualLearningGeneralAnnotationPreparerSelfTest {
    private static int checks=0;
    private static final String CHECKPOINT="a".repeat(64);
    private static void ok(boolean b,String s){if(!b)throw new AssertionError(s);checks++;}
    private static void eq(Object a,Object b,String s){ok(a.equals(b),s+" got="+a+" expected="+b);}
    @FunctionalInterface private interface F {void run() throws Exception;}
    private static void fail(Class<? extends Throwable> type,F f,String name)throws Exception {
        try{f.run();}catch(Throwable ex){
            if (!type.isInstance(ex)) throw new AssertionError(name+" wrong exception",ex);
            checks++;return;
        }
        throw new AssertionError(name+" accepted unexpectedly");
    }
    private static KAIVisualLearningGeneralRegionSelector.Report selected(List<Region> regions){
        return new KAIVisualLearningGeneralRegionSelector.Report(regions,1,1,0,0,0,"QA_SYNTHETIC");
    }
    private static Batch batch(List<Region> regions,long version){
        var first=new Suggestion(regions.get(0),State.MATCH_CANDIDATE,
                List.of(new KAIMarqoSkuCatalog.Candidate("TOYOTA-COROLLA","front","Toyota Corolla","",.94)),
                version,"QA_EMBEDDING","",1,1,40,32);
        var other=new Suggestion(regions.get(1),State.AMBIGUOUS,List.of(),
                version,"QA_EMBEDDING","",65,5,30,35);
        return new Batch(List.of(first,other),version,CHECKPOINT,false,false,false);
    }
    public static void main(String[] args)throws Exception {
        Path tmp=Files.createTempDirectory("kai-annotation-general7-");
        Path photo=tmp.resolve("camara.png");
        ImageIO.write(new BufferedImage(120,80,BufferedImage.TYPE_INT_RGB),"png",photo.toFile());
        var repo=new KAIVisualLearningRepository(tmp.resolve("repo"));
        var edit=repo.edit();
        edit.putCategory("vehicle","Vehiculo");
        edit.importImage(photo,"frame001","camera1");
        edit.commit();
        Path catalogPath=tmp.resolve("items.kaimsku");
        var catalog=KAIMarqoSkuCatalog.open(catalogPath,CHECKPOINT);
        float[] embedding=new float[768];embedding[0]=1;
        catalog.upsert(new KAIMarqoSkuCatalog.Reference("TOYOTA-COROLLA","front","Toyota Corolla","",embedding));
        var known=new Region(2,.96,1,1,40,32,Origin.YOLOX_KNOWN);
        var unknown=new Region(-1,.64,65,5,30,35,Origin.GENERAL_UNCLASSIFIED);
        var regions=List.of(known,unknown);
        var selection=selected(regions);
        var retrieval=batch(regions,catalog.version());
        var preparer=new KAIVisualLearningGeneralAnnotationPreparer(repo);
        var staged=preparer.prepare("frame001",selection,retrieval,catalogPath);
        ok(staged.newRevision(),"first draft version created");
        eq(staged.staged(),2,"two candidates staged");
        eq(staged.pending().get(0).detectorId(),KAIVisualLearningGeneralAnnotationPreparer.DETECTOR_ID,
                "detector provenance persists");
        ok(staged.pending().stream().anyMatch(p->p.detectorClassId()==-1&&p.sku().isBlank()),
                "unknown explicitly class -1 no fabricated SKU");
        ok(staged.pending().stream().anyMatch(p->p.detectorClassId()==2&&p.sku().equals("TOYOTA-COROLLA")&&
                p.matchStatus().equals("MATCH_CANDIDATE")),"known detector class and hypothetical Marqo SKU");
        ok(!staged.annotationsApproved()&&!staged.trainedWeights(),"no automatic approval or training");
        var snap=repo.current();
        eq(snap.samples().get(0).boxes().size(),0,"no bbox training annotations written");
        eq(snap.samples().get(0).review(),Review.DRAFT,"not approved");
        eq(snap.proposals().size(),2,"two proposals persisted");
        eq(snap.decisions().size(),0,"no human decision forged");
        eq(staged.catalogSha256(),KAIMarqoSkuCatalog.fingerprintOfWeights(catalogPath),"catalog sha pinned");
        eq(staged.catalogVersion(),catalog.version(),"catalog version pinned");
        var again=preparer.prepare("frame001",selection,retrieval,catalogPath);
        ok(!again.newRevision(),"repeat idempotent");
        eq(again.revision(),staged.revision(),"no redundant revision");
        var reopened=new KAIVisualLearningRepository(repo.root());
        eq(reopened.current().proposals().size(),2,"reopen reads -1 proposals");
        fail(IllegalArgumentException.class,()->new RegionProposal("bad","frame001",
                snap.samples().get(0).sha256(),"YOLOX",-1,.2,0,0,20,20,"UNKNOWN","","",0,
                "","",0,""),"unknown class forbidden for original YOLOX");

        // Historic YOLOX suggestions survive replacement of only iteration-7 ones.
        var third=repo.edit();
        third.putRegionProposal(new RegionProposal("prior-yolox","frame001",snap.samples().get(0).sha256(),
                "OTHER_DETECTOR",2,.8,1,1,40,32,"UNKNOWN","","",0,"","",0,""));
        third.commit();
        var newVersion=preparer.prepare("frame001",selection,retrieval,catalogPath);
        ok(!newVersion.newRevision(),"unrelated YOLOX proposal does not trigger replacement");
        var session=new KAIVisualLearningAnnotationSession(repo,"frame001","human.qa");
        String id=staged.pending().stream().filter(p->p.detectorClassId()==-1).findFirst().orElseThrow().id();
        session.accept(id,"vehicle");
        session.save();
        eq(repo.current().decisions().size(),1,"human decision recorded");
        eq(repo.current().samples().get(0).boxes().size(),1,"annotation only after human accepts");
        var afterReview=preparer.prepare("frame001",selection,retrieval,catalogPath);
        eq(afterReview.alreadyReviewed(),1,"human-reviewed proposal not resurrected");
        eq(repo.current().decisions().size(),1,"human decision not erased");
        ok(repo.current().proposals().stream().noneMatch(p->p.id().equals(id)),
                "no duplicate proposal after human review");
        ok(repo.current().proposals().stream().anyMatch(p->p.id().equals("prior-yolox")),
                "other detector remains intact");
        ok(repo.current().samples().get(0).review()!=Review.APPROVED,"human acceptance not dataset approval");
        var kept=repo.current().revision();
        fail(IllegalArgumentException.class,()->preparer.prepare("frame001",selection,
                new Batch(List.of(retrieval.suggestions().get(1),retrieval.suggestions().get(0)),
                retrieval.catalogVersion(),CHECKPOINT,false,false,false),catalogPath),"reordered batch fails");
        fail(IllegalArgumentException.class,()->preparer.prepare("frame001",selection,
                new Batch(retrieval.suggestions(),retrieval.catalogVersion(),CHECKPOINT,true,false,false),catalogPath),
                "fake approved batch fails");
        fail(IllegalArgumentException.class,()->preparer.prepare("frame001",selection,
                new Batch(retrieval.suggestions(),retrieval.catalogVersion(),"invalid",false,false,false),catalogPath),
                "unknown checkpoint fails");
        ok(repo.current().revision()==kept,"failed validations do not write");
        // Stale input cannot be replayed after a catalog version change.
        catalog.upsert(new KAIMarqoSkuCatalog.Reference("FORD-RANGER","front","Ford Ranger","",embedding));
        fail(IOException.class,()->preparer.prepare("frame001",selection,retrieval,catalogPath),
                "stale catalog version rejected");
        ok(repo.current().revision()==kept,"catalog mismatch cannot write proposals");
        Files.delete(catalogPath);
        fail(IOException.class,()->preparer.prepare("frame001",selection,retrieval,catalogPath),
                "catalog unavailable fails closed");
        eq(repo.current().revision(),kept,"no repository write when catalog disappears");
        // Approved/holdout protections remain in place.
        var hold=repo.edit(); hold.clearRegionProposals("frame001");
        hold.setSplit("frame001",Split.VALIDATION); hold.commit();
        var resetCatalog=KAIMarqoSkuCatalog.open(catalogPath,CHECKPOINT);
        resetCatalog.upsert(new KAIMarqoSkuCatalog.Reference("TOYOTA-COROLLA","front","Toyota Corolla","",embedding));
        fail(IllegalStateException.class,()->preparer.prepare("frame001",selection,
                batch(regions,resetCatalog.version()),catalogPath),"holdout rejected");
        System.out.println("[KAI-GENERAL-ANNOTATION-ITER7] PASS checks="+checks+
                " syntheticOnly=true humanApprovalRequired=true trained=false");
    }
}
