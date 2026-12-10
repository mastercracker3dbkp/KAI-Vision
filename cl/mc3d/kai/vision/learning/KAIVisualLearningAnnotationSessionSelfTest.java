package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import java.awt.Color;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ConcurrentModificationException;
import java.util.List;
import javax.imageio.ImageIO;
import javax.swing.SwingUtilities;

/** Headless runnable, including Swing panel construction/painting, with zero AI/GPU/CSF requirements. */
public final class KAIVisualLearningAnnotationSessionSelfTest {
    private static int checks;
    private static final String SH="ab".repeat(32);
    private static final String CAT="cd".repeat(32);
    public static void main(String[] args) throws Exception {
        Path base=Files.createTempDirectory("kai-vision-swing-review-");
        Path input=base.resolve("mixed-scene.png");
        BufferedImage image=new BufferedImage(180,120,BufferedImage.TYPE_INT_RGB);
        var graphics=image.createGraphics();graphics.setColor(Color.GRAY);graphics.fillRect(0,0,180,120);
        graphics.dispose();ImageIO.write(image,"png",input.toFile());
        KAIVisualLearningRepository repo=new KAIVisualLearningRepository(base.resolve("dataset"));
        var ed=repo.edit();
        ed.putCategory("person","Persona").putCategory("apple","Manzana").putCategory("plant","Planta");
        ed.importImage(input,"scene.01","camera.02");
        ed.setSplit("scene.01",Split.TRAIN);
        var revision1=ed.commit();
        eq(revision1.revision(),1L,"Initial revision");
        Sample photo=revision1.samples().get(0);
        var producer=repo.edit();
        producer.putRegionProposal(proposal("detect.01",photo,0,"NOT_APPLICABLE"));
        producer.putRegionProposal(proposal("detect.02",photo,1,"MATCH_CANDIDATE"));
        producer.putRegionProposal(proposal("detect.03",photo,2,"UNKNOWN"));
        eq(producer.commit().proposals().size(),3,"Three advisory boxes");

        var staged=new KAIVisualLearningAnnotationSession(repo,"scene.01","operator.test");
        eq(staged.review(),Review.DRAFT,"Starts draft");
        eq(staged.proposals().size(),3,"Proposals visible");
        eq(staged.boxes().size(),0,"No automatic training boxes");
        eq(staged.dirty(),false,"Opening image is read-only");
        eq(staged.categories().size(),3,"Operator class choices");
        expect(IllegalStateException.class,()->staged.setReview(Review.APPROVED),"Approval blocked with proposals");
        expect(IllegalArgumentException.class,()->staged.accept("detect.02","unknown"),"Category must be known");
        expect(IllegalArgumentException.class,()->staged.addBox("apple",170,100,20,20),"Reject box outside image");
        expect(IllegalArgumentException.class,()->staged.reject("missing"),"Unknown proposal rejected");
        String candidate=staged.accept("detect.02","apple");
        eq(staged.boxes().size(),1,"Explicit human accepted bbox");
        eq(staged.boxes().get(0).id(),candidate,"Selected box ID");
        eq(staged.boxes().get(0).categoryId(),"apple","Human—not Marqo—selects class");
        eq(staged.proposals().size(),2,"Accepted proposal no longer pending");
        eq(staged.decisions().get(0).originalProposal().sku(),"APPLE-123","Marqo origin retained");
        // Undo a staged acceptance: restores the advisory box, no audit event committed.
        staged.deleteBox(candidate);
        eq(staged.proposals().size(),3,"Undo acceptance restores source region");
        eq(staged.decisions().size(),0,"Undo removes unsaved decision");
        candidate=staged.accept("detect.02","apple");
        staged.editBox(candidate,"plant",55,25,33,35);
        eq(staged.decisions().get(0).categoryId(),"plant","Staged audit corrected with human category");
        staged.reject("detect.03");
        eq(staged.decisions().size(),2,"Accepted and rejected decisions retained");
        eq(staged.proposals().size(),1,"Last region left unresolved");
        expect(IllegalStateException.class,()->staged.setReview(Review.APPROVED),"Unresolved proposal blocks approval");
        var three=staged.save();
        eq(three.revision(),3L,"One atomic revision");
        eq(three.samples().get(0).boxes().size(),1,"Human box persisted");
        eq(three.samples().get(0).review(),Review.DRAFT,"Never auto approve");
        eq(three.proposals().size(),1,"Unreviewed proposal remains advisory");
        eq(three.decisions().size(),2,"Decisions persisted separately");
        eq(three.decisions().get(0).originalProposal().catalogSha256(),CAT,"Catalog fingerprint preserved");
        eq(three.decisions().get(0).originalProposal().checkpointSha256(),SH,"Checkpoint fingerprint preserved");
        eq(three.decisions().get(0).originalProposal().cosine(),.9,"Visual score preserved");
        eq(three.decisions().get(0).originalProposal().imageSha256(),photo.sha256(),"Image fingerprint preserved");
        eq(three.decisions().get(0).categoryId(),"plant","Corrected category audited");
        eq(three.decisions().get(1).action(),"REJECTED","Reject audit persisted");
        eq(repo.revision(2).proposals().size(),3,"Original candidate revision immutable");
        eq(staged.dirty(),false,"Save resets pending state");

        var reopened=new KAIVisualLearningRepository(repo.root());
        eq(reopened.current().decisions(),three.decisions(),"Audit survives independent reopen");
        eq(reopened.current().proposals(),three.proposals(),"Pending proposals survive reopen");
        reopened.verifyAsset(photo);checks++;
        var approver=new KAIVisualLearningAnnotationSession(reopened,"scene.01","reviewer.qa");
        approver.reject("detect.01");
        approver.setReview(Review.APPROVED);
        var four=approver.save();
        eq(four.samples().get(0).review(),Review.APPROVED,"Manual approval persisted");
        eq(four.proposals().size(),0,"Approval requires all proposals resolved");
        eq(four.decisions().size(),3,"All manual judgments audited");
        eq(four.decisions().get(2).reviewer(),"reviewer.qa","Reviewer identity retained");
        eq(four.decisions().get(0).originalProposal().detectorClassId(),1,"Detector raw class retained");
        eq(four.decisions().get(0).originalProposal().sku(),"APPLE-123","Product reference retained");
        eq(four.decisions().get(0).originalProposal().referenceSampleId(),"front","SKU sample retained");
        eq(reopened.revision(3).samples().get(0).review(),Review.DRAFT,"Prior version still draft");

        // An edit of an approved photo explicitly invalidates review approval.
        var previous=new KAIVisualLearningAnnotationSession(reopened,"scene.01","editor.01");
        var other=new KAIVisualLearningAnnotationSession(reopened,"scene.01","editor.02");
        previous.editBox(previous.boxes().get(0).id(),"plant",6,8,35,40);
        eq(previous.review(),Review.DRAFT,"Editing approved boxes demotes review");
        eq(previous.save().samples().get(0).review(),Review.DRAFT,"Draft revision persisted");
        other.addBox("person",100,30,12,30);
        expect(ConcurrentModificationException.class,other::save,"Concurrent save cannot overwrite changes");
        eq(reopened.current().samples().get(0).boxes().size(),1,"Stale save did not mutate annotations");

        // Holdout protections and empty approval: must not silently contaminate training.
        var hold=new KAIVisualLearningAnnotationSession(reopened,"scene.01","split.qa");
        hold.setSplit(Split.TEST);
        eq(hold.save().samples().get(0).split(),Split.TEST,"Operator may explicitly select TEST partition");
        eq(reopened.current().decisions().size(),3,"Decision history survives partition changes");

        // Headless Swing panel loads and paints an actual dataset image without creating a JFrame.
        final Throwable[] failure=new Throwable[1];
        SwingUtilities.invokeAndWait(()->{
            try {
                var panel=new KAIVisualLearningAnnotationSwing(reopened,"swing.qa");
                panel.selectImage("scene.01");
                panel.setSize(1000,600);
                var target=new BufferedImage(1000,600,BufferedImage.TYPE_INT_RGB);
                var g=target.createGraphics();panel.paint(g);g.dispose();
                eq(panel.hasUnsavedChanges(),false,"Swing panel opens without writing anything");
                eq(reopened.current().revision(),6L,"Painting causes no repository mutation");
            } catch(Throwable t){ failure[0]=t; }
        });
        if(failure[0]!=null)throw new AssertionError("Swing headless smoke",failure[0]);
        System.out.println("[KAI-VISION-SWING-REVIEW] PASS checks="+checks+
                " audit=true manualApproval=true staged=true noAutoLabels=true noCSF=true");
    }
    private static RegionProposal proposal(String id, Sample s,int classId,String status) {
        String sku="MATCH_CANDIDATE".equals(status)?"APPLE-123":"";
        String reference="MATCH_CANDIDATE".equals(status)?"front":"";
        return new RegionProposal(id,s.id(),s.sha256(),"YOLOX-QA",classId,.9,
                10+classId*20,15+classId*5,30,28,status,sku,reference,
                .9,"MATCH_CANDIDATE".equals(status)?SH:"",
                "MATCH_CANDIDATE".equals(status)?CAT:"",42L,"CPU");
    }
    private static void eq(Object found,Object expected,String msg) {
        if(!found.equals(expected))throw new AssertionError(msg+" (found="+found+", expected="+expected+")");
        checks++;
    }
    @FunctionalInterface interface Action { void run()throws Exception; }
    private static void expect(Class<? extends Throwable> type,Action action,String msg)throws Exception {
        try {action.run();}catch(Throwable e){if(type.isInstance(e)){checks++;return;}throw new AssertionError(msg,e);}
        throw new AssertionError("Expected "+type.getSimpleName()+": "+msg);
    }
}
