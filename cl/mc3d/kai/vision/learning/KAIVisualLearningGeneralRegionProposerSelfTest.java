package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralRegionProposer.*;
import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** Synthetic geometry smoke/regression tests, NOT evidence of open-world detection accuracy. */
public final class KAIVisualLearningGeneralRegionProposerSelfTest {
    private static int checks;
    public static void main(String[] ignored)throws Exception {
        KAIVisualLearningGeneralRegionProposer proposer = new KAIVisualLearningGeneralRegionProposer();
        BufferedImage blank = new BufferedImage(320,240,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=blank.createGraphics();g.setColor(new Color(190,190,190));g.fillRect(0,0,320,240);g.dispose();
        eq(proposer.propose(blank).size(),0,"Blank image must not fabricate regions");
        BufferedImage frame=new BufferedImage(320,240,BufferedImage.TYPE_INT_RGB);
        Graphics2D t=frame.createGraphics();t.setColor(new Color(190,190,190));t.fillRect(0,0,320,240);
        t.setColor(new Color(200,30,30));t.fillRect(25,35,60,44);
        t.setColor(new Color(20,60,220));t.fillRect(180,125,83,61);t.dispose();
        List<Candidate> proposals=proposer.propose(frame);
        yes(proposals.stream().anyMatch(c->inside(c,25,35,60,44) && c.source()==Source.BORDER_CONTRAST),
                "Red unknown object candidate via foreground");
        yes(proposals.stream().anyMatch(c->inside(c,180,125,83,61) && c.source()==Source.BORDER_CONTRAST),
                "Blue unknown object candidate via foreground");
        eq(proposals,proposer.propose(frame),"Deterministic candidates");
        yes(proposals.stream().allMatch(c->!c.hasCertifiedClass() && c.sku().isEmpty()),
                "No invented SKU/visual label");
        yes(proposals.stream().allMatch(c->c.x()+c.width()<=320 && c.y()+c.height()<=240),
                "Every box is clipped to original image");
        BufferedImage textured=new BufferedImage(320,240,BufferedImage.TYPE_INT_RGB);
        Graphics2D z=textured.createGraphics();
        for(int yy=0;yy<240;yy+=8) for(int xx=0;xx<320;xx+=8) {
            z.setColor(((xx+yy)/8)%2==0 ? Color.BLACK : Color.WHITE);
            z.fillRect(xx,yy,8,8);
        }
        z.dispose();
        yes(proposer.propose(textured).stream().anyMatch(c->c.source()==Source.APPEARANCE_WINDOW),
                "Appearance regions produced with complex background");
        yes(proposer.propose(textured).stream().allMatch(c->!c.hasCertifiedClass()),
                "Complex-background evidence must never claim a recognized class");
        var known=List.of(new KAIVisualLearningGeneralRegionFusion.KnownRegion(2,.98,25,35,60,44));
        var merged=KAIVisualLearningGeneralRegionFusion.combine(known,proposals,320,240,20,.50);
        eq(merged.get(0).classId(),2,"Original YOLOX vehicle class preserved");
        eq(merged.get(0).origin(),KAIVisualLearningGeneralRegionFusion.Origin.YOLOX_KNOWN,"YOLOX origin retained");
        yes(merged.stream().anyMatch(r->r.classId()==-1 && r.origin()==KAIVisualLearningGeneralRegionFusion.Origin.GENERAL_UNCLASSIFIED),
                "Unknown object retained alongside known detection");
        yes(merged.stream().noneMatch(r->r.classId()==-1 && r.x()==25 && r.y()==35 && r.width()==60 && r.height()==44),
                "Generic duplicate of YOLOX detection suppressed");
        yes(merged.stream().allMatch(r->!r.identifiedByMarqo() && r.sku().isEmpty()),"Fusion invents no catalog identity");
        expect(IllegalArgumentException.class,()->KAIVisualLearningGeneralRegionFusion.combine(known,proposals,10,10,20,.5),
                "Out-of-bounds detector rejected");
        expect(IllegalArgumentException.class,()->KAIVisualLearningGeneralRegionFusion.combine(known,proposals,320,240,0,.5),
                "Invalid cap rejected");
        Path folder=Files.createTempDirectory("kai-general-region-");
        Path photo=folder.resolve("photo.png");ImageIO.write(frame,"png",photo.toFile());
        KAIVisualLearningRepository repository=new KAIVisualLearningRepository(folder.resolve("repository"));
        var e=repository.edit();e.importImage(photo,"scene.001","sceneA");
        BufferedImage alternate = new BufferedImage(320,240,BufferedImage.TYPE_INT_RGB);
        Graphics2D ag=alternate.createGraphics();ag.setColor(Color.LIGHT_GRAY);ag.fillRect(0,0,320,240);ag.dispose();
        Path photo2=folder.resolve("photo2.png");ImageIO.write(alternate,"png",photo2.toFile());
        e.importImage(photo2,"scene.002","sceneB");
        e.setSplit("scene.001",KAIVisualLearningRepository.Split.TRAIN);
        e.setSplit("scene.002",KAIVisualLearningRepository.Split.TRAIN);
        e.commit();
        var before=repository.current();
        Result scan=proposer.scan(repository,"scene.001");
        eq(scan.repositoryRevision(),before.revision(),"Repository revision is captured");
        eq(scan.imageSha256(),before.samples().get(0).sha256(),"SHA provenance retained");
        eq(scan.originalWidth(),320,"Original width");
        eq(scan.originalHeight(),240,"Original height");
        yes(scan.count()>=2,"Read-only scan returns regions");
        eq(repository.current(),before,"No changes to repository or samples");
        eq(scan.backend(),"PURE_JAVA_GENERAL_REGION_V1","Backend identified");
        expect(IllegalArgumentException.class,()->proposer.scan(repository,"unknown.001"),"Unknown image rejected");
        var holdout=repository.edit();holdout.setSplit("scene.002",KAIVisualLearningRepository.Split.TEST);holdout.commit();
        expect(IllegalStateException.class,()->proposer.scan(repository,"scene.002"),"Test holdout protected");
        var approved=repository.edit();approved.putCategory("test-category","Synthetic region");
        approved.putBox("scene.001", new KAIVisualLearningRepository.Box("human.1","test-category",25,35,60,44));
        approved.setReview("scene.001",KAIVisualLearningRepository.Review.APPROVED);approved.commit();
        expect(IllegalStateException.class,()->proposer.scan(repository,"scene.001"),"Approved image protected");
        var strict = new KAIVisualLearningGeneralRegionProposer(new Policy(12,2,64,32_000_000,40,.14,.55,0));
        yes(strict.propose(frame).size()<=2,"Global proposal cap");
        yes(strict.propose(frame).stream().allMatch(c->c.x()+c.width()<=320 && c.y()+c.height()<=240),
                "Downsampling maps back to original geometry");
        expect(IllegalArgumentException.class,()->new Policy(0,64,512,32000,40,.14,.55,32),"Bad policy rejected");
        var limited = new KAIVisualLearningGeneralRegionProposer(new Policy(12,64,512,1000,40,.14,.55,32));
        expect(IllegalArgumentException.class,()->limited.propose(frame),"Pixel limit enforced");
        // Large uniform image must not produce invented objects or exhaust memory beyond downsample grid.
        BufferedImage large=new BufferedImage(1024,768,BufferedImage.TYPE_INT_RGB);
        eq(proposer.propose(large).size(),0,"Large uniform downsampled image");
        System.out.println("[KAI-VISION-GENERAL-REGIONS] PASS checks="+checks+
                " candidates="+proposals.size()+" classLabels=false fullJava=true noCatalogWrites=true");
    }
    static boolean inside(Candidate c,int x,int y,int w,int h) {
        return c.x()<=x+2 && c.y()<=y+2 && c.x()+c.width()>=x+w-2 && c.y()+c.height()>=y+h-2;
    }
    static void yes(boolean v,String name){if(!v)throw new AssertionError(name);checks++;}
    static void eq(Object a,Object b,String name){if(!a.equals(b))throw new AssertionError(name+": "+a+" != "+b);checks++;}
    static void expect(Class<? extends Throwable> type,Action task,String name)throws Exception {
        try {task.run();}catch(Throwable ex){if(!type.isInstance(ex))throw new AssertionError(name,ex);checks++;return;}
        throw new AssertionError(name+": exception expected");
    }
    interface Action {void run()throws Exception;}
}
