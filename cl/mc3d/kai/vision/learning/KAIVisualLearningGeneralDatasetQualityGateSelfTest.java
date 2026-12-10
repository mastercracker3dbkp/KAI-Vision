package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralDatasetQualityGate.*;
import java.awt.Color;
import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;

/** Synthetic real-PNG regression for the opt-in, non-destructive YOLOX quality gate. */
public final class KAIVisualLearningGeneralDatasetQualityGateSelfTest {
    private static int checks;
    private static void yes(boolean c,String message){if(!c)throw new AssertionError(message);checks++;}
    @FunctionalInterface private interface Action {void run()throws Exception;}
    private static void rejects(Action a,String message)throws Exception{
        try{a.run();}catch(IllegalStateException ex){checks++;return;}
        throw new AssertionError("Expected rejection: "+message);
    }
    private static Path image(Path home,String id,int rgb)throws Exception {
        BufferedImage image=new BufferedImage(96,72,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<72;y++)for(int x=0;x<96;x++) image.setRGB(x,y,
                (rgb ^ ((x*31+y*7)&255) ^ (((x+y)%7)<<9)) | 0xff000000);
        Path p=home.resolve(id+".png");yes(ImageIO.write(image,"png",p.toFile()),"png written");return p;
    }
    public static void main(String[] args)throws Exception{
        Path home=Files.createTempDirectory("kai-iter9-");
        KAIVisualLearningRepository repo=new KAIVisualLearningRepository(home.resolve("repo"));
        var editor=repo.edit();
        editor.putCategory("vehicle","Vehicle");editor.putCategory("fruit","Fruit");
        for(int i=0;i<6;i++){
            String id="obj"+i,kind=(i%2==0?"vehicle":"fruit");
            editor.importImage(image(home,id,0x234000+i*271),id,"group"+i);
            editor.putBox(id,new Box("box"+i,kind,10,9,30,28));
            editor.setSplit(id,i<4?Split.TRAIN:Split.VALIDATION);
            editor.setReview(id,Review.APPROVED);
        }
        // Draft evidence is never labeled or counted in the supervised partitions.
        editor.importImage(image(home,"pending",0x789123),"pending","draftgroup");
        var first=editor.commit();
        ClassMap map=KAIVisualLearningMulticlassDataset.initialMap(first);
        Thresholds threshold=Thresholds.conservative();
        Report healthy=KAIVisualLearningGeneralDatasetQualityGate.evaluate(
                repo,first.revision(),map,Policy.safeDefaults(),threshold);
        yes(healthy.verdict()==Verdict.READY,"enough reviewed train and holdout examples");
        yes(healthy.classes().size()==2,"two mapped categories");
        yes(healthy.trainImages()==4&&healthy.validationImages()==2,"partitions correct");
        yes(healthy.skippedImages()==1,"draft is excluded");
        yes(healthy.approvedImages()==6,"six approved samples");
        yes(healthy.sourceSha256().matches("[0-9a-f]{64}"),"source digest");
        yes(healthy.mappingSha256().matches("[0-9a-f]{64}"),"mapping digest");
        yes(healthy.findings().isEmpty(),"no fabricated findings");
        Path audit=home.resolve("quality.tsv");
        KAIVisualLearningGeneralDatasetQualityGate.saveAudit(healthy,audit,repo.root());
        yes(Files.readString(audit,StandardCharsets.UTF_8).contains("VERDICT\tREADY"),"audit versioned and readable");
        rejects(()->{try{KAIVisualLearningGeneralDatasetQualityGate.saveAudit(healthy,
                repo.root().resolve("forbidden.tsv"),repo.root());}catch(IllegalArgumentException ex){
                    throw new IllegalStateException(ex);
                }},"never modify repository during quality audit");
        Path output=home.resolve("checked-bundle");
        var exported=KAIVisualLearningGeneralDatasetQualityGate.prepareWhenReady(
                repo,first.revision(),map,null,Policy.safeDefaults(),threshold,output);
        yes(exported.trainImages()==4&&exported.validationImages()==2,"quality-gated export succeeds");
        yes(healthy.mappingSha256().equals(exported.mappingSha256()),"quality digest equals actual export class map");
        yes(Files.exists(output.resolve("annotations/instances_train.json")),"COCO output exists");
        yes(!Files.exists(output.resolve("yolox/images/train/pending.png")),"draft not leaked");
        // Raise thresholds to flag weak classes. Warning is NOT a certified training dataset.
        Thresholds more= new Thresholds(3,2,25,10);
        Report weak=KAIVisualLearningGeneralDatasetQualityGate.evaluate(
                repo,first.revision(),map,Policy.safeDefaults(),more);
        yes(weak.verdict()==Verdict.REVIEW_REQUIRED,"weak coverage is flagged");
        yes(weak.reviewRequired()==4,"per-class train and holdout warnings");
        rejects(weak::requireReady,"review flag cannot automatically approve training");
        Path refused=home.resolve("refused");
        rejects(()->KAIVisualLearningGeneralDatasetQualityGate.prepareWhenReady(
                repo,first.revision(),map,null,Policy.safeDefaults(),more,refused),"weak data gated");
        yes(!Files.exists(refused),"no output when review is required");
        // Adding a class without approved samples is review-required, not silently assigned an SKU.
        var changed=repo.edit();changed.putCategory("machine","Machine");var second=changed.commit();
        ClassMap bigger=map.appendNewCategories(second);
        Report missing=KAIVisualLearningGeneralDatasetQualityGate.evaluate(
                repo,second.revision(),bigger,Policy.safeDefaults(),threshold);
        yes(missing.verdict()==Verdict.REVIEW_REQUIRED,"new class needs examples");
        yes(missing.findings().stream().anyMatch(f->f.code().equals("FEW_TRAIN_EXAMPLES")&&
                f.subject().equals("Machine")),"no invented machine training labels");
        // An unmapped reviewed category must be blocked even if caller bypasses class append.
        Report unmapped=KAIVisualLearningGeneralDatasetQualityGate.evaluate(repo,second.revision(),
                new ClassMap(List.of(new TrainingClass(0,"Vehicle",List.of("vehicle")))),
                Policy.safeDefaults(),threshold);
        yes(unmapped.verdict()==Verdict.BLOCKED,"unmapped approved fruit blocked");
        yes(unmapped.findings().stream().anyMatch(f->f.code().equals("UNMAPPED_CLASS")),
                "strict mapping explicitly diagnosed");
        // Historical output head indices stay stable on growth.
        yes(bigger.sourceToIndex().get("vehicle").equals(map.sourceToIndex().get("vehicle")),
                "existing vehicle class channel retained");
        // Two almost-identical accepted boxes should be reviewed, never silently collapsed.
        var overlap=repo.edit();
        overlap.putBox("obj0",new Box("suspicious","fruit",10,9,30,28));
        overlap.setReview("obj0",Review.APPROVED);
        var mixed=overlap.commit();
        var suspect=KAIVisualLearningGeneralDatasetQualityGate.evaluate(repo,mixed.revision(),bigger,
                Policy.safeDefaults(),threshold);
        yes(suspect.findings().stream().anyMatch(f->f.code().equals("CONFLICTING_ANNOTATIONS")),
                "overlapping incompatible labels flagged for review");
        yes(suspect.verdict()==Verdict.REVIEW_REQUIRED,"suspicious box cannot auto-pass");
        // Read-only assurance: quality checks create no new repository revision.
        yes(repo.current().revision()==mixed.revision(),"no quality gate repository mutation");
        System.out.println("KAI-GENERAL-YOLOX-ITER9 RESULT=PASS checks="+checks+" fixture="+home);
    }
}
