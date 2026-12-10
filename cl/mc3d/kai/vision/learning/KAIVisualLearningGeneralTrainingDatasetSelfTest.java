package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.*;
import java.awt.Color;
import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;

/** Self-contained Java 21 fixture with actual PNGs and reviewed regions, no model or Marqo service. */
public final class KAIVisualLearningGeneralTrainingDatasetSelfTest {
    private static int passed;
    private static void yes(boolean ok, String reason){if(!ok)throw new AssertionError(reason);passed++;}
    private static void expect(Class<? extends Throwable> clazz, Action action, String reason)throws Exception {
        try{action.run();}catch(Throwable e){if(clazz.isInstance(e)){passed++;return;}throw new AssertionError(reason,e);}
        throw new AssertionError("Expected "+clazz.getSimpleName()+": "+reason);
    }
    @FunctionalInterface private interface Action {void run()throws Exception;}
    private static Path picture(Path root,String id,Color color)throws Exception{
        BufferedImage img=new BufferedImage(80,64,BufferedImage.TYPE_INT_RGB);
        var g=img.createGraphics();g.setColor(color);g.fillRect(0,0,80,64);g.dispose();
        Path path=root.resolve(id+".png");ImageIO.write(img,"png",path.toFile());return path;
    }
    public static void main(String[] args)throws Exception {
        Path root=Files.createTempDirectory("kai-iter8-test-");
        KAIVisualLearningRepository repo=new KAIVisualLearningRepository(root.resolve("repository"));
        var ed=repo.edit();
        ed.putCategory("vehicle","Vehículo");ed.putCategory("fruit","Fruta");
        ed.importImage(picture(root,"toyota",Color.RED),"toyota","vehicle-training");
        ed.importImage(picture(root,"fruta",Color.GREEN),"fruta","fruit-training");
        ed.importImage(picture(root,"valid",Color.BLUE),"valid","vehicle-validation");
        ed.importImage(picture(root,"draft",Color.YELLOW),"draft","draft-group");
        ed.importImage(picture(root,"notset",Color.CYAN),"notset","unassigned-group");
        ed.putBox("fruta",new Box("fruitbox","fruit",10,10,20,24));
        ed.setSplit("fruta",Split.TRAIN);ed.setReview("fruta",Review.APPROVED);
        ed.putBox("valid",new Box("validbox","vehicle",10,10,20,30));
        ed.setSplit("valid",Split.VALIDATION);ed.setReview("valid",Review.APPROVED);
        ed.putBox("notset",new Box("no-box","fruit",5,5,10,10));
        ed.setReview("notset",Review.APPROVED);
        ed.putBox("draft",new Box("draft-box","fruit",4,4,12,12));
        ed.setSplit("draft",Split.TRAIN);
        String sha=ed.sample("toyota").sha256();
        var proposal=new RegionProposal("proposal-vehicle","toyota",sha,"YOLOX",2,0.9,
                8,8,45,32,"UNKNOWN","","",0,"","",0,"CPU");
        ed.putRegionProposal(proposal);ed.setSplit("toyota",Split.TRAIN);
        var before=ed.commit();
        yes(before.proposals().size()==1,"pending proposal exists");
        // No label can be exported until an explicit annotation and approval.
        var pending=new KAIVisualLearningAnnotationSession(repo,"toyota","qa-reviewer");
        pending.accept("proposal-vehicle","vehicle");
        pending.setReview(Review.APPROVED);
        var committed=pending.save();
        yes(committed.decisions().size()==1,"one persisted human decision");
        yes(committed.proposals().isEmpty(),"reviewed proposal removed from pending");
        yes(committed.samples().stream().filter(s->s.id().equals("toyota")).findFirst().orElseThrow().review()
                ==Review.APPROVED,"toyota approved explicitly");
        Path target=root.resolve("bundle1");
        var output=KAIVisualLearningGeneralTrainingDataset.prepare(repo,committed.revision(),null,
                Policy.safeDefaults(),target);
        yes(output.trainImages()==2,"two train images");
        yes(output.validationImages()==1,"one holdout");
        yes(output.approvedBoxes()==3,"three approved supervised objects");
        yes(output.acceptedReviewedBoxes()==1,"one human decision auditable");
        yes(output.modelClasses()==2,"two classes");
        yes(output.excludedPendingProposals()==0,"no pending proposals");
        yes(Files.readString(target.resolve("annotations/instances_train.json"),StandardCharsets.UTF_8)
                .contains("\"bbox\":[8.0,8.0,45.0,32.0]"),"unscaled COCO pixel box");
        yes(Files.readString(target.resolve("annotations/instances_train.json"),StandardCharsets.UTF_8)
                .contains("\"category_id\":2"),"positive one-based vehicle category id");
        yes(Files.readString(target.resolve("yolox/labels/train/toyota.txt"),StandardCharsets.UTF_8)
                .startsWith("1 "),"YOLO model channel is zero based");
        yes(!Files.exists(target.resolve("yolox/labels/train/draft.txt")),"draft omitted");
        yes(!Files.exists(target.resolve("yolox/labels/train/notset.txt")),"unassigned omitted");
        yes(Files.readString(target.resolve("review-provenance.tsv"),StandardCharsets.UTF_8)
                .contains("HUMAN_ACCEPTED"),"review evidence retained");
        yes(Files.readString(target.resolve("bundle-manifest.tsv"),StandardCharsets.UTF_8)
                .contains("NEW_MODEL_HEAD_NOT_PRETRAINED_COCO_IDS"),"no fabricated pretrained channels");
        yes(output.datasetSha256().equals(Files.readString(target.resolve("bundle.sha256")).trim()),
                "bundle fingerprint verifiable");
        expect(java.io.IOException.class,()->KAIVisualLearningGeneralTrainingDataset.prepare(
                repo,committed.revision(),null,Policy.safeDefaults(),target),"no overwrite");
        expect(IllegalArgumentException.class,()->KAIVisualLearningGeneralTrainingDataset.prepare(
                repo,committed.revision(),null,Policy.safeDefaults(),repo.root().resolve("inside")),
                "no repository mutation");
        // New category appends after historic vehicle index; source revision not altered.
        var next=repo.edit();next.putCategory("machine","Maquinaria");next.commit();
        var revised=KAIVisualLearningGeneralTrainingDataset.prepare(repo,repo.current().revision(),
                target.resolve("yolox/classes.tsv"),Policy.safeDefaults(),root.resolve("bundle2"));
        yes(revised.modelClasses()==3,"additional category appended");
        var saved=KAIVisualLearningMulticlassDataset.readClassMap(root.resolve("bundle2/yolox/classes.tsv"));
        yes(saved.sourceToIndex().get("vehicle")==1,"vehicle output channel unchanged");
        yes(saved.sourceToIndex().get("machine")==2,"new category appended at end");
        var old=KAIVisualLearningMulticlassDataset.readClassMap(target.resolve("yolox/classes.tsv"));
        var reordered=new ClassMap(List.of(new TrainingClass(0,"Vehículo",List.of("vehicle")),
                new TrainingClass(1,"Fruta",List.of("fruit")),new TrainingClass(2,"Maquinaria",List.of("machine"))));
        expect(IllegalArgumentException.class,()->KAIVisualLearningGeneralTrainingDataset.prepare(
                repo,repo.current().revision(),reordered,old,Policy.safeDefaults(),root.resolve("reorder")),
                "pretrained class channel shift rejected");
        yes(!Files.exists(root.resolve("reorder")),"no partial output for rejected mapping");
        // A real Marqo provenance link is archived, but never becomes a label.
        var single=repo.edit();
        String h="a".repeat(64),c="b".repeat(64);
        Sample trainVehicle=single.sample("toyota");
        single.putSourceLink(new SourceLink("toyota","toyota-corolla","front","marqo-model",h,c,2,trainVehicle.sha256()));
        var sourceLinked=single.commit();
        var traced=KAIVisualLearningGeneralTrainingDataset.prepare(repo,sourceLinked.revision(),
                target.resolve("yolox/classes.tsv"),Policy.safeDefaults(),root.resolve("bundle3"));
        yes(traced.marqoLinkedImages()==1,"one linked Marqo image in exported dataset");
        yes(Files.readString(traced.location().resolve("review-provenance.tsv"))
                .contains("dG95b3RhLWNvcm9sbGE"),"Marqo SKU provenance persisted as encoded metadata");
        // A clone of the same Marqo reference must not be split train vs validation.
        var add=repo.edit();
        Sample validation=add.sample("valid");
        add.putSourceLink(new SourceLink("valid","toyota-corolla","front","marqo-model",h,c,2,validation.sha256()));
        var sourceConflict=add.commit();
        expect(IllegalStateException.class,()->KAIVisualLearningGeneralTrainingDataset.prepare(
                repo,sourceConflict.revision(),target.resolve("yolox/classes.tsv"),Policy.safeDefaults(),root.resolve("leaked")),
                "do not leak one Marqo reference across split");
        yes(!Files.exists(root.resolve("leaked")),"leak rejection does not publish bundle");
        System.out.println("KAI-GENERAL-YOLOX-ITER8 RESULT=PASS checks="+passed+" fixture="+root);
    }
}
