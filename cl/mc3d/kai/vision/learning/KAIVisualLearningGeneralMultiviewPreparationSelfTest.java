package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralMultiviewPreparation.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralDatasetQualityGate.Thresholds;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import javax.imageio.ImageIO;

/** End-to-end real PNG fixtures with synthetic contents; no model-inference claims. */
public final class KAIVisualLearningGeneralMultiviewPreparationSelfTest {
    private static int checks;
    private static void yes(boolean condition,String description) {
        if(!condition)throw new AssertionError(description);
        checks++;
    }
    @FunctionalInterface private interface Task { void run()throws Exception; }
    private static void denied(Task task,String message)throws Exception {
        try{task.run();}catch(IllegalStateException ex){checks++;return;}
        throw new AssertionError("Expected strict gate rejection: "+message);
    }
    private static Path photo(Path home,String name,int seed)throws Exception {
        BufferedImage b=new BufferedImage(96,72,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<72;y++)for(int x=0;x<96;x++)
            b.setRGB(x,y,0xff000000|(((seed+x*31+y*17)&255)<<16)
                    |(((seed*7+x*13+y*41)&255)<<8)|((seed*3+x*5+y*11)&255));
        Path file=home.resolve(name+".png");yes(ImageIO.write(b,"png",file.toFile()),"png");return file;
    }
    private static String sha(Path p)throws Exception {
        byte[] bytes=MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(p));
        StringBuilder s=new StringBuilder();for(byte b:bytes)s.append(String.format("%02x",b&255));return s.toString();
    }
    public static void main(String[] args)throws Exception {
        Path home=Files.createTempDirectory("kai-iter10-");
        var repo=new KAIVisualLearningRepository(home.resolve("repo"));
        var editor=repo.edit();editor.putCategory("vehicle","Vehicle");editor.putCategory("fruit","Fruit");
        String modelSha="a".repeat(64),catalogSha="b".repeat(64);
        List<ViewEvidence> views=new ArrayList<>();
        for(int k=0;k<2;k++)for(int j=0;j<3;j++) {
            String id=(k==0?"toyota":"limon")+j;
            String sku=k==0?"TOYOTA-COROLLA":"LIMON-SKU";
            String cat=k==0?"vehicle":"fruit";
            String group="session_"+id;
            var path=photo(home,id,100+k*200+j*19);
            editor.importImage(path,id,group);
            editor.putBox(id,new Box("box_"+id,cat,10,10,38,31));
            editor.setSplit(id,j==2?Split.VALIDATION:Split.TRAIN);
            editor.setReview(id,Review.APPROVED);
            editor.putSourceLink(new SourceLink(id,sku,"reference_"+id,"marqo-v1",
                    modelSha,catalogSha,9,sha(path)));
            views.add(new ViewEvidence(id,j==0?View.FRONT:j==1?View.REAR:View.OBLIQUE,
                    "cameraA",group));
        }
        // A draft must not become a reviewed training label via source metadata.
        var draft=photo(home,"draft",233);
        editor.importImage(draft,"draft","draft_group");
        editor.putSourceLink(new SourceLink("draft","TOYOTA-COROLLA","reference_draft",
                "marqo-v1",modelSha,catalogSha,9,sha(draft)));
        Snapshot snapshot=editor.commit();
        ClassMap map=KAIVisualLearningMulticlassDataset.initialMap(snapshot);
        Requirements requirements=Requirements.conservative();
        var p=KAIVisualLearningGeneralMultiviewPreparation.assess(repo,snapshot.revision(),
                map,Policy.safeDefaults(),requirements,views);
        yes(p.verdict()==Verdict.READY,"independent multiview evidence ready");
        yes(p.coverage().size()==2,"two catalog SKUs");
        yes(p.entries().size()==6,"only approved+split images become evidence");
        yes(p.coverage().stream().allMatch(c->c.trainViews()==2 && c.trainSessions()==2
                && c.validationImages()==1),"two distinct train views and independent holdout");
        yes(p.viewsTsv().contains("KAI-YOLOX-MARQO-MULTIVIEW-1"),"versioned ledger");
        yes(p.sourceSha256().matches("[0-9a-f]{64}"),"source revision SHA");
        yes(p.mappingSha256().matches("[0-9a-f]{64}"),"class mapping SHA");
        yes(p.evidenceSha256().matches("[0-9a-f]{64}"),"evidence SHA");
        List<ViewEvidence> reverse=new ArrayList<>(views);Collections.reverse(reverse);
        var equivalent=KAIVisualLearningGeneralMultiviewPreparation.assess(repo,snapshot.revision(),
                map,Policy.safeDefaults(),requirements,reverse);
        yes(equivalent.equals(p),"order-independent canonical ledger");
        List<ViewEvidence> missing=new ArrayList<>(views);missing.remove(0);
        var lacking=KAIVisualLearningGeneralMultiviewPreparation.assess(repo,snapshot.revision(),
                map,Policy.safeDefaults(),requirements,missing);
        yes(lacking.verdict()==Verdict.REVIEW_REQUIRED,"unlabeled view needs review");
        yes(lacking.issues().stream().anyMatch(i->i.code().equals("MISSING_EXPLICIT_VIEW")),
                "no guessed view from model or filename");
        denied(lacking::requireReady,"missing view cannot certify");
        List<ViewEvidence> unknown=new ArrayList<>(views);
        unknown.set(0,new ViewEvidence(views.get(0).imageId(),View.UNKNOWN,"cameraA",views.get(0).captureSession()));
        var unclear=KAIVisualLearningGeneralMultiviewPreparation.assess(repo,snapshot.revision(),
                map,Policy.safeDefaults(),requirements,unknown);
        yes(unclear.verdict()==Verdict.REVIEW_REQUIRED,"UNKNOWN view cannot be silently approved");
        List<ViewEvidence> invalid=new ArrayList<>(views);
        invalid.set(2,new ViewEvidence(views.get(2).imageId(),View.OBLIQUE,"cameraA",
                views.get(0).captureSession()));
        var leaked=KAIVisualLearningGeneralMultiviewPreparation.assess(repo,snapshot.revision(),
                map,Policy.safeDefaults(),requirements,invalid);
        yes(leaked.verdict()==Verdict.BLOCKED,"capture session cannot cross train/validation");
        yes(leaked.issues().stream().anyMatch(i->i.code().equals("CAPTURE_SESSION_LEAKAGE")),
                "leakage reported");
        Path blockedOutput=home.resolve("blocked");
        denied(()->KAIVisualLearningGeneralMultiviewPreparation.prepareWhenReady(repo,snapshot.revision(),
                map,null,Policy.safeDefaults(),Thresholds.conservative(),requirements,
                invalid,blockedOutput),"leaked dataset must never be published");
        yes(!Files.exists(blockedOutput),"rejected export leaves no output");
        Path output=home.resolve("bundle");
        var result=KAIVisualLearningGeneralMultiviewPreparation.prepareWhenReady(repo,snapshot.revision(),
                map,null,Policy.safeDefaults(),Thresholds.conservative(),requirements,
                views,output);
        yes(result.linkedImages()==6 && result.skus()==2,"published six references for two SKUs");
        yes(Files.isRegularFile(output.resolve("multiview/views.tsv")),"evidence written");
        yes(Files.isRegularFile(output.resolve("annotations/instances_train.json")),"existing COCO retained");
        yes(Files.isRegularFile(output.resolve("yolox/classes.tsv")),"historic class map retained");
        yes(!Files.exists(output.resolve("yolox/images/train/draft.png")),"draft excluded");
        yes(sha(output.resolve("multiview/views.tsv")).equals(result.multiviewSha256()),
                "view payload SHA matches");
        yes(sha(output.resolve("bundle-manifest.tsv")).equals(result.bundleSha256()),
                "entire bundle manifest SHA matches");
        yes(Files.readString(output.resolve("bundle.sha256"),StandardCharsets.UTF_8).trim()
                .equals(result.bundleSha256()),"published digest readable");
        yes(Files.readString(output.resolve("multiview/quality.tsv")).contains("VERDICT\tREADY"),
                "review gate outcome included");
        yes(Files.readString(output.resolve("bundle-manifest.tsv")).contains("MULTIVIEW\t"),
                "multiview evidence fingerprint added to manifest");
        yes(Files.readString(output.resolve("bundle-manifest.tsv")).contains("BASE_BUNDLE\t"),
                "prior verified YOLOX bundle fingerprint retained");
        yes(KAIVisualLearningMulticlassDataset.readClassMap(output.resolve("yolox/classes.tsv"))
                .equals(map),"no reindex of existing vehicle class");
        yes(repo.current().revision()==snapshot.revision(),"repository has not been mutated");
        System.out.println("KAI-GENERAL-YOLOX-ITER10 RESULT=PASS checks="+checks+" fixture="+home);
    }
}
