package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralSupervisionBalance.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralMultiviewPreparation.ViewEvidence;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralMultiviewPreparation.View;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralDatasetQualityGate.Thresholds;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.*;
import javax.imageio.ImageIO;

/** Synthetic image data exercises real repository/YOLO/COCO output; never tests live recognition. */
public final class KAIVisualLearningGeneralSupervisionBalanceSelfTest {
    private static int checks;
    private static void yes(boolean test,String message) {if(!test)throw new AssertionError(message);checks++;}
    private interface Action {void run()throws Exception;}
    private static void rejected(Action action,String message)throws Exception {
        try{action.run();}catch(IllegalStateException expected){checks++;return;}
        throw new AssertionError("Expected quality-gate rejection: "+message);
    }
    private static String hex(byte[] digest) {
        StringBuilder b=new StringBuilder();for(byte c:digest)b.append(String.format("%02x",c&255));return b.toString();
    }
    private static String sha(Path file)throws Exception {
        return hex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(file)));
    }
    private static Path photo(Path root,String id,int seed)throws Exception {
        BufferedImage image=new BufferedImage(92,76,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<76;y++)for(int x=0;x<92;x++)image.setRGB(x,y,0xff000000|
            (((seed+x*41+y*19)&255)<<16)|(((seed*3+x*23+y*17)&255)<<8)|((seed*7+x*13+y*31)&255));
        Path file=root.resolve(id+".png");yes(ImageIO.write(image,"png",file.toFile()),"PNG written");return file;
    }
    private static void add(KAIVisualLearningRepository.Editor editor,Path root,
                             List<ViewEvidence> views,String id,String category,String sku,int seed,
                             Split split,View view)throws Exception {
        Path png=photo(root,id,seed);
        String session="session_"+id;
        editor.importImage(png,id,session);
        editor.putBox(id,new Box("box_"+id,category,10,10,43,33));
        editor.setSplit(id,split);editor.setReview(id,Review.APPROVED);
        editor.putSourceLink(new SourceLink(id,sku,"reference_"+id,"marqo",
                "a".repeat(64),"b".repeat(64),11,sha(png)));
        views.add(new ViewEvidence(id,view,"camera_A",session));
    }
    public static void main(String[] args)throws Exception {
        Path root=Files.createTempDirectory("kai-iter11-");
        var repo=new KAIVisualLearningRepository(root.resolve("repository"));
        var editor=repo.edit();editor.putCategory("vehicle","Vehicle");editor.putCategory("fruit","Fruit");
        List<ViewEvidence> views=new ArrayList<>();
        for(int skuIndex=0;skuIndex<3;skuIndex++)for(int viewIndex=0;viewIndex<3;viewIndex++) {
            String stem=skuIndex==0?"toyota":skuIndex==1?"ford":"lemon";
            String sku=skuIndex==0?"TOYOTA-COROLLA":skuIndex==1?"FORD-RANGER":"LEMON-001";
            add(editor,root,views,stem+viewIndex,skuIndex==2?"fruit":"vehicle",sku,
                    100+skuIndex*150+viewIndex*29,viewIndex==2?Split.VALIDATION:Split.TRAIN,
                    viewIndex==0?View.FRONT:viewIndex==1?View.REAR:View.OBLIQUE);
        }
        Path draft=photo(root,"draft",781);
        editor.importImage(draft,"draft","draft_session");
        editor.putSourceLink(new SourceLink("draft","TOYOTA-COROLLA","reference_draft","marqo",
                    "a".repeat(64),"b".repeat(64),11,sha(draft)));
        Snapshot snap=editor.commit();
        ClassMap map=KAIVisualLearningMulticlassDataset.initialMap(snap);
        Policy policy=Policy.safeDefaults();
        var thresholds=Thresholds.conservative();
        var req=Requirements.conservative();
        var viewReq=KAIVisualLearningGeneralMultiviewPreparation.Requirements.conservative();
        Plan plan=KAIVisualLearningGeneralSupervisionBalance.assess(repo,snap.revision(),
                map,policy,thresholds,viewReq,views,req);
        yes(plan.verdict()==Verdict.READY,"balanced source can train once other gates pass");
        yes(plan.categories().size()==2,"two historical categories retained");
        yes(plan.samples().size()==6,"one TRAIN image/class entry each");
        yes(plan.categories().stream().anyMatch(c->c.label().equals("Vehicle")&&
                c.trainBoxes()==4&&c.catalogSkus()==2&&c.explicitViews()==2&&c.independentSessions()==4),
                "vehicle class retains both branded SKUs and multiview evidence");
        yes(plan.categories().stream().anyMatch(c->c.label().equals("Fruit")&&c.trainBoxes()==2),
                "fruit evidence retained");
        yes(plan.samples().stream().noneMatch(w->w.imageId().equals("draft")),"draft not sampled");
        yes(plan.samples().stream().noneMatch(w->w.imageId().endsWith("2")),"validation holdout not sampled");
        yes(plan.samples().stream().allMatch(w->w.advisoryWeight()>=1&&w.advisoryWeight()<=4),
                "advisory weights bounded");
        yes(plan.samples().stream().anyMatch(w->w.sku().equals("LEMON-001")&&w.advisoryWeight()==2),
                "minority class gets bounded advisory importance only");
        yes(plan.scheduleSha256().matches("[a-f0-9]{64}"),"schedule fingerprint");
        yes(plan.scheduleTsv().contains("KAI-YOLOX-MARQO-SUPERVISION-1"),"versioned schedule");
        yes(plan.auditTsv().contains("VERDICT\tREADY"),"versioned audit");
        List<ViewEvidence> reversed=new ArrayList<>(views);Collections.reverse(reversed);
        yes(KAIVisualLearningGeneralSupervisionBalance.assess(repo,snap.revision(),map,policy,
                thresholds,viewReq,reversed,req).equals(plan),"order independent evidence");
        Path published=root.resolve("published");
        var result=KAIVisualLearningGeneralSupervisionBalance.prepareWhenReady(repo,snap.revision(),
                map,null,policy,thresholds,viewReq,views,req,published);
        yes(result.sampleChannels()==6&&result.categories()==2,"output has all approved channels");
        yes(Files.isRegularFile(published.resolve("supervision/schedule.tsv")),"schedule published");
        yes(Files.isRegularFile(published.resolve("supervision/quality.tsv")),"audit published");
        yes(Files.isRegularFile(published.resolve("multiview/views.tsv")),"iteration 10 evidence remains");
        yes(Files.isRegularFile(published.resolve("annotations/instances_train.json")),"COCO retained");
        yes(Files.isRegularFile(published.resolve("yolox/classes.tsv")),"YOLO class map retained");
        yes(KAIVisualLearningMulticlassDataset.readClassMap(published.resolve("yolox/classes.tsv"))
                .equals(map),"historic vehicle channel unchanged");
        yes(sha(published.resolve("supervision/schedule.tsv")).equals(plan.scheduleSha256()),
                "schedule matches SHA256");
        yes(sha(published.resolve("bundle-manifest.tsv")).equals(result.bundleSha256()),
                "bundle manifest SHA256 verified");
        yes(Files.readString(published.resolve("bundle.sha256"),StandardCharsets.UTF_8).trim()
                .equals(result.bundleSha256()),"published digest matches");
        yes(repo.current().revision()==snap.revision(),"no repository revision change");
        List<ViewEvidence> missing=new ArrayList<>(views);missing.remove(0);
        var bad=KAIVisualLearningGeneralSupervisionBalance.assess(repo,snap.revision(),map,policy,
                thresholds,viewReq,missing,req);
        yes(bad.verdict()==Verdict.REVIEW_REQUIRED,"missing view evidence detected");
        yes(bad.findings().stream().anyMatch(f->f.code().equals("MULTIVIEW_MISSING_EXPLICIT_VIEW")),
                "missing evidence code emitted");
        rejected(bad::requireReady,"missing view");
        Path blocked=root.resolve("blocked");
        rejected(()->KAIVisualLearningGeneralSupervisionBalance.prepareWhenReady(repo,snap.revision(),
                map,null,policy,thresholds,viewReq,missing,req,blocked),"missing view export");
        yes(!Files.exists(blocked),"no partial bundle on rejection");
        List<ViewEvidence> leaked=new ArrayList<>(views);
        leaked.set(2,new ViewEvidence("toyota2",View.OBLIQUE,"camera_A","session_toyota0"));
        var badLeak=KAIVisualLearningGeneralSupervisionBalance.assess(repo,snap.revision(),map,policy,
                thresholds,viewReq,leaked,req);
        yes(badLeak.verdict()==Verdict.BLOCKED,"capture split conflict blocks");
        yes(badLeak.findings().stream().anyMatch(f->f.code().equals("MULTIVIEW_CAPTURE_SESSION_LEAKAGE")),
                "capture leakage flagged");
        var editor2=repo.edit();
        add(editor2,root,views,"toyota_extra","vehicle","TOYOTA-COROLLA",513,Split.TRAIN,View.FRONT);
        Snapshot snap2=editor2.commit();
        var strict=new Requirements(.55,.95,.95,5,3);
        Plan unbalanced=KAIVisualLearningGeneralSupervisionBalance.assess(repo,snap2.revision(),map,
                policy,thresholds,viewReq,views,strict);
        yes(unbalanced.verdict()==Verdict.REVIEW_REQUIRED,"dominant SKU requires review");
        yes(unbalanced.findings().stream().anyMatch(f->f.code().equals("SKU_DOMINANCE")),
                "SKU imbalance detected even when category counts acceptable");
        yes(unbalanced.samples().stream().allMatch(s->s.advisoryWeight()<=3),"weight cap respected");
        rejected(unbalanced::requireReady,"SKU dominance");
        var strictAll=new Requirements(.55,.55,.95,1.5,3);
        var uneven=KAIVisualLearningGeneralSupervisionBalance.assess(repo,snap2.revision(),map,
                policy,thresholds,viewReq,views,strictAll);
        yes(uneven.findings().stream().anyMatch(f->f.code().equals("VIEW_DOMINANCE")),
                "single view overrepresentation is visible to auditor");
        yes(uneven.findings().stream().anyMatch(f->f.code().equals("CATEGORY_BALANCE")),
                "historical category skew is separately detected");
        // No duplicate effort is permitted in a previously published location.
        try { KAIVisualLearningGeneralSupervisionBalance.prepareWhenReady(repo,snap.revision(),
                map,null,policy,thresholds,viewReq,reversed,req,published);
            throw new AssertionError("Existing output unexpectedly replaced");
        }catch(IOException expected){checks++;}
        System.out.println("KAI-GENERAL-YOLOX-ITER11 RESULT=PASS checks="+checks+" fixture="+root);
    }
}
