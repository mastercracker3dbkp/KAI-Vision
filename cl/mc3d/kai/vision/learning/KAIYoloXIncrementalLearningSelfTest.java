package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.*;
import cl.mc3d.kai.vision.learning.KAIYoloXFrozenDatasetReader.Bundle;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import javax.imageio.ImageIO;

/** Reproducible JDK21 reference-CPU class extension + retention + replay QA. */
public final class KAIYoloXIncrementalLearningSelfTest {
    private static int checks;
    public static void main(String[] args) throws Exception {
        Path dir=Files.createTempDirectory("kai-iter10-continual-");
        KAIVisualLearningRepository repo=new KAIVisualLearningRepository(dir.resolve("repo"));
        var ed=repo.edit();ed.putCategory("apple","Manzana");ed.putCategory("person","Persona");
        add(ed,dir,"oldTrainApple",Split.TRAIN,"ga","apple",Color.RED,10,10);
        add(ed,dir,"oldTrainPerson",Split.TRAIN,"gp","person",Color.GREEN,28,28);
        add(ed,dir,"oldValApple",Split.VALIDATION,"gv","apple",Color.RED,18,18);
        add(ed,dir,"oldTestPerson",Split.TEST,"gt","person",Color.GREEN,17,17);
        long oldRev=ed.commit().revision();
        ClassMap oldClasses=new ClassMap(List.of(
             new TrainingClass(0,"Manzana",List.of("apple")),
             new TrainingClass(1,"Persona",List.of("person"))));
        KAIVisualLearningMulticlassDataset.export(repo,oldRev,oldClasses,
                  new Policy(false,true,true,true),dir.resolve("oldFrozen"));
        Bundle old=KAIYoloXFrozenDatasetReader.open(dir.resolve("oldFrozen"));
        var cfg=KAIYoloXImageTrainingBridge.Configuration.smallCpu();
        var initial=new KAIYoloXImageTrainingBridge.Session(old,cfg,9876);
        for(int i=0;i<3;i++)for(var sample:old.forSplit(KAIYoloXFrozenDatasetReader.Split.TRAIN))
            initial.train(sample);
        eq(initial.steps(),6L,"prior optimizer trained");
        Path oldCheckpoint=dir.resolve("original-cpu");initial.save(oldCheckpoint);
        byte[] originalCnn=Files.readAllBytes(oldCheckpoint.resolve("adapter.kaiyolocnn"));
        byte[] originalHead=Files.readAllBytes(oldCheckpoint.resolve("head.kaiyolohead"));
        var oldRestored=KAIYoloXHeadTrainingCore.loadCheckpoint(oldCheckpoint.resolve("head.kaiyolohead"),old.classMapSha256());
        ed=repo.edit();ed.putCategory("plant","Planta");
        add(ed,dir,"newTrainPlant",Split.TRAIN,"gnew1","plant",Color.CYAN,23,15);
        add(ed,dir,"newValPlant",Split.VALIDATION,"gnew2","plant",Color.CYAN,14,25);
        long newRev=ed.commit().revision();
        ClassMap extended=oldClasses.appendNewCategories(repo.revision(newRev));
        eq(extended.classes().size(),3,"append one class");
        KAIVisualLearningMulticlassDataset.export(repo,newRev,extended,
                  new Policy(false,true,true,true),dir.resolve("newFrozen"));
        Bundle next=KAIYoloXFrozenDatasetReader.open(dir.resolve("newFrozen"));
        KAIYoloXIncrementalLearning.validate(old,next);check(true,"valid lineage");
        var candidate=KAIYoloXImageTrainingBridge.Session.expand(oldCheckpoint,old,next,777);
        eq(candidate.steps(),initial.steps(),"optimizer step preserved");
        array(initial.convWeights(),candidate.convWeights(),"convolution weights exactly preserved");
        double[] p=initial.headWeights(),q=candidate.headWeights();
        eq(q.length,p.length+cfg.channels()+1,"one extra class head row");
        for(int i=0;i<p.length;i++)close(q[i],p[i],0,"prior head weight "+i);
        // New class conservative bias and previous channel identities are unchanged.
        close(q[q.length-1],-4.0,0,"new class conservative bias");
        var trial=new KAIYoloXIncrementalLearning.Trial(oldCheckpoint,old,next,777);
        eq(trial.updates(),0L,"no changes before training");
        var strict=KAIYoloXIncrementalLearning.Gate.conservative();
        var before=trial.assess(strict);
        check(!before.accepted(),"untrained model cannot be promoted");
        Path rejected=dir.resolve("reject");
        expect(IllegalStateException.class,()->trial.promote(rejected,strict),"gate blocks untrained candidate");
        check(!Files.exists(rejected),"rejected candidate writes no files");
        trial.train(12,2);
        eq(trial.updates(),36L,"replay two old samples per new training sample");
        // Even a trained candidate is denied when NEW validation improvement is insufficient.
        var unrealistic=new KAIYoloXIncrementalLearning.Gate(10.0,0.99);
        var denied=trial.assess(unrealistic);
        check(!denied.accepted(),"unachieved validation target blocks promotion");
        Path deniedPath=dir.resolve("denied-by-retention");
        expect(IllegalStateException.class,()->trial.promote(deniedPath,unrealistic),
                "strong holdout gate prevents candidate checkpoint");
        check(!Files.exists(deniedPath),"validation failure creates no checkpoint");
        var after=trial.assess(new KAIYoloXIncrementalLearning.Gate(10.0,0.0));
        check(Double.isFinite(after.oldAfter()) && Double.isFinite(after.newAfter()),"finite validation losses");
        System.out.printf("[INC-CPU] old=%.6f=>%.6f new=%.6f=>%.6f updates=%d gate=%s%n",
                after.oldBaseline(),after.oldAfter(),after.newBaseline(),after.newAfter(),after.updates(),after.accepted());
        // If required quality is not achieved, trial must remain unpromoted.
        if(!after.accepted()) {
            expect(IllegalStateException.class,()->trial.promote(dir.resolve("unqualified"),
                     new KAIYoloXIncrementalLearning.Gate(10.0,0.0)),"quality regression blocked");
        } else {
            Path accepted=dir.resolve("accepted");
            var report=trial.promote(accepted,new KAIYoloXIncrementalLearning.Gate(10.0,0.0));
            check(report.accepted(),"promotion with passing evaluation");
            check(Files.readString(accepted.resolve("lineage.txt")).contains("accepted=true"),"lineage recorded");
            var finalSession=KAIYoloXImageTrainingBridge.Session.load(accepted.resolve("model"),next);
            array(finalSession.headWeights(),trial.session().headWeights(),"promoted head resumed accurately");
            array(finalSession.convWeights(),trial.session().convWeights(),"promoted CNN resumed accurately");
            eq(finalSession.steps(),trial.session().steps(),"promoted steps recover");
            var newRestored=KAIYoloXHeadTrainingCore.loadCheckpoint(
                    accepted.resolve("model/head.kaiyolohead"),next.classMapSha256());
            eq(newRestored.parameters().classes(),3,"new class channel count");
            expect(java.io.IOException.class,()->KAIYoloXImageTrainingBridge.Session.load(
                    accepted.resolve("model"),old),"cannot load new head against old classes");
        }
        var fresh=KAIYoloXHeadTrainingCore.appendClasses(oldRestored,3,next.classMapSha256(),777);
        double[] mOld=oldRestored.optimizer().firstMoments();double[] mNext=fresh.optimizer().firstMoments();
        double[] vOld=oldRestored.optimizer().secondMoments();double[] vNext=fresh.optimizer().secondMoments();
        for(int i=0;i<mOld.length;i++) {
            close(mNext[i],mOld[i],0,"AdamW first moment "+i);
            close(vNext[i],vOld[i],0,"AdamW second moment "+i);
        }
        eq(fresh.optimizer().step(),oldRestored.optimizer().step(),"AdamW optimizer step preserved");
        expect(IllegalArgumentException.class,()->KAIYoloXHeadTrainingCore.appendClasses(
             oldRestored,2,next.classMapSha256(),2),"no same-size pseudo migration");
        expect(IllegalArgumentException.class,()->new KAIYoloXIncrementalLearning.Gate(-0.1,0),"reject negative retention gate");
        expect(IllegalArgumentException.class,()->trial.train(1,0),"replay cannot be disabled");
        // Even with same source images, reordering or rewriting old IDs is forbidden.
        ClassMap swapped=new ClassMap(List.of(new TrainingClass(0,"Persona",List.of("person")),
               new TrainingClass(1,"Manzana",List.of("apple")),new TrainingClass(2,"Planta",List.of("plant"))));
        KAIVisualLearningMulticlassDataset.export(repo,newRev,swapped,
                  new Policy(false,true,true,true),dir.resolve("wrongClasses"));
        Bundle wrong=KAIYoloXFrozenDatasetReader.open(dir.resolve("wrongClasses"));
        expect(IllegalArgumentException.class,()->KAIYoloXIncrementalLearning.validate(old,wrong),
               "old class remapping rejected");
        Bundle missingOld=new Bundle(next.root(),next.classes(),next.classMapSha256(),
                next.sourceRevision(),next.samples().stream().filter(s->!s.id().equals("oldTrainApple")).toList());
        expect(java.io.IOException.class,()->KAIYoloXIncrementalLearning.validate(old,missingOld),
               "cannot erase historical training data in an in-memory snapshot");
        // Mutation must block further training, not silently use stale samples.
        var training=next.forSplit(KAIYoloXFrozenDatasetReader.Split.TRAIN).get(0);
        byte[] stored=Files.readAllBytes(training.image());
        Files.write(training.image(),new byte[]{0,1});
        expect(java.io.IOException.class,()->trial.train(1,1),"mutated training source rejected");
        Files.write(training.image(),stored);
        array(originalCnn,Files.readAllBytes(oldCheckpoint.resolve("adapter.kaiyolocnn")),"prior CNN unchanged");
        array(originalHead,Files.readAllBytes(oldCheckpoint.resolve("head.kaiyolohead")),"prior head unchanged");
        System.out.printf("[KAI-YOLOX-INCREMENTAL] PASS checks=%d updates=%d old-model-immutable=true cpu-reference-only=true%n",checks,trial.updates());
    }
    private static void add(KAIVisualLearningRepository.Editor ed,Path dir,String id,Split split,
                            String group,String category,Color color,int x,int y) throws Exception {
        BufferedImage img=new BufferedImage(64,64,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=img.createGraphics();g.setColor(new Color(114,114,114));g.fillRect(0,0,64,64);
        g.setColor(color);g.fillRect(x,y,15,15);g.dispose();
        Path p=dir.resolve(id+".png");ImageIO.write(img,"png",p.toFile());
        ed.importImage(p,id,group);ed.setSplit(id,split);
        ed.putBox(id,new Box("box-"+id,category,x,y,15,15));ed.setReview(id,Review.APPROVED);
    }
    private static void check(boolean test,String why) {if(!test)throw new AssertionError(why);checks++;}
    private static void eq(Object a,Object b,String why) {if(!a.equals(b))throw new AssertionError(why+": "+a+" vs "+b);checks++;}
    private static void close(double a,double b,double tol,String why) {
        if(!Double.isFinite(a)||!Double.isFinite(b)||Math.abs(a-b)>tol)
            throw new AssertionError(why+": "+a+" vs "+b);checks++;
    }
    private static void array(double[] a,double[] b,String why){check(Arrays.equals(a,b),why);}
    private static void array(byte[] a,byte[] b,String why){check(Arrays.equals(a,b),why);}
    @FunctionalInterface private interface Run {void call() throws Exception;}
    private static void expect(Class<? extends Throwable> type,Run r,String why) throws Exception {
        try{r.call();}catch(Throwable t){if(type.isInstance(t)){checks++;return;}
            throw new AssertionError(why+" wrong failure "+t,t);}
        throw new AssertionError(why+" should have failed");
    }
}
