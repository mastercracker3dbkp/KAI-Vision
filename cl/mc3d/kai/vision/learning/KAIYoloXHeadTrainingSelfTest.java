package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIYoloXHeadTrainingCore.*;
import static cl.mc3d.kai.vision.learning.KAIYoloXHeadTrainingCore.*;
import cl.mc3d.kai.vision.learning.KAIYoloXFrozenDatasetReader.Bundle;
import cl.mc3d.kai.vision.learning.KAIYoloXFrozenDatasetReader.GridFeature;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import javax.imageio.ImageIO;

/** Java 21 executed tests; gradient finite differences and real loss decrease. */
public final class KAIYoloXHeadTrainingSelfTest {
    private static int checks;
    private KAIYoloXHeadTrainingSelfTest() {}
    public static void main(String[] args) throws Exception {
        Hyper h=Hyper.defaults();
        Parameters p=new Parameters(3,2,12345);
        double[] f={1.0,-0.3,0.4};
        Example pos=Example.positive(f,2,3,8,1,19,29,12,16);
        Example neg=Example.negative(new double[]{-0.5,0.1,1},1,3,8);
        List<Example> batch=List.of(pos,neg);
        eq(p.parameterCount(),28,"7 output rows x (3+1)");
        eq(p.classes(),2,"two classes");
        eq(p.logits(f).length,7,"seven raw channels");
        eq(batch.get(0).classIndex(),1,"correct class index");
        f[0]=100;
        close(pos.features()[0],1,0,"immutable example input");
        pos.features()[0]=999;
        close(pos.features()[0],1,0,"defensive accessor");
        double[] copy=p.copyValues();copy[0]=99;
        ok(p.copyValues()[0]!=99,"immutable parameter accessor");
        BatchGradient diff=KAIYoloXHeadTrainingCore.differentiate(p,batch,h);
        eq(diff.loss().positives(),1,"positive count");
        eq(diff.loss().negatives(),1,"negative count");
        ok(diff.loss().total()>0,"nonzero loss");
        eq(diff.gradient().length,p.parameterCount(),"full gradient");
        double[] grad=diff.gradient();grad[0]=999;
        ok(diff.gradient()[0]!=999,"immutable gradient accessor");
        // Numerical derivative of EVERY weight tests all branches, including bias and background-only objectness.
        double epsilon=1e-5;
        double[] base=p.copyValues();
        for(int i=0;i<base.length;i++) {
            double[] w=base.clone();w[i]+=epsilon;
            double plus=evaluate(p.withValues(w),batch,h).total();
            w[i]-=2*epsilon;
            double minus=evaluate(p.withValues(w),batch,h).total();
            double numeric=(plus-minus)/(2*epsilon);
            close(diff.gradient()[i],numeric,5e-7,"central difference for parameter "+i);
        }
        double[][] dx=diff.featureGradients();
        eq(dx.length,2,"feature gradient for each grid cell");
        eq(dx[0].length,3,"feature gradient has full feature width");
        dx[0][0]=999;
        ok(diff.featureGradients()[0][0]!=999,"feature gradient immutable accessor");
        // dLoss/dFeature also matches central differences for both grid cells.
        for(int sampleIdx=0;sampleIdx<batch.size();sampleIdx++) {
            for(int feature=0;feature<3;feature++) {
                Example old=batch.get(sampleIdx);
                double[] changed=old.features();changed[feature]+=epsilon;
                Example hi=new Example(changed,old.gridX(),old.gridY(),old.stride(),old.classIndex(),
                                       old.cx(),old.cy(),old.width(),old.height());
                List<Example> plus=new ArrayList<>(batch);plus.set(sampleIdx,hi);
                changed[feature]-=2*epsilon;
                Example lo=new Example(changed,old.gridX(),old.gridY(),old.stride(),old.classIndex(),
                                       old.cx(),old.cy(),old.width(),old.height());
                List<Example> minus=new ArrayList<>(batch);minus.set(sampleIdx,lo);
                double numeric=(evaluate(p,plus,h).total()-evaluate(p,minus,h).total())/(2*epsilon);
                close(diff.featureGradients()[sampleIdx][feature],numeric,5e-7,
                      "feature gradient finite difference cell "+sampleIdx+", feature "+feature);
            }
        }
        // All-negative batch: objectness only, zero box and zero classification loss.
        BatchGradient negative=differentiate(p,List.of(neg),h);
        eq(negative.loss().positives(),0,"background-only allowed");
        close(negative.loss().box(),0,0,"no box loss for background");
        close(negative.loss().classification(),0,0,"no class loss for background");
        for(int i=0;i<negative.gradient().length;i++)
            if(i/(p.features()+1)!=4)close(negative.gradient()[i],0,0,"zero nonobject grad "+i);
        // Gradient clipping and actual AdamW updates, not a planned or mocked optimizer.
        Optimizer optimizer=new Optimizer(p);
        double initial=evaluate(p,batch,h).total();
        Parameters current=p;
        for(int i=0;i<500;i++) {
            StepResult result=trainBatch(current,optimizer,batch,h);
            eq(result.step(),(long)(i+1),"adam step "+i);
            ok(Double.isFinite(result.gradientNorm()),"norm "+i);
            current=result.parameters();
        }
        double finalLoss=evaluate(current,batch,h).total();
        ok(finalLoss<initial*0.4,"training really reduces total loss: "+initial+" => "+finalLoss);
        eq(optimizer.step(),500L,"optimizer steps persisted");
        eq(p.copyValues().length,current.copyValues().length,"original dims retained");
        ok(!Arrays.equals(p.copyValues(),current.copyValues()),"weights were really updated");
        // Numerical stability under large-but-finite logits.
        Parameters extreme=p.withValues(new double[p.parameterCount()]);
        double[] large=extreme.copyValues(); large[4*(p.features()+1)+p.features()]=1000;
        ok(Double.isFinite(evaluate(extreme.withValues(large),batch,h).total()),"BCE logit +1000 stable");
        large[4*(p.features()+1)+p.features()]=-1000;
        ok(Double.isFinite(evaluate(extreme.withValues(large),batch,h).total()),"BCE logit -1000 stable");
        expect(IllegalArgumentException.class,()->p.logits(new double[]{Double.NaN,1,2}),"reject NaN");
        expect(IllegalArgumentException.class,()->new Hyper(-1,.9,.999,1e-8,0,1,1,1,1),"reject bad rate");
        expect(IllegalArgumentException.class,()->new Parameters(1,0,1),"reject no classes");
        expect(IllegalArgumentException.class,()->differentiate(p,List.of(),h),"reject empty batch");
        expect(IllegalArgumentException.class,()->differentiate(p,List.of(Example.positive(new double[]{1,2,3},1,1,8,2,9,9,4,4)),h),"reject unmapped class");
        Path temp=Files.createTempDirectory("kai-iter8-reference-");
        String classHash="abcdef0123456789".repeat(4);
        Path ckpt=temp.resolve("head.kaiyolohead");
        saveCheckpoint(ckpt,current,optimizer,classHash);
        Restored restore=loadCheckpoint(ckpt,classHash);
        eq(restore.optimizer().step(),500L,"checkpoint includes Adam step");
        ok(Arrays.equals(restore.parameters().copyValues(),current.copyValues()),"weights restored exactly");
        ok(Arrays.equals(restore.optimizer().firstMoments(),optimizer.firstMoments()),"first moments restored exactly");
        ok(Arrays.equals(restore.optimizer().secondMoments(),optimizer.secondMoments()),"second moments restored exactly");
        StepResult resumed=trainBatch(restore.parameters(),restore.optimizer(),batch,h);
        StepResult uninterrupted=trainBatch(current,optimizer,batch,h);
        ok(Arrays.equals(resumed.parameters().copyValues(),uninterrupted.parameters().copyValues()),"resumed training is bit identical");
        expect(IOException.class,()->saveCheckpoint(ckpt,restore.parameters(),optimizer,classHash),"never overwrite checkpoint");
        expect(IOException.class,()->loadCheckpoint(ckpt,"0".repeat(64)),"class map fingerprint fail-closed");
        byte[] backup=Files.readAllBytes(ckpt);
        backup[50]^=1; Files.write(ckpt,backup);
        expect(IOException.class,()->loadCheckpoint(ckpt,classHash),"checkpoint tampering detected");
        Files.delete(ckpt);
        // End-to-end bridge to the immutable iteration-7 export (real PNG/labels in test).
        KAIVisualLearningRepository repository=new KAIVisualLearningRepository(temp.resolve("learning"));
        var editor=repository.edit();
        editor.putCategory("person","Persona");editor.putCategory("apple","Manzana");
        newSample(editor,temp,"train","group.train","person",Split.TRAIN,Color.RED,16,24);
        newSample(editor,temp,"val","group.val","apple",Split.VALIDATION,Color.BLUE,40,40);
        long revision=editor.commit().revision();
        ClassMap classes=new ClassMap(List.of(new TrainingClass(0,"Persona",List.of("person")),
                                               new TrainingClass(1,"Manzana",List.of("apple"))));
        Path exportPath=temp.resolve("frozen-training");
        ExportResult exported=KAIVisualLearningMulticlassDataset.export(repository,revision,classes,Policy.safeDefaults(),exportPath);
        eq(exported.train(),1,"one train image");
        eq(exported.validation(),1,"one holdout image");
        Bundle loaded=KAIYoloXFrozenDatasetReader.open(exportPath);
        eq(loaded.classes().classes().size(),2,"frozen class count");
        eq(loaded.sourceRevision(),revision,"frozen source revision");
        eq(loaded.samples().size(),2,"frozen samples");
        eq(loaded.forSplit(KAIYoloXFrozenDatasetReader.Split.TRAIN).size(),1,"train dataset only");
        eq(loaded.forSplit(KAIYoloXFrozenDatasetReader.Split.VALIDATION).size(),1,"validation isolated");
        KAIYoloXFrozenDatasetReader.Sample sample=loaded.forSplit(KAIYoloXFrozenDatasetReader.Split.TRAIN).get(0);
        eq(sample.labels().get(0).classId(),0,"train class ID preserved");
        List<GridFeature> grid=List.of(new GridFeature(2,3,8,new double[]{1,2,3}),
                                       new GridFeature(1,3,8,new double[]{0,1,1}));
        List<Example> assigned=KAIYoloXFrozenDatasetReader.centerCellAssignments(sample,grid);
        eq(assigned.size(),2,"assigned two feature cells");
        eq(assigned.get(0).classIndex(),0,"correct positive cell");
        eq(assigned.get(1).classIndex(),-1,"correct negative cell");
        close(assigned.get(0).cx(),20,1e-8,"YOLO normalized cx => pixels");
        close(assigned.get(0).cy(),28,1e-8,"YOLO normalized cy => pixels");
        expect(IllegalArgumentException.class,()->KAIYoloXFrozenDatasetReader.centerCellAssignments(sample,
               List.of(new GridFeature(0,0,8,new double[]{1,2,3}))),"fail when no grid covers annotation");
        expect(IllegalArgumentException.class,()->KAIYoloXFrozenDatasetReader.centerCellAssignments(sample,
               List.of(grid.get(0),grid.get(0))),"reject duplicate grid assignment");
        // The dataset parser rejects a changed label even if the manifest stays unchanged.
        Path labelFile=exportPath.resolve("labels/train/train.txt");
        Files.writeString(labelFile,"0 0.5 0.5 0.5 0.5\n",StandardCharsets.UTF_8);
        expect(IOException.class,()->KAIYoloXFrozenDatasetReader.open(exportPath),"tampered label SHA-256");
        System.out.printf("[KAI-YOLOX-HEAD-REFERENCE] PASS checks=%d weightGradientCheck=28 featureGradientCheck=6 loss=%.6f->%.6f adamSteps=%d checkpointSha=true frozenDataset=true noBackboneTraining=true noCUDA=true%n",
                          checks,initial,finalLoss,optimizer.step());
    }
    private static void newSample(KAIVisualLearningRepository.Editor editor,Path temp,
                                  String id,String group,String category,Split split,Color color,int x,int y) throws Exception {
        Path image=temp.resolve(id+".png");
        BufferedImage img=new BufferedImage(80,80,BufferedImage.TYPE_INT_ARGB);
        Graphics2D graphics=img.createGraphics();
        graphics.setColor(color);graphics.fillRect(0,0,80,80);
        graphics.setColor(Color.BLACK);graphics.drawLine(0,0,79,79);graphics.dispose();
        ImageIO.write(img,"png",image.toFile());
        editor.importImage(image,id,group);
        editor.setSplit(id,split);
        editor.putBox(id,new Box("b-"+id,category,x,y,8,8));
        editor.setReview(id,Review.APPROVED);
    }
    private static void eq(Object actual,Object expected,String msg) {
        if(!actual.equals(expected))throw new AssertionError(msg+": expected "+expected+" got "+actual);
        checks++;
    }
    private static void ok(boolean pass,String msg) {if(!pass)throw new AssertionError(msg);checks++;}
    private static void close(double a,double b,double tolerance,String msg) {
        if(!Double.isFinite(a) || !Double.isFinite(b) || Math.abs(a-b)>tolerance)
            throw new AssertionError(msg+": "+a+" vs "+b);
        checks++;
    }
    private interface Block {void run()throws Exception;}
    private static void expect(Class<? extends Throwable> type,Block run,String msg)throws Exception {
        try {run.run();}
        catch(Throwable e) {if(type.isInstance(e)){checks++;return;}throw new AssertionError(msg+" wrong exception "+e,e);}
        throw new AssertionError("Expected "+type.getSimpleName()+": "+msg);
    }
}
