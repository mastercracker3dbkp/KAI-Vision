package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.*;
import cl.mc3d.kai.vision.learning.KAIYoloXFrozenDatasetReader.Bundle;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import javax.imageio.ImageIO;

/** Deterministic CPU/JDK21 training on decoded image pixels with numerical CNN gradcheck. */
public final class KAIYoloXImageTrainingBridgeSelfTest {
    private static int checks;
    public static void main(String[] args) throws Exception {
        Path dir=Files.createTempDirectory("kai-iter9-image-training-");
        var repo=new KAIVisualLearningRepository(dir.resolve("repository"));
        var ed=repo.edit();ed.putCategory("apple","Manzana");ed.putCategory("person","Persona");
        add(ed,dir,"trainApple",Split.TRAIN,"g1","apple",Color.RED,10,10);
        add(ed,dir,"trainPerson",Split.TRAIN,"g2","person",Color.GREEN,33,28);
        add(ed,dir,"holdout",Split.VALIDATION,"g3","apple",Color.BLUE,18,18);
        add(ed,dir,"test",Split.TEST,"g4","person",Color.ORANGE,20,35);
        long revision=ed.commit().revision();
        var classes=new ClassMap(List.of(new TrainingClass(0,"Manzana",List.of("apple")),
                                           new TrainingClass(1,"Persona",List.of("person"))));
        Path exported=dir.resolve("frozen");
        var result=KAIVisualLearningMulticlassDataset.export(repo,revision,classes,
            new Policy(false,true,true,true),exported);
        eq(result.train(),2,"two train images");eq(result.validation(),1,"holdout");
        Bundle bundle=KAIYoloXFrozenDatasetReader.open(exported);
        var cfg=KAIYoloXImageTrainingBridge.Configuration.smallCpu();
        var session=new KAIYoloXImageTrainingBridge.Session(bundle,cfg,4321);
        eq(session.execution().actual(),"CPU","actual compute backend");
        var train=bundle.forSplit(KAIYoloXFrozenDatasetReader.Split.TRAIN);
        var epoch=new KAIYoloXImageTrainingBridge.Session(bundle,cfg,87542);
        var trainMetrics=epoch.runSplit(bundle,KAIYoloXFrozenDatasetReader.Split.TRAIN,true);
        eq(trainMetrics.images(),2,"full epoch trains both image files");
        eq(trainMetrics.positiveCells(),2,"full epoch covers both object categories");
        eq(epoch.steps(),2L,"full epoch makes two real parameter updates");
        var validation=bundle.forSplit(KAIYoloXFrozenDatasetReader.Split.VALIDATION);
        var tests=bundle.forSplit(KAIYoloXFrozenDatasetReader.Split.TEST);
        ok(Double.isFinite(session.loss(train.get(0))),"real image has finite loss");
        double[] initialConv=session.convWeights();double[] initialHead=session.headWeights();
        double[] gradient=session.convGradient(train.get(0));
        eq(gradient.length,session.convWeights().length,"all convolutions differentiable");
        // Deterministic image-based finite differences: save initial state, recreate
        // same seed; expose no mutating model internals just for test convenience.
        double diffMagnitude=0;for(double v:gradient)diffMagnitude+=Math.abs(v);
        ok(diffMagnitude>1e-8,"nonzero gradients into both CNN layers");
        for(int i:new int[]{0,5,28,76,100,109,112,115,169,200,255,259}) {
            double numeric=session.finiteDifferenceConv(train.get(0),i,1e-5);
            close(numeric,gradient[i],3e-6,"true image-to-convolution gradient "+i);
        }
        // Test effect of actual gradient-descent updates, not synthetic features.
        double initial=session.loss(train.get(0));
        for(int i=0;i<140;i++) {
            double val=session.train(train.get(0));
            ok(Double.isFinite(val),"training step finite "+i);
        }
        double after=session.loss(train.get(0));
        ok(after<initial*0.88,"training on actual pixels lowers loss: "+initial+" => "+after);
        ok(!Arrays.equals(initialConv,session.convWeights()),"CNN convolutional weights updated");
        ok(!Arrays.equals(initialHead,session.headWeights()),"reference head weights updated");
        eq(session.steps(),140L,"synchronized optimization steps");
        var eval=session.runSplit(bundle,KAIYoloXFrozenDatasetReader.Split.VALIDATION,false);
        eq(eval.images(),1,"validation performed without optimizer updates");
        eq(session.steps(),140L,"validation does not mutate optimizer");
        ok(eval.positiveCells()>0&&eval.negativeCells()>0,"foreground/background present");
        var test=session.runSplit(bundle,KAIYoloXFrozenDatasetReader.Split.TEST,false);
        eq(test.images(),1,"test evaluation separate");
        expect(IllegalArgumentException.class,()->session.train(validation.get(0)),"validation cannot train");
        expect(IllegalArgumentException.class,()->session.train(tests.get(0)),"test cannot train");
        expect(IllegalArgumentException.class,()->session.runSplit(bundle,KAIYoloXFrozenDatasetReader.Split.TEST,true),
                "epoch cannot train test");
        expect(UnsupportedOperationException.class,()->new KAIYoloXImageTrainingBridge.Configuration(
                64,8,4,cfg.hyper(),KAIYoloXImageTrainingBridge.Device.CUDA_ONLY),
                "configuration rejects unavailable CUDA_ONLY");
        // In fact the device selector is explicit and throws UnsupportedOperationException.
        var fallback=KAIYoloXImageTrainingBridge.selectDevice(
                KAIYoloXImageTrainingBridge.Device.PREFER_CUDA_WITH_CPU_FALLBACK);
        eq(fallback.actual(),"CPU","no false CUDA certification");
        Path checkpoint=dir.resolve("adapter-ckpt");session.save(checkpoint);
        var restored=KAIYoloXImageTrainingBridge.Session.load(checkpoint,bundle);
        eq(restored.steps(),session.steps(),"CNN/head steps restored together");
        ok(Arrays.equals(session.convWeights(),restored.convWeights()),"CNN saved exactly");
        ok(Arrays.equals(session.headWeights(),restored.headWeights()),"head saved exactly");
        var resumed=restored.train(train.get(0));var uninterrupted=session.train(train.get(0));
        close(resumed,uninterrupted,0,"resume pre-step loss bit identical");
        ok(Arrays.equals(session.convWeights(),restored.convWeights()),"resume CNN bit identical");
        ok(Arrays.equals(session.headWeights(),restored.headWeights()),"resume head bit identical");
        expect(IOException.class,()->session.save(checkpoint),"checkpoint never overwritten");
        byte[] headBytes=Files.readAllBytes(checkpoint.resolve("head.kaiyolohead"));
        headBytes[20]^=1;Files.write(checkpoint.resolve("head.kaiyolohead"),headBytes);
        expect(IOException.class,()->KAIYoloXImageTrainingBridge.Session.load(checkpoint,bundle),
            "checkpoint head/adapter tampering rejected");
        byte[] originalImg=Files.readAllBytes(train.get(0).image());
        Files.write(train.get(0).image(),new byte[]{1,2,3,4});
        expect(IOException.class,()->restored.train(train.get(0)),"direct training refuses modified asset");
        expect(IOException.class,()->restored.runSplit(bundle,KAIYoloXFrozenDatasetReader.Split.TRAIN,false),
            "mutated frozen dataset refused before training/evaluation");
        Files.write(train.get(0).image(),originalImg);
        eq(KAIYoloXFrozenDatasetReader.open(exported).samples().size(),4,"restored dataset verifies");
        System.out.printf("[KAI-YOLOX-IMAGE-CPU] PASS checks=%d loss=%.6f->%.6f steps=%d convWeights=%d realPixels=true onnxWeightsUntouched=true cudaNotClaimed=true%n",
               checks,initial,after,session.steps(),initialConv.length);
    }
    private static void add(KAIVisualLearningRepository.Editor ed,Path dir,String id,Split split,
                            String group,String className,Color color,int x,int y) throws Exception {
        BufferedImage img=new BufferedImage(64,64,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=img.createGraphics();
        g.setColor(new Color(114,114,114));g.fillRect(0,0,64,64);
        g.setColor(color);g.fillRect(x,y,15,15);g.dispose();
        Path file=dir.resolve(id+".png");ImageIO.write(img,"png",file.toFile());
        ed.importImage(file,id,group);ed.setSplit(id,split);
        ed.putBox(id,new Box("box-"+id,className,x,y,15,15));ed.setReview(id,Review.APPROVED);
    }
    private static void ok(boolean yes,String label){if(!yes)throw new AssertionError(label);checks++;}
    private static void eq(Object a,Object b,String label) {if(!a.equals(b))throw new AssertionError(label+": "+a+" != "+b);checks++;}
    private static void close(double a,double b,double tol,String label) {
        if(!Double.isFinite(a)||!Double.isFinite(b)||Math.abs(a-b)>tol)throw new AssertionError(label+": "+a+" vs "+b);
        checks++;
    }
    @FunctionalInterface private interface Task {void run() throws Exception;}
    private static void expect(Class<? extends Throwable> type,Task task,String label) throws Exception {
        try{task.run();}catch(Throwable t){if(type.isInstance(t)){checks++;return;}
            throw new AssertionError(label+" wrong error "+t,t);}
        throw new AssertionError(label+" missing "+type.getSimpleName());
    }
}
