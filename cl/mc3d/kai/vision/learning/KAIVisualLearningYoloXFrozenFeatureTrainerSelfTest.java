package cl.mc3d.kai.vision.learning;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

/** Iteration 14 frozen ONNX feature binding and fail-closed reference head training. */
public final class KAIVisualLearningYoloXFrozenFeatureTrainerSelfTest {
    private static int checks;
    private static void ok(boolean b,String label) {
        if(!b)throw new AssertionError(label);checks++;
    }
    private interface Op {void run()throws Exception;}
    private static void reject(Op x,String label)throws Exception {
        try{x.run();}catch(IllegalArgumentException|IllegalStateException|java.io.IOException expected){checks++;return;}
        throw new AssertionError("Expected rejection: "+label);
    }
    public static void main(String[] args)throws Exception {
        ByteArrayOutputStream log=new ByteArrayOutputStream();PrintStream orig=System.out;
        try(PrintStream capture=new PrintStream(log,true,StandardCharsets.UTF_8)){
            System.setOut(capture);
            KAIVisualLearningGeneralSupervisionBalanceSelfTest.main(new String[0]);
        } finally {System.setOut(orig);}
        String line=log.toString(StandardCharsets.UTF_8);
        int off=line.indexOf(" fixture=");
        ok(line.contains("RESULT=PASS") && off>=0,"approved dataset test fixture");
        Path approved=Path.of(line.substring(off+9).trim()).resolve("published");
        var adapter=KAIVisualLearningYoloXTensorAdapter.open(approved,
                new KAIVisualLearningYoloXTensorAdapter.Options(96,96,16_000_000));
        String hash="a".repeat(64);
        class Stub implements KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureSource {
            int calls;
            @Override public KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureMap extract(
                    KAIVisualLearningYoloXTensorAdapter.Tensor sample) {
                calls++;
                int w=sample.width()/16,h=sample.height()/16,plane=w*h;
                float[] rgb=sample.bgrNchw(),values=new float[5*plane];
                for(int y=0;y<h;y++)for(int x=0;x<w;x++){
                    int pos=y*w+x,center=(y*16+8)*sample.width()+x*16+8;
                    for(int c=0;c<3;c++)values[c*plane+pos]=rgb[c*sample.width()*sample.height()+center]/255f;
                    values[3*plane+pos]=(x+1)/10f;
                    values[4*plane+pos]=(y+1)/10f;
                }
                return new KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureMap(5,h,w,values);
            }
            @Override public String graphFingerprint(){return hash;}
            @Override public String tapName(){return "test-frozen-pan-node";}
        }
        Stub f=new Stub();
        var cfg=KAIVisualLearningYoloXFrozenFeatureTrainer.Configuration.reference();
        var trainer=new KAIVisualLearningYoloXFrozenFeatureTrainer(adapter,f,cfg);
        ok(trainer.steps()==0 && f.calls==1,"frozen model feature probe initializes trainer");
        ok(trainer.featureWidth()==5,"dynamic model feature width not pixel-8");
        ok(trainer.frozenModelFingerprint().equals(hash),"ONNX model fingerprint binding");
        ok(trainer.classMapFingerprint().equals(adapter.classMapSha256()),"approved class-map binding");
        ok(trainer.datasetFingerprint().equals(adapter.bundleSha256()),"dataset binding");
        ok(trainer.intermediateName().equals("test-frozen-pan-node"),"exact graph tensor name");
        var examples=trainer.examples(adapter.trainTensor("toyota0"));
        ok(examples.size()==36,"96x96 / stride 16 yields 36 NCHW feature cells");
        ok(examples.stream().filter(e->e.classIndex()>=0).count()==1,"one labeled vehicle positive");
        ok(examples.stream().filter(e->e.classIndex()<0).count()==35,"negative objectness cells remain");
        ok(examples.stream().allMatch(e->e.features().length==5),"real network channel vectors only");
        ok(examples.stream().flatMapToDouble(e->Arrays.stream(e.features())).allMatch(Double::isFinite),
                "all bounded activations finite");
        var first=examples.get(0);double[] edit=first.features();edit[0]=42;
        ok(first.features()[0]!=42,"features defensively copied");
        var holdout=adapter.ids(KAIVisualLearningYoloXTensorAdapter.Partition.VALIDATION);
        var before=trainer.validate(holdout);
        ok(before.images()==3 && Double.isFinite(before.meanLoss()),"holdout evidence from separate partition");
        ok(trainer.steps()==0,"validation never advances optimizer");
        double[] pre=trainer.parameterSnapshot();
        var loss=trainer.train(List.of("toyota0","lemon0"));
        ok(trainer.steps()==1,"real differentiable head updated by AdamW");
        ok(loss.positives()==2 && loss.negatives()>0,"class and objectness gradients are nonempty");
        ok(Double.isFinite(loss.total()) && loss.total()>0,"loss finite");
        ok(!Arrays.equals(pre,trainer.parameterSnapshot()),"head parameters actually changed");
        long steps=trainer.steps();double[] snap=trainer.parameterSnapshot();
        trainer.validate(holdout);
        ok(steps==trainer.steps() && Arrays.equals(snap,trainer.parameterSnapshot()),"validation strictly read-only");
        reject(()->trainer.train(List.of("toyota2")),"holdout must not train");
        reject(()->trainer.train(List.of("toyota0","toyota0")),"duplicate samples");
        reject(()->trainer.train(List.of()),"empty batch");
        reject(()->trainer.train(List.of("missing")),"missing approved sample");
        reject(()->trainer.validate(List.of("toyota0")),"training image must not validate");
        reject(()->new KAIVisualLearningYoloXFrozenFeatureTrainer(adapter,new Stub(){
            @Override public String graphFingerprint(){return "unverified";}
        },cfg),"invalid model fingerprint");
        reject(()->new KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureMap(1,2,2,
                new float[]{1,2,Float.NaN,4}),"nonfinite activations");
        var badStride=new KAIVisualLearningYoloXFrozenFeatureTrainer.Configuration(8,2,1,cfg.hyper());
        reject(()->new KAIVisualLearningYoloXFrozenFeatureTrainer(adapter,new Stub(),badStride),
                "ONNX spatial stride mismatch");
        var inconsistent=new KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureSource(){
            @Override public KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureMap extract(
                    KAIVisualLearningYoloXTensorAdapter.Tensor sample) {
                return new KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureMap(6,6,6,new float[6*36]);
            }
            @Override public String graphFingerprint(){return hash;}
            @Override public String tapName(){return "incompatible";}
        };
        var bad=new KAIVisualLearningYoloXFrozenFeatureTrainer(adapter,inconsistent,cfg);
        ok(bad.featureWidth()==6,"different valid intermediate channel count creates independent head");
        Path photo=approved.resolve("yolox/images/train/toyota0.png");
        byte[] original=Files.readAllBytes(photo);
        Files.write(photo,new byte[]{7});
        reject(()->trainer.train(List.of("toyota0")),"modified photograph SHA mismatch");
        Files.write(photo,original);
        ok(trainer.steps()==steps,"rejected batches do not advance optimizer");
        System.out.println("KAI-GENERAL-YOLOX-ITER14 RESULT=PASS checks="+checks+" fixture="+approved);
    }
}
