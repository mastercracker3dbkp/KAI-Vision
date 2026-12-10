package cl.mc3d.kai.vision.learning;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Set;

/** Iteration 15 retention/replay gate with independent historic vehicle holdout. */
public final class KAIVisualLearningYoloXIncrementalRetentionSelfTest {
    private static int checks;
    private static void ok(boolean value,String why){if(!value)throw new AssertionError(why);checks++;}
    private interface Operation{void run()throws Exception;}
    private static void fails(Operation action,String why)throws Exception{
        try{action.run();}catch(IllegalArgumentException|IllegalStateException expected){checks++;return;}
        throw new AssertionError("Should reject "+why);
    }
    public static void main(String[] args)throws Exception {
        ByteArrayOutputStream text=new ByteArrayOutputStream();PrintStream save=System.out;
        try(PrintStream muted=new PrintStream(text,true,StandardCharsets.UTF_8)){
            System.setOut(muted);
            KAIVisualLearningGeneralSupervisionBalanceSelfTest.main(new String[0]);
        }finally{System.setOut(save);}
        String log=text.toString(StandardCharsets.UTF_8);
        int i=log.indexOf(" fixture=");
        ok(i>=0&&log.contains("RESULT=PASS"),"prerequisite approved dataset built");
        Path published=Path.of(log.substring(i+9).trim()).resolve("published");
        var data=KAIVisualLearningYoloXTensorAdapter.open(published,
                    new KAIVisualLearningYoloXTensorAdapter.Options(96,96,16_000_000));
        int vehicle=data.trainTensor("toyota0").targets().get(0).classChannel();
        int fruit=data.trainTensor("lemon0").targets().get(0).classChannel();
        ok(vehicle!=fruit && data.classCount()==2,"vehicle and new fruit categories distinct");
        var provider=new KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureSource(){
            @Override public KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureMap extract(
                    KAIVisualLearningYoloXTensorAdapter.Tensor sample){
                int w=sample.width()/16,h=sample.height()/16,p=w*h;
                float[] rgb=sample.bgrNchw(),f=new float[5*p];
                for(int y=0;y<h;y++)for(int x=0;x<w;x++){
                    int pos=y*w+x,center=(y*16+8)*sample.width()+x*16+8;
                    for(int c=0;c<3;c++)f[c*p+pos]=rgb[c*sample.width()*sample.height()+center]/255f;
                    f[3*p+pos]=(x+1)/10f;f[4*p+pos]=(y+1)/10f;
                }
                return new KAIVisualLearningYoloXFrozenFeatureTrainer.FeatureMap(5,h,w,f);
            }
            @Override public String graphFingerprint(){return "a".repeat(64);}
            @Override public String tapName(){return "reference-freeze-node";}
        };
        var frozen=new KAIVisualLearningYoloXFrozenFeatureTrainer(data,provider,
                KAIVisualLearningYoloXFrozenFeatureTrainer.Configuration.reference());
        // Mimic an established historic vehicle reference head before fruit is introduced.
        for(int n=0;n<5;n++)frozen.train(List.of("toyota0","ford0"));
        double[] baselineValues=frozen.parameterSnapshot();
        var original=new KAIYoloXHeadTrainingCore.Parameters(5,data.classCount(),7L).withValues(baselineValues);
        var binding=KAIVisualLearningYoloXIncrementalRetention.bindingOf(frozen);
        var hyper=KAIYoloXHeadTrainingCore.Hyper.defaults();
        var loose=new KAIVisualLearningYoloXIncrementalRetention.Policy(
                Set.of(vehicle),Set.of(fruit),2,64,1,10,10,0);
        var test=KAIVisualLearningYoloXIncrementalRetention.attempt(data,frozen,original,binding,loose,hyper);
        ok(test.optimizationSteps()==4,"new-category images paired with historical vehicle replay");
        ok(test.byClass().size()==2,"every old and new category gets independent holdout evaluation");
        var old=test.byClass().stream().filter(m->m.channel()==vehicle).findFirst().orElseThrow();
        var novel=test.byClass().stream().filter(m->m.channel()==fruit).findFirst().orElseThrow();
        ok(old.protectedCategory()&&!novel.protectedCategory(),"retention evaluated per category");
        ok(old.heldOutPositiveBoxes()>0&&novel.heldOutPositiveBoxes()>0,"independent class holdouts mandatory");
        ok(Double.isFinite(test.negativeLossBefore())&&Double.isFinite(test.negativeLossAfter()),
                "background false-positive proxy evaluated on heldout negatives");
        ok(test.oldReferenceSha256().matches("[a-f0-9]{64}")&&
                test.trainedCandidateSha256().matches("[a-f0-9]{64}"),"original and candidate fingerprinted");
        ok(!test.oldReferenceSha256().equals(test.trainedCandidateSha256()),"actual incremental AdamW optimization");
        ok(test.auditTsv().contains("FROZEN_GRAPH\t")&&test.auditTsv().contains("CHANNEL\t"),
                "audit binds real frozen source and per-class retention");
        ok(Arrays.equals(original.copyValues(),baselineValues),"original parameter array unchanged");
        ok(test.byClass().stream().allMatch(m->Double.isFinite(m.before())&&Double.isFinite(m.after())),
                "finite supervised loss before and after");
        // Need a strict new-class gain to prove a rejected experiment rolls back exactly.
        var impossibleGain=new KAIVisualLearningYoloXIncrementalRetention.Policy(
                Set.of(vehicle),Set.of(fruit),2,64,1,10,10,10);
        var rejected=KAIVisualLearningYoloXIncrementalRetention.attempt(
                data,frozen,original,binding,impossibleGain,hyper);
        ok(rejected.verdict()==KAIVisualLearningYoloXIncrementalRetention.Verdict.REJECTED_NEW_CLASS,
                "reject when new category has insufficient improvement");
        ok(!rejected.mayUseReferenceCandidate(),"rejected candidate never selectable");
        ok(Arrays.equals(rejected.selectedReferenceParameters().copyValues(),baselineValues),
                "reject restores bit-identical original reference head");
        ok(rejected.trainedCandidateSha256().equals(test.trainedCandidateSha256()),
                "reproducible replay and deterministic candidate fingerprints");
        if(test.mayUseReferenceCandidate())
            ok(Arrays.equals(test.selectedReferenceParameters().copyValues(),baselineValues)==false,
                    "accepted head distinct from historic weights");
        else ok(Arrays.equals(test.selectedReferenceParameters().copyValues(),baselineValues),
                    "other fail-closed gates also restore original");
        var forged=new KAIVisualLearningYoloXIncrementalRetention.Binding(
                binding.datasetSha256(),binding.classMapSha256(),"b".repeat(64),binding.intermediateName());
        fails(()->KAIVisualLearningYoloXIncrementalRetention.attempt(
                data,frozen,original,forged,loose,hyper),"different ONNX fingerprint");
        fails(()->KAIVisualLearningYoloXIncrementalRetention.attempt(data,frozen,original,binding,
                new KAIVisualLearningYoloXIncrementalRetention.Policy(Set.of(vehicle),Set.of(fruit),2,1,1,10,10,0),hyper),
                "optimization cap");
        fails(()->KAIVisualLearningYoloXIncrementalRetention.attempt(data,frozen,original,binding,
                new KAIVisualLearningYoloXIncrementalRetention.Policy(Set.of(vehicle),Set.of(vehicle),2,64,1,10,10,0),hyper),
                "overlapping classes");
        fails(()->KAIVisualLearningYoloXIncrementalRetention.attempt(data,frozen,original,binding,
                new KAIVisualLearningYoloXIncrementalRetention.Policy(Set.of(vehicle),Set.of(),2,64,1,10,10,0),hyper),
                "missing new class");
        fails(()->KAIVisualLearningYoloXIncrementalRetention.attempt(data,frozen,original,binding,
                new KAIVisualLearningYoloXIncrementalRetention.Policy(Set.of(vehicle),Set.of(fruit,22),2,64,1,10,10,0),hyper),
                "unmapped category");
        fails(()->KAIVisualLearningYoloXIncrementalRetention.attempt(data,frozen,
                new KAIYoloXHeadTrainingCore.Parameters(7,2,1),binding,loose,hyper),
                "incompatible reference feature shape");
        System.out.println("KAI-GENERAL-YOLOX-ITER15 RESULT=PASS checks="+checks+
                " status="+test.verdict()+" replaySteps="+test.optimizationSteps()+
                " vehicleChannel="+vehicle+" newFruitChannel="+fruit+
                " vehicleLoss="+old.before()+"->"+old.after());
    }
}
