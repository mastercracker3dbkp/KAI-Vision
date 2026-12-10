package cl.mc3d.kai.vision.learning;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class KAIYoloXProductiveRetentionGateSelfTest {
    private static int checks;
    private static final Map<Integer,String> PRIOR=Map.of(0,"vehicle");
    private static final Map<Integer,String> NEXT=Map.of(0,"vehicle",1,"bottle");
    private static void ok(boolean v){checks++;if(!v)throw new AssertionError("test #"+checks);}
    private static void rejects(Runnable r){boolean yes=false;try{r.run();}catch(IllegalArgumentException|IllegalStateException e){yes=true;}ok(yes);}
    private static KAIYoloXProductiveRetentionGate.Verdict assess(
                  KAIYoloXProductiveGraphOptimizer.Session s,KAIYoloXProductiveGraphOptimizer.Candidate c){
        return KAIYoloXProductiveRetentionGate.evaluate(s.snapshot(),c,PRIOR,NEXT,
          KAIYoloXProductiveGraphOptimizerSelfTest.training(),
          KAIYoloXProductiveGraphOptimizerSelfTest.examples(KAIYoloXProductiveRetentionGate.Partition.VALIDATION),
          KAIYoloXProductiveRetentionGate.Limits.conservative(),KAIYoloXProductiveGraphOptimizerSelfTest.squared());
    }
    public static void main(String[] args){
        var s=KAIYoloXProductiveGraphOptimizerSelfTest.session();var baseline=s.snapshot();
        var positive=KAIYoloXProductiveGraphOptimizerSelfTest.improve(s);
        var verdict=assess(s,positive);
        ok(verdict.accepted());ok(verdict.reasons().isEmpty());ok(verdict.perClass().size()==2);
        ok(verdict.perClass().get(0).protectedClass());ok(!verdict.perClass().get(1).protectedClass());
        ok(verdict.perClass().get(0).passes());ok(verdict.perClass().get(1).passes());
        var accepted=s.commit(positive,verdict);ok(accepted.revision()==1);
        ok(!accepted.digest().equals(baseline.digest()));
        rejects(()->s.commit(positive,verdict));
        var wrongDirection=s.propose(KAIYoloXProductiveGraphOptimizerSelfTest.backward(s,+1),
          new KAIYoloXTrainableConvolution.Hyper(.5,.9,.999,1e-8,0,1));
        var decline=assess(s,wrongDirection);
        ok(!decline.accepted());ok(!decline.reasons().isEmpty());
        rejects(()->s.commit(wrongDirection,decline));ok(s.snapshot().digest().equals(accepted.digest()));
        var candidate=KAIYoloXProductiveGraphOptimizerSelfTest.improve(s);
        var duplicated=new ArrayList<>(KAIYoloXProductiveGraphOptimizerSelfTest.examples(KAIYoloXProductiveRetentionGate.Partition.VALIDATION));
        duplicated.add(duplicated.get(0));
        rejects(()->KAIYoloXProductiveRetentionGate.evaluate(s.snapshot(),candidate,PRIOR,NEXT,
          KAIYoloXProductiveGraphOptimizerSelfTest.training(),duplicated,
          KAIYoloXProductiveRetentionGate.Limits.conservative(),KAIYoloXProductiveGraphOptimizerSelfTest.squared()));
        var wrongSplit=new ArrayList<>(KAIYoloXProductiveGraphOptimizerSelfTest.examples(KAIYoloXProductiveRetentionGate.Partition.VALIDATION));
        wrongSplit.set(0,new KAIYoloXProductiveRetentionGate.Example("bad",KAIYoloXProductiveGraphOptimizerSelfTest.sha("bad"),"fresh",0,
            KAIYoloXProductiveRetentionGate.Partition.TRAIN,true));
        rejects(()->KAIYoloXProductiveRetentionGate.evaluate(s.snapshot(),candidate,PRIOR,NEXT,
          KAIYoloXProductiveGraphOptimizerSelfTest.training(),wrongSplit,
          KAIYoloXProductiveRetentionGate.Limits.conservative(),KAIYoloXProductiveGraphOptimizerSelfTest.squared()));
        var leak=new ArrayList<>(KAIYoloXProductiveGraphOptimizerSelfTest.examples(KAIYoloXProductiveRetentionGate.Partition.VALIDATION));
        leak.set(0,new KAIYoloXProductiveRetentionGate.Example("leak",KAIYoloXProductiveGraphOptimizerSelfTest.sha("leak"),"train-session1",0,
            KAIYoloXProductiveRetentionGate.Partition.VALIDATION,true));
        rejects(()->KAIYoloXProductiveRetentionGate.evaluate(s.snapshot(),candidate,PRIOR,NEXT,
          KAIYoloXProductiveGraphOptimizerSelfTest.training(),leak,
          KAIYoloXProductiveRetentionGate.Limits.conservative(),KAIYoloXProductiveGraphOptimizerSelfTest.squared()));
        var unapproved=new ArrayList<>(KAIYoloXProductiveGraphOptimizerSelfTest.examples(KAIYoloXProductiveRetentionGate.Partition.VALIDATION));
        var orig=unapproved.get(1);
        unapproved.set(1,new KAIYoloXProductiveRetentionGate.Example(orig.imageId(),orig.sha256(),orig.captureGroup(),0,
            KAIYoloXProductiveRetentionGate.Partition.VALIDATION,false));
        rejects(()->KAIYoloXProductiveRetentionGate.evaluate(s.snapshot(),candidate,PRIOR,NEXT,
          KAIYoloXProductiveGraphOptimizerSelfTest.training(),unapproved,
          KAIYoloXProductiveRetentionGate.Limits.conservative(),KAIYoloXProductiveGraphOptimizerSelfTest.squared()));
        var lowSupport=List.of(KAIYoloXProductiveGraphOptimizerSelfTest.examples(KAIYoloXProductiveRetentionGate.Partition.VALIDATION).get(0),
          KAIYoloXProductiveGraphOptimizerSelfTest.examples(KAIYoloXProductiveRetentionGate.Partition.VALIDATION).get(2));
        var notReady=KAIYoloXProductiveRetentionGate.evaluate(s.snapshot(),candidate,PRIOR,NEXT,
          KAIYoloXProductiveGraphOptimizerSelfTest.training(),lowSupport,
          KAIYoloXProductiveRetentionGate.Limits.conservative(),KAIYoloXProductiveGraphOptimizerSelfTest.squared());
        ok(!notReady.accepted());ok(notReady.reasons().stream().anyMatch(x->x.startsWith("INSUFFICIENT_VALIDATION")));
        rejects(()->s.commit(candidate,notReady));
        rejects(()->KAIYoloXProductiveRetentionGate.evaluate(s.snapshot(),candidate,Map.of(0,"truck"),NEXT,
          KAIYoloXProductiveGraphOptimizerSelfTest.training(),
          KAIYoloXProductiveGraphOptimizerSelfTest.examples(KAIYoloXProductiveRetentionGate.Partition.VALIDATION),
          KAIYoloXProductiveRetentionGate.Limits.conservative(),KAIYoloXProductiveGraphOptimizerSelfTest.squared()));
        rejects(()->KAIYoloXProductiveRetentionGate.classMapDigest(Map.of(1,"bottle")));
        ok(KAIYoloXProductiveRetentionGate.classMapDigest(NEXT).equals(s.snapshot().classMapSha256()));
        // Proof of FAIL-CLOSED protected old-class regression even if new class improves.
        var slow=KAIYoloXProductiveGraphOptimizerSelfTest.session();
        var extreme=slow.propose(KAIYoloXProductiveGraphOptimizerSelfTest.backward(slow,-1),
          new KAIYoloXTrainableConvolution.Hyper(.5,.9,.999,1e-8,0,1));
        var forgetting=assess(slow,extreme);
        ok(!forgetting.accepted());ok(forgetting.reasons().stream().anyMatch(x->x.contains("FORGETTING_PROTECTED_CLASS")));
        rejects(()->slow.commit(extreme,forgetting));
        ok(slow.snapshot().revision()==0);
        System.out.println("KAIYoloXProductiveRetentionGate PASS checks="+checks);
    }
}
