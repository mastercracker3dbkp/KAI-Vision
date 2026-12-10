package cl.mc3d.kai.vision.learning;

import java.util.*;

/** Synthetic metrics only: asserts production rejection even if fake metrics look excellent. */
public final class KAIYoloXProductionReleaseGateSelfTest {
    private static int checks;
    private static void ok(boolean b){checks++;if(!b)throw new AssertionError("certification check "+checks);}
    private static void blocked(KAIYoloXRealImageEvaluation.Report r){
        var a=KAIYoloXProductionReleaseGate.review(r,Set.of(0),Set.of(1),
                KAIYoloXProductionReleaseGate.Limits.conservative());
        ok(a.state()==KAIYoloXProductionReleaseGate.State.BLOCKED);
        ok(!a.numericalGatePassed());ok(!a.deploymentAuthorized());
        ok(a.blockers().contains("FULL_YOLOX_TRAINING_AND_CLASS_HEAD_BINDING_UNCERTIFIED"));
        ok(a.blockers().contains("HUMAN_APPROVAL_OF_REAL_MODEL_REQUIRED"));
    }
    public static void main(String[]args){
        var c0=new KAIYoloXRealImageEvaluation.ClassMetrics(0,"vehicle",4,2,4,0,0,1,1,1);
        var c1=new KAIYoloXRealImageEvaluation.ClassMetrics(1,"bottle",4,2,4,0,0,1,1,1);
        var baseline=new KAIYoloXRealImageEvaluation.Summary(4,1,10,20,Map.of(0,c0,1,c1));
        var candidate=new KAIYoloXRealImageEvaluation.Summary(4,1,11,21,Map.of(0,c0,1,c1));
        var empty=new KAIYoloXRealImageEvaluation.Summary(0,0,0,0,Map.of(0,c0,1,c1));
        var fake=new KAIYoloXRealImageEvaluation.Report("dataset","base","new",
            KAIYoloXRealImageEvaluation.Origin.SYNTHETIC_TEST_ONLY,baseline,candidate,baseline,candidate,List.of());
        blocked(fake);
        ok(KAIYoloXProductionReleaseGate.review(fake,Set.of(0),Set.of(1),
            KAIYoloXProductionReleaseGate.Limits.conservative()).blockers().contains("NOT_ACTUAL_KAI_ONNX_INFERENCE"));
        var noTest=new KAIYoloXRealImageEvaluation.Report("dataset","base","new",
            KAIYoloXRealImageEvaluation.Origin.KAI_NATIVE_ONNX,baseline,candidate,empty,empty,List.of());
        blocked(noTest);
        ok(KAIYoloXProductionReleaseGate.review(noTest,Set.of(0),Set.of(1),
            KAIYoloXProductionReleaseGate.Limits.conservative()).blockers().contains("INDEPENDENT_TEST_HOLDOUT_REQUIRED"));
        boolean threw=false;try{KAIYoloXProductionReleaseGate.review(fake,Set.of(0),Set.of(0),
            KAIYoloXProductionReleaseGate.Limits.conservative());}catch(IllegalArgumentException e){threw=true;}
        ok(threw);
        var worse=new KAIYoloXRealImageEvaluation.ClassMetrics(0,"vehicle",4,2,0,4,4,0,0,0);
        var regression=new KAIYoloXRealImageEvaluation.Report("dataset","base","new",
            KAIYoloXRealImageEvaluation.Origin.KAI_NATIVE_ONNX,baseline,candidate,baseline,
            new KAIYoloXRealImageEvaluation.Summary(4,0.5,12,35,Map.of(0,worse,1,c1)),List.of());
        var verdict=KAIYoloXProductionReleaseGate.review(regression,Set.of(0),Set.of(1),
            KAIYoloXProductionReleaseGate.Limits.conservative());
        ok(verdict.blockers().contains("PROTECTED_CLASS_MAP50_REGRESSION=0"));
        ok(verdict.blockers().contains("P95_INFERENCE_LATENCY_REGRESSION"));
        System.out.println("KAI-YOLOX-PRODUCTION-RELEASE RESULT=PASS checks="+checks);
    }
}
