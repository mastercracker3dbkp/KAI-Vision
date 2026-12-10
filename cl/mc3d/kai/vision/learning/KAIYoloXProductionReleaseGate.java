package cl.mc3d.kai.vision.learning;

import java.nio.file.Path;
import java.util.*;

/** Iteration 16. Fail-closed production release audit, independent of training.
 * No method here activates, overwrites, or labels an ONNX as certified.
 */
public final class KAIYoloXProductionReleaseGate {
    private KAIYoloXProductionReleaseGate() {}
    public record Limits(int minIndependentGroups,int minBoxesPerClass,double minNewClassAp50,
                         double maxProtectedAp50Drop,double maxP95LatencyMultiplier) {
        public Limits {
            if(minIndependentGroups<2 || minBoxesPerClass<2 ||
               !Double.isFinite(minNewClassAp50)||minNewClassAp50<0||minNewClassAp50>1||
               !Double.isFinite(maxProtectedAp50Drop)||maxProtectedAp50Drop<0||maxProtectedAp50Drop>1||
               !Double.isFinite(maxP95LatencyMultiplier)||maxP95LatencyMultiplier<1||maxP95LatencyMultiplier>10)
                throw new IllegalArgumentException("Invalid release limits");
        }
        public static Limits conservative(){return new Limits(2,2,0.50,0.02,1.25);}
    }
    public enum State {BLOCKED, METRICS_PASS_AWAITING_REAL_TRAINING_CERTIFICATION}
    public record Audit(State state,boolean numericalGatePassed,boolean deploymentAuthorized,
                        String sourceSha256,String candidateSha256,List<String> blockers) {
        public Audit {blockers=List.copyOf(blockers);}
    }
    /** Protected IDs are explicit, never inferred from COCO or product names. */
    public static Audit review(KAIYoloXRealImageEvaluation.Report r,
                               Set<Integer> protectedClasses,Set<Integer> newClasses,Limits limits) {
        Objects.requireNonNull(r);Objects.requireNonNull(limits);
        if(protectedClasses==null||newClasses==null||protectedClasses.isEmpty()||newClasses.isEmpty()||
           !Collections.disjoint(protectedClasses,newClasses))
            throw new IllegalArgumentException("Explicit disjoint old/new class map required");
        List<String> blockers=new ArrayList<>(r.blockers());
        if(r.origin()!=KAIYoloXRealImageEvaluation.Origin.KAI_NATIVE_ONNX)
            blockers.add("NOT_ACTUAL_KAI_ONNX_INFERENCE");
        if(!r.hasIndependentTest())blockers.add("INDEPENDENT_TEST_HOLDOUT_REQUIRED");
        var before=r.baselineTest();var after=r.candidateTest();
        if(!before.perClass().keySet().equals(after.perClass().keySet()))blockers.add("CLASS_MAPPING_CHANGED");
        Set<Integer> known=before.perClass().keySet();
        if(!known.containsAll(protectedClasses)||!known.containsAll(newClasses))blockers.add("UNKNOWN_PROTECTED_OR_NEW_CLASS_ID");
        for(int id:new TreeSet<>(known)){
            if(!protectedClasses.contains(id)&&!newClasses.contains(id))blockers.add("UNCLASSIFIED_PRODUCTION_CATEGORY="+id);
        }
        for(int cls:protectedClasses){
            var old=before.perClass().get(cls);var now=after.perClass().get(cls);
            if(old==null||now==null)continue;
            if(old.groundTruth()<limits.minBoxesPerClass()||old.independentGroups()<limits.minIndependentGroups())
                blockers.add("INSUFFICIENT_PROTECTED_REAL_TEST="+cls);
            else if(now.ap50()+limits.maxProtectedAp50Drop()<old.ap50())
                blockers.add("PROTECTED_CLASS_MAP50_REGRESSION="+cls);
        }
        for(int cls:newClasses){
            var now=after.perClass().get(cls);
            if(now==null)continue;
            if(now.groundTruth()<limits.minBoxesPerClass()||now.independentGroups()<limits.minIndependentGroups())
                blockers.add("INSUFFICIENT_NEW_CLASS_REAL_TEST="+cls);
            else if(now.ap50()<limits.minNewClassAp50())
                blockers.add("NEW_CLASS_AP50_TOO_LOW="+cls);
        }
        if(before.images()>0 && after.images()>0 && before.p95Ms()>0 &&
           after.p95Ms()>before.p95Ms()*limits.maxP95LatencyMultiplier())
            blockers.add("P95_INFERENCE_LATENCY_REGRESSION");
        // A feature-complete training run, a class-head bind and a signed real-world
        // release are not available yet; do not create a bypass from test scores.
        blockers.add("FULL_YOLOX_TRAINING_AND_CLASS_HEAD_BINDING_UNCERTIFIED");
        blockers.add("HUMAN_APPROVAL_OF_REAL_MODEL_REQUIRED");
        return new Audit(State.BLOCKED,false,false,r.baselineSha256(),r.candidateSha256(),
                new ArrayList<>(new LinkedHashSet<>(blockers)));
    }
    public static String auditNative(Path bundle,Path baseline,Path candidate) throws Exception {
        var r=KAIYoloXRealImageEvaluation.evaluateNative(bundle,baseline,candidate);
        StringBuilder b=new StringBuilder("YOLOX/MARQO · EVALUACION REAL POR KAI NATIVE ONNX\n");
        b.append("Baseline SHA-256: ").append(r.baselineSha256()).append('\n');
        b.append("Candidate SHA-256: ").append(r.candidateSha256()).append('\n');
        print(b,"VALIDATION",r.baselineValidation(),r.candidateValidation());
        print(b,"TEST",r.baselineTest(),r.candidateTest());
        b.append("\nBLOQUEOS DE CERTIFICACION/PUBLICACION\n");
        for(String s:r.blockers())b.append(" - ").append(s).append('\n');
        b.append("PUBLICACION AUTOMATICA: DESHABILITADA. Entrenamiento ONNX completo NO certificado.\n");
        return b.toString();
    }
    private static void print(StringBuilder b,String label,KAIYoloXRealImageEvaluation.Summary old,
                              KAIYoloXRealImageEvaluation.Summary now) {
        b.append('\n').append(label).append(" imagenes=").append(old.images())
         .append(" mAP50_antes=").append(String.format(Locale.ROOT,"%.5f",old.map50()))
         .append(" mAP50_despues=").append(String.format(Locale.ROOT,"%.5f",now.map50()))
         .append(" p95ms_antes=").append(String.format(Locale.ROOT,"%.2f",old.p95Ms()))
         .append(" p95ms_despues=").append(String.format(Locale.ROOT,"%.2f",now.p95Ms())).append('\n');
        for(var cls:now.perClass().values()){
            var earlier=old.perClass().get(cls.classIndex());
            b.append(" clase ").append(cls.classIndex()).append(" [").append(cls.label())
             .append("] objetos=").append(cls.groundTruth()).append(" grupos=").append(cls.independentGroups())
             .append(" AP50 antes=").append(String.format(Locale.ROOT,"%.4f",earlier.ap50()))
             .append(" despues=").append(String.format(Locale.ROOT,"%.4f",cls.ap50()))
             .append(" FN=").append(cls.falseNegative()).append(" FP=").append(cls.falsePositive()).append('\n');
        }
    }
}
