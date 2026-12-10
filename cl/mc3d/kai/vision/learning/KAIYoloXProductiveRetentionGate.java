package cl.mc3d.kai.vision.learning;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeMap;

/**
 * Iteration 10: comparison of identical, immutable VALIDATION photos for an old
 * graph state and a proposed incrementally learned state. Require approved
 * labels, append-only class map and independent acquisition groups.
 * This protects only the Java experimental graph path, never production ONNX.
 */
public final class KAIYoloXProductiveRetentionGate {
    private KAIYoloXProductiveRetentionGate() {}
    public enum Partition {TRAIN, VALIDATION, TEST}
    public record Example(String imageId,String sha256,String captureGroup,int classIndex,
                          Partition partition,boolean humanApproved){
        public Example {
            if(imageId==null||imageId.isBlank()||captureGroup==null||captureGroup.isBlank()||
               !isSha(sha256)||classIndex<0||partition==null)
                throw new IllegalArgumentException("Invalid replay/validation sample");
        }
    }
    public record Limits(int minimumValidationPerProtectedClass,int minimumIndependentGroups,
                         double maxProtectedRelativeIncrease,double maxProtectedAbsoluteIncrease,
                         double requiredNewClassRelativeImprovement) {
        public Limits {
            if(minimumValidationPerProtectedClass<2||minimumIndependentGroups<2||
                !Double.isFinite(maxProtectedRelativeIncrease)||maxProtectedRelativeIncrease<0||maxProtectedRelativeIncrease>1||
                !Double.isFinite(maxProtectedAbsoluteIncrease)||maxProtectedAbsoluteIncrease<0||maxProtectedAbsoluteIncrease>10||
                !Double.isFinite(requiredNewClassRelativeImprovement)||requiredNewClassRelativeImprovement<0||
                requiredNewClassRelativeImprovement>1)throw new IllegalArgumentException("Invalid retention limits");
        }
        public static Limits conservative(){return new Limits(2,2,0.10,0.05,0.01);}
    }
    /** The function MUST evaluate prediction loss without learning, with identical examples for both states. */
    @FunctionalInterface public interface Evaluation {double loss(KAIYoloXProductiveGraphOptimizer.State state,Example example);}
    public record ClassScore(int classIndex,String name,int samples,int independentGroups,
                             double baselineMean,double candidateMean,boolean protectedClass,boolean passes){}
    public static final class Verdict {
        private final boolean accepted;
        private final String oldDigest,newDigest;
        private final Map<Integer,ClassScore> perClass;
        private final List<String> reasons;
        private Verdict(boolean accepted,String oldDigest,String newDigest,
                        Map<Integer,ClassScore> perClass,List<String> reasons){
            this.accepted=accepted;this.oldDigest=oldDigest;this.newDigest=newDigest;
            this.perClass=Collections.unmodifiableMap(new TreeMap<>(perClass));this.reasons=List.copyOf(reasons);
        }
        public boolean accepted(){return accepted;}
        public String oldDigest(){return oldDigest;}
        public String newDigest(){return newDigest;}
        public Map<Integer,ClassScore> perClass(){return perClass;}
        public List<String> reasons(){return reasons;}
    }
    public static String classMapDigest(Map<Integer,String> map){
        if(map==null||map.isEmpty()||map.size()>1024)throw new IllegalArgumentException("Invalid class map");
        try {
            MessageDigest md=MessageDigest.getInstance("SHA-256");
            int expected=0;
            for(var e:new TreeMap<>(map).entrySet()){
                if(e.getKey()!=expected++||e.getValue()==null||e.getValue().isBlank())
                    throw new IllegalArgumentException("Class IDs must be continuous from zero");
                md.update((e.getKey()+"\t"+e.getValue()+"\n").getBytes(StandardCharsets.UTF_8));
            }
            return java.util.HexFormat.of().formatHex(md.digest());
        }catch(NoSuchAlgorithmException e){throw new IllegalStateException(e);}
    }
    /** Strict append-only map. Never recode historical indices to fit new SKUs. */
    public static Verdict evaluate(KAIYoloXProductiveGraphOptimizer.State baseline,
                                   KAIYoloXProductiveGraphOptimizer.Candidate candidate,
                                   Map<Integer,String> priorCategories,Map<Integer,String> currentCategories,
                                   List<Example> training,List<Example> validation,
                                   Limits limits,Evaluation evaluator){
        Objects.requireNonNull(baseline);Objects.requireNonNull(candidate);
        Objects.requireNonNull(priorCategories);Objects.requireNonNull(currentCategories);
        Objects.requireNonNull(training);Objects.requireNonNull(validation);
        Objects.requireNonNull(limits);Objects.requireNonNull(evaluator);
        if(priorCategories.isEmpty()||priorCategories.size()>=currentCategories.size()||
                baseline.layers().size()>512||!candidate.baseDigest().equals(baseline.digest())||
                candidate.baseRevision()!=baseline.revision()||
                !baseline.onnxSha256().equals(candidate.state().onnxSha256())||
                !baseline.classMapSha256().equals(candidate.state().classMapSha256())||
                !candidate.state().classMapSha256().equals(classMapDigest(currentCategories))||
                !baseline.layers().keySet().equals(candidate.state().layers().keySet()))
            throw new IllegalArgumentException("Candidate, prior map, or source evidence inconsistent");
        for(var e:priorCategories.entrySet())if(!Objects.equals(currentCategories.get(e.getKey()),e.getValue()))
            throw new IllegalArgumentException("Historical class ID changed");
        if(training.isEmpty()||validation.isEmpty()||training.size()>100_000||validation.size()>10_000)
            throw new IllegalArgumentException("Missing/oversized train or validation group");
        Set<String> trainedImages=new HashSet<>(),trainedGroups=new HashSet<>(),seen=new HashSet<>(),valGroups=new HashSet<>();
        for(var t:training){
            validateExample(t,currentCategories);
            if(t.partition()!=Partition.TRAIN||!t.humanApproved()||!trainedImages.add(t.sha256()))
                throw new IllegalArgumentException("Unapproved or duplicate training sample");
            trainedGroups.add(t.captureGroup());
        }
        Map<Integer,List<Example>> grouped=new TreeMap<>();
        for(var v:validation){
            validateExample(v,currentCategories);
            if(v.partition()!=Partition.VALIDATION||!v.humanApproved()||!seen.add(v.sha256())||
                    trainedImages.contains(v.sha256())||trainedGroups.contains(v.captureGroup()))
                throw new IllegalArgumentException("Validation leak, duplicate, or unapproved sample");
            grouped.computeIfAbsent(v.classIndex(),k->new ArrayList<>()).add(v);
        }
        List<String> reasons=new ArrayList<>();Map<Integer,ClassScore> scores=new TreeMap<>();
        for(var cat:currentCategories.entrySet()){
            boolean historical=priorCategories.containsKey(cat.getKey());
            List<Example> examples=grouped.getOrDefault(cat.getKey(),List.of());
            Set<String> groups=new HashSet<>();for(var e:examples)groups.add(e.captureGroup());
            if(examples.size()<limits.minimumValidationPerProtectedClass()||groups.size()<limits.minimumIndependentGroups()){
                reasons.add("INSUFFICIENT_VALIDATION: class="+cat.getKey());
                scores.put(cat.getKey(),new ClassScore(cat.getKey(),cat.getValue(),examples.size(),groups.size(),
                        Double.NaN,Double.NaN,historical,false));
                continue;
            }
            double old=0,now=0;
            for(var example:examples){
                double a=evaluator.loss(baseline,example),b=evaluator.loss(candidate.state(),example);
                if(!Double.isFinite(a)||!Double.isFinite(b)||a<0||b<0||a>1e6||b>1e6)
                    throw new IllegalArgumentException("Invalid validation loss");
                old+=a;now+=b;
            }
            old/=examples.size();now/=examples.size();
            boolean pass=historical?
                    (now<=old+limits.maxProtectedAbsoluteIncrease()&&
                     now<=old+Math.max(old,0.5)*limits.maxProtectedRelativeIncrease()+1e-9):
                    (old>1e-12&&now<=old*(1-limits.requiredNewClassRelativeImprovement())+1e-9);
            if(!pass)reasons.add((historical?"FORGETTING_PROTECTED_CLASS":"NEW_CLASS_NOT_IMPROVED")+": class="+cat.getKey());
            scores.put(cat.getKey(),new ClassScore(cat.getKey(),cat.getValue(),examples.size(),groups.size(),old,now,historical,pass));
        }
        return new Verdict(reasons.isEmpty(),baseline.digest(),candidate.state().digest(),scores,reasons);
    }
    private static void validateExample(Example e,Map<Integer,String> categories){
        if(e==null||!categories.containsKey(e.classIndex()))throw new IllegalArgumentException("Unknown class in example");
    }
    private static boolean isSha(String a){return a!=null&&a.matches("[0-9a-f]{64}");}
}
