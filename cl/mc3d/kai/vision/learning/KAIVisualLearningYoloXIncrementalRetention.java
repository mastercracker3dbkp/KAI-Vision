package cl.mc3d.kai.vision.learning;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

/**
 * Iteration 15/18: fail-closed incremental REFERENCE-head training with protected
 * historic categories. Uses frozen ONNX features from iteration 14, approved
 * Marqo annotations and old-class replay. Every historic class gets its own
 * independent holdout regression gate; failed experiments select the original
 * reference weights, never a partially updated candidate.
 *
 * This is NOT YOLOX-S backbone/neck training, an ONNX weights exporter, or a
 * production deployment mechanism. All calculations run in pure Java/CPU and
 * leave the production CUDA/CPU inference and catalog completely untouched.
 */
public final class KAIVisualLearningYoloXIncrementalRetention {
    public static final String FORMAT = "KAI-YOLOX-MARQO-INCREMENTAL-RETENTION-REFERENCE-1";
    private KAIVisualLearningYoloXIncrementalRetention() {}

    public enum Verdict { ACCEPTED_REFERENCE, REJECTED_RETENTION, REJECTED_NEW_CLASS, REJECTED_BACKGROUND }

    public record Binding(String datasetSha256, String classMapSha256,
                          String frozenGraphSha256, String intermediateName) {
        public Binding {
            for(String value:List.of(datasetSha256,classMapSha256,frozenGraphSha256))
                if(value==null || !value.matches("[0-9a-f]{64}"))
                    throw new IllegalArgumentException("Unsigned incremental model binding");
            if(intermediateName==null || intermediateName.isBlank() || intermediateName.length()>512)
                throw new IllegalArgumentException("Invalid frozen graph tensor name");
        }
    }

    public record Policy(Set<Integer> protectedChannels, Set<Integer> newChannels,
                         int epochs, int maximumSteps,
                         double maxOldRelativeLossIncrease, double maxOldAbsoluteLossIncrease,
                         double maxNegativeLossIncrease, double minimumNewLossImprovement) {
        public Policy {
            protectedChannels=Set.copyOf(Objects.requireNonNull(protectedChannels));
            newChannels=Set.copyOf(Objects.requireNonNull(newChannels));
            if(protectedChannels.isEmpty() || newChannels.isEmpty() ||
               !Collections.disjoint(protectedChannels,newChannels) ||
               protectedChannels.stream().anyMatch(c->c==null || c<0) ||
               newChannels.stream().anyMatch(c->c==null || c<0) ||
               epochs<1 || epochs>32 || maximumSteps<1 || maximumSteps>2048 ||
               !Double.isFinite(maxOldRelativeLossIncrease) || maxOldRelativeLossIncrease<0 ||
               maxOldRelativeLossIncrease>1 ||
               !Double.isFinite(maxOldAbsoluteLossIncrease) || maxOldAbsoluteLossIncrease<0 ||
               maxOldAbsoluteLossIncrease>10 ||
               !Double.isFinite(maxNegativeLossIncrease) || maxNegativeLossIncrease<0 ||
               maxNegativeLossIncrease>10 ||
               !Double.isFinite(minimumNewLossImprovement) || minimumNewLossImprovement<0 ||
               minimumNewLossImprovement>10)
                throw new IllegalArgumentException("Unsafe incremental retention policy");
        }
        public static Policy conservative(Set<Integer> old,Set<Integer> novel) {
            return new Policy(old,novel,2,256,0.05,0.02,0.05,0.0);
        }
    }

    public record ClassLoss(int channel,int heldOutPositiveBoxes,double before,double after,
                            double permittedIncrease,boolean protectedCategory,boolean passed) {}

    public record Outcome(Verdict verdict, List<ClassLoss> byClass,
                          double negativeLossBefore, double negativeLossAfter,
                          int optimizationSteps, String oldReferenceSha256,
                          String trainedCandidateSha256, Binding binding,
                          KAIYoloXHeadTrainingCore.Parameters selectedReferenceParameters) {
        public Outcome {
            byClass=List.copyOf(byClass);
            Objects.requireNonNull(selectedReferenceParameters);
            Objects.requireNonNull(binding);
        }
        public boolean mayUseReferenceCandidate(){return verdict==Verdict.ACCEPTED_REFERENCE;}
        /** A controlled audit, no labels, filenames or raw images in the report. */
        public String auditTsv() {
            StringBuilder b=new StringBuilder(FORMAT).append('\n');
            b.append("VERDICT\t").append(verdict).append('\n');
            b.append("DATASET\t").append(binding.datasetSha256()).append('\n');
            b.append("CLASSES\t").append(binding.classMapSha256()).append('\n');
            b.append("FROZEN_GRAPH\t").append(binding.frozenGraphSha256()).append('\n');
            b.append("TAP\t").append(binding.intermediateName()).append('\n');
            b.append("STEPS\t").append(optimizationSteps).append('\n');
            b.append("ORIGINAL_REFERENCE\t").append(oldReferenceSha256).append('\n');
            b.append("EXPERIMENTAL_CANDIDATE\t").append(trainedCandidateSha256).append('\n');
            b.append("NEGATIVE\t").append(negativeLossBefore).append('\t').append(negativeLossAfter).append('\n');
            for(ClassLoss m:byClass)b.append("CHANNEL\t").append(m.channel()).append('\t')
                    .append(m.heldOutPositiveBoxes()).append('\t').append(m.before()).append('\t')
                    .append(m.after()).append('\t').append(m.permittedIncrease()).append('\t')
                    .append(m.protectedCategory()).append('\t').append(m.passed()).append('\n');
            return b.toString();
        }
    }

    public static Binding bindingOf(KAIVisualLearningYoloXFrozenFeatureTrainer frozen) {
        Objects.requireNonNull(frozen);
        return new Binding(frozen.datasetFingerprint(),frozen.classMapFingerprint(),
                           frozen.frozenModelFingerprint(),frozen.intermediateName());
    }

    public static Outcome attempt(KAIVisualLearningYoloXTensorAdapter approved,
            KAIVisualLearningYoloXFrozenFeatureTrainer frozen,
            KAIYoloXHeadTrainingCore.Parameters original,
            Binding originalBinding, Policy policy,
            KAIYoloXHeadTrainingCore.Hyper hyper) {
        Objects.requireNonNull(approved);Objects.requireNonNull(frozen);
        Objects.requireNonNull(original);Objects.requireNonNull(originalBinding);
        Objects.requireNonNull(policy);Objects.requireNonNull(hyper);
        Binding current=bindingOf(frozen);
        if(!originalBinding.equals(current) ||
           !originalBinding.datasetSha256().equals(approved.bundleSha256()) ||
           !originalBinding.classMapSha256().equals(approved.classMapSha256()) ||
           original.features()!=frozen.featureWidth() || original.classes()!=approved.classCount())
            throw new IllegalArgumentException("Baseline/dataset/frozen-graph fingerprint mismatch");
        Set<Integer> all=new TreeSet<>();all.addAll(policy.protectedChannels());all.addAll(policy.newChannels());
        if(all.size()!=approved.classCount() || all.stream().anyMatch(c->c>=approved.classCount()))
            throw new IllegalArgumentException("Not every class channel is explicitly protected or new");

        // Explicit fail-closed memory budget. Actual ONNX maps can have very wide
        // channels: never build unbounded all-image feature caches in the agent.
        var trainIds=approved.ids(KAIVisualLearningYoloXTensorAdapter.Partition.TRAIN);
        var validationIds=approved.ids(KAIVisualLearningYoloXTensorAdapter.Partition.VALIDATION);
        if(trainIds.size()>24 || validationIds.size()>24)
            throw new IllegalArgumentException("Incremental reference batch exceeds bounded materialization budget");
        var probe=frozen.examples(approved.trainTensor(trainIds.get(0)));
        if((long)(trainIds.size()+validationIds.size())*probe.size()*frozen.featureWidth()>4_000_000)
            throw new IllegalArgumentException("Frozen feature cache would exceed safe cell/channel budget");
        Map<Integer,List<String>> oldTrain=classSamples(approved,policy.protectedChannels(),true);
        Map<Integer,List<String>> newTrain=classSamples(approved,policy.newChannels(),true);
        Map<Integer,List<String>> holdout=classSamples(approved,all,false);
        Map<String,List<KAIYoloXHeadTrainingCore.Example>> cachedTrain=new HashMap<>();
        for(String id:trainIds)
            cachedTrain.put(id,frozen.examples(approved.trainTensor(id)));
        Map<String,List<KAIYoloXHeadTrainingCore.Example>> cachedHoldout=new HashMap<>();
        for(String id:validationIds)
            cachedHoldout.put(id,frozen.examples(approved.validationTensor(id)));
        List<Integer> prior=new ArrayList<>(policy.protectedChannels());Collections.sort(prior);
        List<Integer> novel=new ArrayList<>(policy.newChannels());Collections.sort(novel);
        List<String> newIds=new ArrayList<>(new LinkedHashSet<>(novel.stream()
                .flatMap(c->newTrain.get(c).stream()).sorted().toList()));
        int stepsRequested=Math.multiplyExact(Math.multiplyExact(newIds.size(),prior.size()),policy.epochs());
        if(stepsRequested>policy.maximumSteps())
            throw new IllegalArgumentException("Replay would exceed bounded optimization budget");

        KAIYoloXHeadTrainingCore.Parameters candidate=original;
        KAIYoloXHeadTrainingCore.Optimizer optimizer=new KAIYoloXHeadTrainingCore.Optimizer(original);
        int steps=0;
        // One new image plus one historic exemplar per old class, for each epoch.
        // This is explicit REHEARSAL, not replay of unreviewed Marqo proposals.
        for(int epoch=0;epoch<policy.epochs();epoch++)for(String novelId:newIds)
            for(int protectedChannel:prior) {
                List<String> replay=oldTrain.get(protectedChannel);
                int index=(epoch*newIds.size()+newIds.indexOf(novelId))%replay.size();
                String oldId=replay.get(index);
                List<KAIYoloXHeadTrainingCore.Example> batch=new ArrayList<>(cachedTrain.get(novelId));
                // A multiclasse scene may itself contain both old and new
                // categories. Never duplicate that image in the same step.
                if(!oldId.equals(novelId))batch.addAll(cachedTrain.get(oldId));
                else if(batch.stream().noneMatch(e->e.classIndex()==protectedChannel))
                    throw new IllegalArgumentException("Replay image lacks the protected category");
                var update=KAIYoloXHeadTrainingCore.trainBatch(candidate,optimizer,batch,hyper);
                candidate=update.parameters();steps++;
            }

        List<ClassLoss> metrics=new ArrayList<>();
        boolean retained=true,gained=true;
        for(int channel:all) {
            List<KAIYoloXHeadTrainingCore.Example> positive=new ArrayList<>();
            for(String id:holdout.get(channel))for(var e:cachedHoldout.get(id))
                if(e.classIndex()==channel)positive.add(e);
            if(positive.isEmpty())throw new IllegalStateException("No class-specific holdout positives");
            double before=KAIYoloXHeadTrainingCore.evaluate(original,positive,hyper).total();
            double after=KAIYoloXHeadTrainingCore.evaluate(candidate,positive,hyper).total();
            boolean isOld=policy.protectedChannels().contains(channel);
            double slack=isOld?Math.max(policy.maxOldAbsoluteLossIncrease(),
                 before*policy.maxOldRelativeLossIncrease()):0;
            boolean pass=isOld?after<=before+slack:after<=before-policy.minimumNewLossImprovement();
            if(isOld)retained&=pass;else gained&=pass;
            metrics.add(new ClassLoss(channel,positive.size(),before,after,slack,isOld,pass));
        }
        metrics.sort(java.util.Comparator.comparingInt(ClassLoss::channel));
        List<KAIYoloXHeadTrainingCore.Example> negative=new ArrayList<>();
        for(var list:cachedHoldout.values())for(var e:list)if(e.classIndex()<0)negative.add(e);
        if(negative.isEmpty())throw new IllegalStateException("No holdout background for false-positive gate");
        double oldBg=KAIYoloXHeadTrainingCore.evaluate(original,negative,hyper).total();
        double newBg=KAIYoloXHeadTrainingCore.evaluate(candidate,negative,hyper).total();
        boolean background=newBg<=oldBg+policy.maxNegativeLossIncrease();
        Verdict verdict=!retained?Verdict.REJECTED_RETENTION:
                !background?Verdict.REJECTED_BACKGROUND:
                !gained?Verdict.REJECTED_NEW_CLASS:Verdict.ACCEPTED_REFERENCE;
        return new Outcome(verdict,metrics,oldBg,newBg,steps,shaParameters(original),
                shaParameters(candidate),current,
                verdict==Verdict.ACCEPTED_REFERENCE?candidate:original);
    }

    private static Map<Integer,List<String>> classSamples(KAIVisualLearningYoloXTensorAdapter approved,
            Set<Integer> channels, boolean train) {
        Map<Integer,List<String>> result=new LinkedHashMap<>();
        for(int channel:new TreeSet<>(channels))result.put(channel,new ArrayList<>());
        var part=train?KAIVisualLearningYoloXTensorAdapter.Partition.TRAIN:
                      KAIVisualLearningYoloXTensorAdapter.Partition.VALIDATION;
        for(String id:approved.ids(part)) {
            var tensor=train?approved.trainTensor(id):approved.validationTensor(id);
            for(int cls:result.keySet())if(tensor.targets().stream().anyMatch(t->t.classChannel()==cls))
                result.get(cls).add(id);
        }
        for(var entry:result.entrySet()){
            if(entry.getValue().isEmpty())
                throw new IllegalArgumentException("Missing approved independent "+part+" examples for class "+entry.getKey());
            Collections.sort(entry.getValue());
        }
        return result;
    }

    private static String shaParameters(KAIYoloXHeadTrainingCore.Parameters p) {
        try {
            MessageDigest digest=MessageDigest.getInstance("SHA-256");
            ByteBuffer buffer=ByteBuffer.allocate(8);
            for(double v:p.copyValues()){
                buffer.clear();buffer.putLong(Double.doubleToLongBits(v));digest.update(buffer.array());
            }
            return HexFormat.of().formatHex(digest.digest());
        }catch(NoSuchAlgorithmException e){throw new IllegalStateException(e);}
    }
}
