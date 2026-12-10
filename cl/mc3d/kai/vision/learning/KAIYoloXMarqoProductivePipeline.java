package cl.mc3d.kai.vision.learning;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;

/**
 * Productive YOLOX/Marqo iteration 13: read-only handoff from reviewed Marqo
 * annotations to a pinned ONNX graph. Explicitly NOT a full-network trainer.
 * No unreviewed Marqo nearest-neighbour result can become a ground-truth label.
 */
public final class KAIYoloXMarqoProductivePipeline {
    private KAIYoloXMarqoProductivePipeline() {}
    public enum Stage { DATA_INCOMPLETE, DATA_READY_GRAPH_TRAINING_BLOCKED }
    public record Plan(String bundleSha256,String classMapSha256,String retentionClassMapSha256,long sourceRevision,
            String onnxSha256,int classes,int trainImages,int validationImages,int testImages,
            int trainBoxes,int validationBoxes,int trainableConvolutions,
            List<String> blockers,Stage stage) {
        public Plan { blockers=List.copyOf(blockers); }
        public boolean canTrainFullGraph(){return false;}
        public boolean canPublishProduction(){return false;}
    }

    /** Loads a verified human-reviewed supervision bundle; does not modify source or dataset. */
    public static Plan inspect(Path approvedBundle,Path sourceOnnx) throws IOException {
        var adapter=KAIVisualLearningYoloXTensorAdapter.open(approvedBundle,
                KAIVisualLearningYoloXTensorAdapter.Options.standard());
        var graph=KAIYoloXProductionGraphAudit.inspect(sourceOnnx);
        var frozen=KAIYoloXFrozenDatasetReader.open(approvedBundle.resolve("yolox"));
        Map<Integer,String> labels=new TreeMap<>();
        for(var c:frozen.classes().classes()) {
            if(labels.putIfAbsent(c.index(),c.label())!=null)throw new IOException("Duplicate YOLOX class index");
        }
        String retentionMap=KAIYoloXProductiveRetentionGate.classMapDigest(labels);
        return inspectVerified(adapter,graph,retentionMap);
    }
    static Plan inspectVerified(KAIVisualLearningYoloXTensorAdapter a,
                              KAIYoloXProductionGraphAudit.Report graph,String retentionMap) {
        Objects.requireNonNull(a);Objects.requireNonNull(graph);
        List<String> blockers=new ArrayList<>();
        int train=a.sampleCount(KAIVisualLearningYoloXTensorAdapter.Partition.TRAIN);
        int val=a.sampleCount(KAIVisualLearningYoloXTensorAdapter.Partition.VALIDATION);
        int test=a.sampleCount(KAIVisualLearningYoloXTensorAdapter.Partition.TEST);
        int trainBoxes=0,valBoxes=0;
        // Independent partitions and image digests are reverified on every decode.
        for(String id:a.ids(KAIVisualLearningYoloXTensorAdapter.Partition.TRAIN))
            trainBoxes+=a.trainTensor(id).targets().size();
        for(String id:a.ids(KAIVisualLearningYoloXTensorAdapter.Partition.VALIDATION))
            valBoxes+=a.validationTensor(id).targets().size();
        if(train<1 || trainBoxes<1)blockers.add("MISSING_APPROVED_TRAIN_TARGETS");
        if(val<1 || valBoxes<1)blockers.add("MISSING_INDEPENDENT_VALIDATION_TARGETS");
        if(graph.status()==KAIYoloXProductionGraphAudit.Status.GRAPH_INVALID)
            blockers.add("INVALID_ONNX_GRAPH");
        if(graph.trainableConvolutions()==0)blockers.add("NO_COMPATIBLE_TRAINABLE_CONVOLUTIONS");
        // No synthetic assumption of an ONNX class map / channel layout.
        blockers.add("YOLOX_REAL_HEAD_CHANNEL_AND_CLASS_MAP_BINDING_NOT_CERTIFIED");
        blockers.add("FULL_BACKBONE_NECK_HEAD_BACKPROPAGATION_NOT_CERTIFIED");
        blockers.add("REAL_IMAGE_MAP_AND_RETENTION_VALIDATION_REQUIRED");
        Stage stage=trainBoxes>0 && valBoxes>0 && graph.trainableConvolutions()>0 &&
            graph.status()!=KAIYoloXProductionGraphAudit.Status.GRAPH_INVALID ?
            Stage.DATA_READY_GRAPH_TRAINING_BLOCKED : Stage.DATA_INCOMPLETE;
        return new Plan(a.bundleSha256(),a.classMapSha256(),retentionMap,a.sourceRevision(),
                graph.modelSha256(),a.classCount(),train,val,test,trainBoxes,valBoxes,
                graph.trainableConvolutions(),blockers,stage);
    }

    /**
     * Gate an existing, explicitly reviewed optimizer proposal against the SAME
     * immutable dataset and ONNX before making a separate candidate ONNX.
     * This does not invent a training step or auto-promote the model.
     */
    public static KAIYoloXProductiveOnnxValidation.Proof exportApprovedCandidate(
            Plan plan,Path approvedBundle,Path originalOnnx,
            KAIYoloXProductiveGraphOptimizer.State baseline,
            KAIYoloXProductiveGraphOptimizer.Candidate candidate,
            KAIYoloXProductiveRetentionGate.Verdict verdict,Path destination) throws IOException {
        Objects.requireNonNull(plan);
        if(baseline==null || candidate==null || verdict==null || destination==null)
            throw new IllegalArgumentException("Explicit trained state, candidate, verdict and destination required");
        Plan now=inspect(approvedBundle,originalOnnx);
        if(!now.equals(plan)||now.stage()!=Stage.DATA_READY_GRAPH_TRAINING_BLOCKED ||
            !baseline.onnxSha256().equals(plan.onnxSha256()) ||
            !baseline.classMapSha256().equals(plan.retentionClassMapSha256()) ||
            !verdict.accepted() ||
            !verdict.oldDigest().equals(baseline.digest()) ||
            !verdict.newDigest().equals(candidate.state().digest()))
            throw new IllegalArgumentException("Dataset/source/candidate not approved for export");
        var receipt=KAIYoloXProductiveOnnxExporter.exportApproved(originalOnnx,baseline,
                candidate,verdict,destination);
        return KAIYoloXProductiveOnnxValidation.verifyStructure(originalOnnx,destination,receipt);
    }
}
