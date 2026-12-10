package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIYoloXFrozenDatasetReader.Bundle;
import cl.mc3d.kai.vision.learning.KAIYoloXFrozenDatasetReader.Sample;
import cl.mc3d.kai.vision.learning.KAIYoloXFrozenDatasetReader.Split;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Iteration 10/14: supervised append-only continual learning for the experimental
 * TWO-CONV CPU image adapter and linear YOLOX-style head. It is NOT fine-tuning
 * the real YOLOX-S ONNX model. Prior class channels and AdamW state are retained;
 * old TRAIN samples are replayed, independent old/new validation splits are
 * gated, and prior checkpoints are immutable. Fail closed on missing old data,
 * relabeled categories, tampered assets, unsupported CUDA and holdout leakage.
 * No CSF, GPU, Marqo, training framework or third-party runtime dependency.
 */
public final class KAIYoloXIncrementalLearning {
    public static final String FORMAT="KAI-YOLOX-INCREMENTAL-CPU-1";
    private KAIYoloXIncrementalLearning() {}

    /**
     * Verifies all old sources, including their split, SHA and labels, are
     * retained unchanged by the new frozen dataset. Required for rehearsal.
     */
    public static void validate(Bundle previous, Bundle next) throws IOException {
        Objects.requireNonNull(previous,"previous");Objects.requireNonNull(next,"next");
        Bundle freshOld=KAIYoloXFrozenDatasetReader.open(previous.root());
        Bundle freshNew=KAIYoloXFrozenDatasetReader.open(next.root());
        if(!freshOld.equals(previous)||!freshNew.equals(next))
            throw new IOException("Frozen dataset changed after opening");
        var former=previous.classes().classes();var latter=next.classes().classes();
        if(latter.size()<=former.size())throw new IllegalArgumentException("Requires appended classes");
        for(int i=0;i<former.size();i++)if(!former.get(i).equals(latter.get(i)))
            throw new IllegalArgumentException("Existing class IDs/labels/category assignments changed");
        Map<String,Sample> byId=new HashMap<>();
        for(Sample s:next.samples())byId.put(s.id(),s);
        for(Sample old:previous.samples()) {
            Sample now=byId.get(old.id());
            if(now==null || old.split()!=now.split() || old.imageWidth()!=now.imageWidth() ||
               old.imageHeight()!=now.imageHeight() || old.synthetic()!=now.synthetic() ||
               !old.groupId().equals(now.groupId()) || !old.labels().equals(now.labels()) ||
               !sha(old.image()).equals(sha(now.image())))
                throw new IllegalArgumentException("Prior sample changed or removed: "+old.id());
        }
        Set<Integer> newTrain=new HashSet<>(),newVal=new HashSet<>();
        for(Sample s:next.samples())for(var label:s.labels())if(label.classId()>=former.size()) {
            if(s.split()==Split.TRAIN)newTrain.add(label.classId());
            if(s.split()==Split.VALIDATION)newVal.add(label.classId());
        }
        for(int i=former.size();i<latter.size();i++)
            if(!newTrain.contains(i) || !newVal.contains(i))
                throw new IllegalArgumentException("Appended class missing TRAIN or VALIDATION: "+i);
        if(previous.forSplit(Split.TRAIN).isEmpty() || previous.forSplit(Split.VALIDATION).isEmpty())
            throw new IllegalArgumentException("Prior classes need TRAIN replay and old VALIDATION");
    }
    private static String sha(Path file) throws IOException {
        try {
            MessageDigest md=MessageDigest.getInstance("SHA-256");
            try(InputStream in=Files.newInputStream(file)) {
                byte[] block=new byte[8192];int n;
                while((n=in.read(block))!=-1)md.update(block,0,n);
            }
            return java.util.HexFormat.of().formatHex(md.digest());
        } catch(NoSuchAlgorithmException e){throw new IllegalStateException(e);}
    }
    public record Gate(double maxOldRelativeLossGrowth,double minNewRelativeLossImprovement) {
        public Gate {
            if(!Double.isFinite(maxOldRelativeLossGrowth) || maxOldRelativeLossGrowth<0 ||
               maxOldRelativeLossGrowth>10 ||
               !Double.isFinite(minNewRelativeLossImprovement) ||
               minNewRelativeLossImprovement<0 || minNewRelativeLossImprovement>=1)
                throw new IllegalArgumentException("Invalid old/new validation gate");
        }
        public static Gate conservative(){return new Gate(0.15,0.01);}
    }
    public record Assessment(double oldBaseline,double oldAfter,
                             double newBaseline,double newAfter,
                             long updates,boolean accepted) {}

    public static final class Trial {
        private final Bundle oldBundle,newBundle;
        private final Path oldCheckpoint;
        private final String oldCnnHash,oldHeadHash;
        private final KAIYoloXImageTrainingBridge.Session candidate;
        private final List<Sample> oldTrain,newTrain;
        private final List<String> oldValidation,newValidation;
        private final double oldBaseline,newBaseline;
        private final long startStep;
        private long replayCursor;

        public Trial(Path checkpoint,Bundle previous,Bundle next,long newChannelSeed) throws IOException {
            validate(previous,next);
            oldCheckpoint=Objects.requireNonNull(checkpoint).toAbsolutePath().normalize();
            oldCnnHash=sha(oldCheckpoint.resolve("adapter.kaiyolocnn"));
            oldHeadHash=sha(oldCheckpoint.resolve("head.kaiyolohead"));
            oldBundle=previous;newBundle=next;
            candidate=KAIYoloXImageTrainingBridge.Session.expand(oldCheckpoint,previous,next,newChannelSeed);
            startStep=candidate.steps();
            oldTrain=previous.forSplit(Split.TRAIN).stream()
                    .map(s->next.samples().stream().filter(n->n.id().equals(s.id())).findFirst().orElseThrow())
                    .toList();
            int oldCount=previous.classes().classes().size();
            newTrain=next.forSplit(Split.TRAIN).stream()
                    .filter(s->s.labels().stream().anyMatch(l->l.classId()>=oldCount)).toList();
            oldValidation=previous.forSplit(Split.VALIDATION).stream().map(Sample::id).toList();
            newValidation=next.forSplit(Split.VALIDATION).stream()
                    .filter(s->s.labels().stream().anyMatch(l->l.classId()>=oldCount))
                    .map(Sample::id).toList();
            oldBaseline=candidate.validationLoss(next,oldValidation);
            newBaseline=candidate.validationLoss(next,newValidation);
        }
        public KAIYoloXImageTrainingBridge.Session session(){return candidate;}
        public long updates(){return candidate.steps()-startStep;}
        /** At least one old TRAIN replay per new-image update; no holdout training. */
        public void train(int epochs,int replayPerNew) throws IOException {
            if(epochs<1 || epochs>1000 || replayPerNew<1 || replayPerNew>100)
                throw new IllegalArgumentException("Rehearsal requires epochs and positive replay rate");
            validate(oldBundle,newBundle);
            for(int e=0;e<epochs;e++)for(Sample fresh:newTrain) {
                candidate.train(fresh);
                for(int r=0;r<replayPerNew;r++) {
                    Sample prior=oldTrain.get((int)(replayCursor%oldTrain.size()));
                    candidate.train(prior);replayCursor++;
                }
            }
        }
        public Assessment assess(Gate gate) throws IOException {
            Objects.requireNonNull(gate);
            validate(oldBundle,newBundle);
            double oldAfter=candidate.validationLoss(newBundle,oldValidation);
            double newAfter=candidate.validationLoss(newBundle,newValidation);
            boolean accept=updates()>0 && oldAfter<=oldBaseline*(1+gate.maxOldRelativeLossGrowth())+1e-10 &&
                    newAfter<=newBaseline*(1-gate.minNewRelativeLossImprovement())+1e-10;
            return new Assessment(oldBaseline,oldAfter,newBaseline,newAfter,updates(),accept);
        }
        /**
         * Exports separately as candidate/model + checksum-bearing lineage. Never overwrites
         * the old checkpoint or loads its parameters into production ONNX.
         */
        public Assessment promote(Path destination,Gate gate) throws IOException {
            validate(oldBundle,newBundle);
            if(!sha(oldCheckpoint.resolve("adapter.kaiyolocnn")).equals(oldCnnHash) ||
               !sha(oldCheckpoint.resolve("head.kaiyolohead")).equals(oldHeadHash))
                throw new IOException("Prior checkpoint changed");
            Assessment report=assess(gate);
            if(!report.accepted())throw new IllegalStateException("Retention/new-class validation gate failed");
            Path target=destination.toAbsolutePath().normalize(),parent=target.getParent();
            if(parent==null || !Files.isDirectory(parent,LinkOption.NOFOLLOW_LINKS) ||
               Files.isSymbolicLink(parent) || Files.exists(target,LinkOption.NOFOLLOW_LINKS))
                throw new IOException("Destination unavailable or already exists");
            Path stage=Files.createTempDirectory(parent,".kai-incremental-");
            try {
                candidate.save(stage.resolve("model"));
                String manifest=FORMAT+"\n"+
                    "previous.class.sha256="+oldBundle.classMapSha256()+"\n"+
                    "new.class.sha256="+newBundle.classMapSha256()+"\n"+
                    "previous.cnn.sha256="+oldCnnHash+"\n"+
                    "previous.head.sha256="+oldHeadHash+"\n"+
                    "previous.dataset.revision="+oldBundle.sourceRevision()+"\n"+
                    "new.dataset.revision="+newBundle.sourceRevision()+"\n"+
                    "old.validation.before="+report.oldBaseline()+"\n"+
                    "old.validation.after="+report.oldAfter()+"\n"+
                    "new.validation.before="+report.newBaseline()+"\n"+
                    "new.validation.after="+report.newAfter()+"\n"+
                    "updates="+report.updates()+"\n"+
                    "accepted="+report.accepted()+"\n"+
                    "actual.device=CPU\n";
                byte[] bytes=manifest.getBytes(StandardCharsets.UTF_8);
                Files.write(stage.resolve("lineage.txt"),bytes);
                Files.writeString(stage.resolve("lineage.sha256"),sha(stage.resolve("lineage.txt"))+"\n",
                                  StandardCharsets.UTF_8);
                if(Files.exists(target,LinkOption.NOFOLLOW_LINKS))throw new IOException("Destination already exists");
                try{Files.move(stage,target,StandardCopyOption.ATOMIC_MOVE);}
                catch(AtomicMoveNotSupportedException ex){Files.move(stage,target);}
                return report;
            } finally {
                if(Files.exists(stage)) {
                    try(var walk=Files.walk(stage)) {
                        for(Path p:walk.sorted(java.util.Comparator.reverseOrder()).toList())Files.deleteIfExists(p);
                    }
                }
            }
        }
    }
}
