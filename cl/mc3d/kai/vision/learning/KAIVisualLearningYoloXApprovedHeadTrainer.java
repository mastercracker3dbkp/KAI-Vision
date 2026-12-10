package cl.mc3d.kai.vision.learning;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Iteration 13/18: actual CPU parameter optimization of the Java differentiable
 * reference detection head from approved image pixels and YOLOX labels.
 *
 * IMPORTANT: the features here are deterministic pooled image statistics, not
 * CSPDarknet/PAN feature maps. This is neither full YOLOX training nor an ONNX
 * export. The checkpoint is PRIVATE to this reference head, and cannot be
 * activated by the production YOLOX detector. No native/Python/CSF dependencies.
 * It deliberately does not alter CUDA/CPU inference, Marqo or existing weights.
 */
public final class KAIVisualLearningYoloXApprovedHeadTrainer {
    public static final String FORMAT = "KAI-YOLOX-APPROVED-HEAD-TRAINER-1";
    public static final int FEATURE_WIDTH = 8;
    private static final String HEAD_FILE = "reference-head.kaiyolohead";
    private static final String BINDING_FILE = "binding.tsv";
    private static final int MAX_CELLS_PER_BATCH = 16384;

    public record Configuration(int stride, int maxBatchSize, long seed,
                                KAIYoloXHeadTrainingCore.Hyper hyper) {
        public Configuration {
            if (stride != 8 && stride != 16 && stride != 32)
                throw new IllegalArgumentException("Unsupported reference grid stride");
            if (maxBatchSize < 1 || maxBatchSize > 16)
                throw new IllegalArgumentException("Unsafe batch limit");
            Objects.requireNonNull(hyper);
        }
        public static Configuration reference() {
            return new Configuration(16,4,987654321L,
                    KAIYoloXHeadTrainingCore.Hyper.defaults());
        }
    }

    public record EpochSummary(long totalSteps, int images, int positives,
                               int negatives, double meanLoss) {}
    public record Validation(double meanLoss, int images, int positives,
                             int negatives) {}

    private final KAIVisualLearningYoloXTensorAdapter source;
    private final Configuration configuration;
    private KAIYoloXHeadTrainingCore.Parameters parameters;
    private final KAIYoloXHeadTrainingCore.Optimizer optimizer;
    private final String originalBundleSha;

    public KAIVisualLearningYoloXApprovedHeadTrainer(
            KAIVisualLearningYoloXTensorAdapter source, Configuration configuration) {
        this(source,configuration,
             new KAIYoloXHeadTrainingCore.Parameters(FEATURE_WIDTH,Objects.requireNonNull(source).classCount(),configuration.seed()),
             null);
    }

    private KAIVisualLearningYoloXApprovedHeadTrainer(
            KAIVisualLearningYoloXTensorAdapter source, Configuration configuration,
            KAIYoloXHeadTrainingCore.Parameters parameters,
            KAIYoloXHeadTrainingCore.Optimizer restored) {
        this.source=Objects.requireNonNull(source);
        this.configuration=Objects.requireNonNull(configuration);
        this.originalBundleSha=source.bundleSha256();
        if(parameters.features()!=FEATURE_WIDTH || parameters.classes()!=source.classCount())
            throw new IllegalArgumentException("Head/class-map dimension mismatch");
        this.parameters=parameters;
        this.optimizer=restored==null?new KAIYoloXHeadTrainingCore.Optimizer(parameters):restored;
    }
    public long steps(){return optimizer.step();}
    public double[] parameterSnapshot(){return parameters.copyValues();}
    public String classMapSha256(){return source.classMapSha256();}
    public String datasetSha256(){return originalBundleSha;}

    /** One step on real decoded approved TRAIN images. Strictly no holdout data. */
    public KAIYoloXHeadTrainingCore.Loss train(List<String> ids) {
        if(ids==null || ids.isEmpty() || ids.size()>configuration.maxBatchSize() ||
                new HashSet<>(ids).size()!=ids.size())
            throw new IllegalArgumentException("Empty, duplicated or oversized training batch");
        List<KAIYoloXHeadTrainingCore.Example> examples=new ArrayList<>();
        for(String id:ids) {
            var tensor=source.trainTensor(id); // Rechecks source SHA and TRAIN partition
            examples.addAll(examples(tensor));
        }
        var step=KAIYoloXHeadTrainingCore.trainBatch(parameters,optimizer,examples,configuration.hyper());
        parameters=step.parameters();
        return step.loss();
    }
    public EpochSummary trainEpoch(long shuffleSeed) {
        List<String> order=source.trainOrder(shuffleSeed);
        if(order.isEmpty())throw new IllegalStateException("Empty approved training data");
        double sum=0;int images=0,pos=0,neg=0;
        for(int i=0;i<order.size();i+=configuration.maxBatchSize()) {
            List<String> ids=order.subList(i,Math.min(i+configuration.maxBatchSize(),order.size()));
            var loss=train(ids);
            images+=ids.size();sum+=loss.total()*ids.size();
            pos+=loss.positives();neg+=loss.negatives();
        }
        return new EpochSummary(steps(),images,pos,neg,sum/images);
    }

    /** Holdout evaluation never calls the optimizer and never updates parameters. */
    public Validation validation(List<String> ids) {
        if(ids==null || ids.isEmpty() || new HashSet<>(ids).size()!=ids.size())
            throw new IllegalArgumentException("Holdout requires unique images");
        double sum=0;int pos=0,neg=0;
        for(String id:ids) {
            var tensor=source.validationTensor(id);
            var loss=KAIYoloXHeadTrainingCore.evaluate(parameters,examples(tensor),configuration.hyper());
            sum+=loss.total();pos+=loss.positives();neg+=loss.negatives();
        }
        return new Validation(sum/ids.size(),ids.size(),pos,neg);
    }

    /** Deterministic read-only pooled BGR features with spatial position. */
    public List<KAIYoloXHeadTrainingCore.Example> examples(
            KAIVisualLearningYoloXTensorAdapter.Tensor tensor) {
        Objects.requireNonNull(tensor);
        int w=tensor.width(),h=tensor.height(),stride=configuration.stride();
        if(w<stride || h<stride || w%stride!=0 || h%stride!=0 ||
           (long)(w/stride)*(h/stride)>MAX_CELLS_PER_BATCH)
            throw new IllegalArgumentException("Unsupported grid/canvas dimensions");
        int nx=w/stride,ny=h/stride;
        Map<Integer,KAIVisualLearningYoloXTensorAdapter.Target> assigned=new HashMap<>();
        for(var t:tensor.targets()) {
            if(t.classChannel()>=source.classCount() || t.centerX()<0 || t.centerX()>=w ||
               t.centerY()<0 || t.centerY()>=h ||
               t.centerX()-t.width()/2<-0.01 || t.centerX()+t.width()/2>w+0.01 ||
               t.centerY()-t.height()/2<-0.01 || t.centerY()+t.height()/2>h+0.01)
                throw new IllegalArgumentException("Box outside approved image/class map");
            int gx=(int)(t.centerX()/stride),gy=(int)(t.centerY()/stride);
            if(assigned.putIfAbsent(gy*nx+gx,t)!=null)
                throw new IllegalArgumentException("Two objects share a grid cell; no silent target loss");
        }
        float[] channels=tensor.bgrNchw();
        int plane=w*h;
        List<KAIYoloXHeadTrainingCore.Example> out=new ArrayList<>(nx*ny);
        for(int gy=0;gy<ny;gy++)for(int gx=0;gx<nx;gx++) {
            double[] means=new double[3],v=new double[3];
            for(int y=gy*stride;y<(gy+1)*stride;y++)for(int x=gx*stride;x<(gx+1)*stride;x++) {
                int off=y*w+x;
                for(int c=0;c<3;c++) {
                    double a=channels[c*plane+off]/255.0;
                    if(!Double.isFinite(a) || a<0 || a>1)throw new IllegalArgumentException("Invalid image pixel");
                    means[c]+=a;v[c]+=a*a;
                }
            }
            int pixels=stride*stride;
            double[] f=new double[FEATURE_WIDTH];
            for(int c=0;c<3;c++) {
                f[c]=means[c]/pixels;
                f[c+3]=Math.sqrt(Math.max(0,v[c]/pixels-f[c]*f[c]));
            }
            f[6]=(gx+0.5)/nx;f[7]=(gy+0.5)/ny;
            var t=assigned.get(gy*nx+gx);
            if(t==null)out.add(KAIYoloXHeadTrainingCore.Example.negative(f,gx,gy,stride));
            else out.add(KAIYoloXHeadTrainingCore.Example.positive(f,gx,gy,stride,
                    t.classChannel(),t.centerX(),t.centerY(),t.width(),t.height()));
        }
        return List.copyOf(out);
    }

    /** Atomic, non-overwriting reference-only checkpoint DIRECTORY with bundle binding. */
    public void save(Path directory) throws IOException {
        Objects.requireNonNull(directory);
        Path target=directory.toAbsolutePath().normalize(),parent=target.getParent();
        if(parent==null || !Files.isDirectory(parent,LinkOption.NOFOLLOW_LINKS) ||
           Files.isSymbolicLink(parent) || Files.exists(target,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Checkpoint directory already exists or unsafe parent");
        Path stage=Files.createTempDirectory(parent,".kai-iter13-checkpoint-");
        try {
            Path head=stage.resolve(HEAD_FILE);
            KAIYoloXHeadTrainingCore.saveCheckpoint(head,parameters,optimizer,source.classMapSha256());
            String binding=binding(sha(Files.readAllBytes(head)));
            Files.writeString(stage.resolve(BINDING_FILE),binding,StandardCharsets.UTF_8);
            Files.writeString(stage.resolve("binding.sha256"),sha(binding.getBytes(StandardCharsets.UTF_8))+"\n",StandardCharsets.UTF_8);
            // No partial directory is ever published if the filesystem lacks atomic rename.
            try {Files.move(stage,target,StandardCopyOption.ATOMIC_MOVE);}
            catch(AtomicMoveNotSupportedException e){throw new IOException("Atomic checkpoint publication required",e);}
        } finally {
            if(Files.exists(stage,LinkOption.NOFOLLOW_LINKS)) {
                for(String name:List.of(HEAD_FILE,BINDING_FILE,"binding.sha256"))Files.deleteIfExists(stage.resolve(name));
                Files.deleteIfExists(stage);
            }
        }
    }
    private String binding(String checkpointHash) {
        return FORMAT+"\nBUNDLE\t"+originalBundleSha+"\nCLASSES\t"+source.classMapSha256()+
                "\nSOURCE_REVISION\t"+source.sourceRevision()+"\nSTRIDE\t"+configuration.stride()+
                "\nFEATURES\t"+FEATURE_WIDTH+"\nHYPER\t"+sha(configuration.hyper().toString().getBytes(StandardCharsets.UTF_8))+"\nSEED\t"+configuration.seed()+"\nBATCH_MAX\t"+configuration.maxBatchSize()+"\nSTEP\t"+steps()+
                "\nCHECKPOINT\t"+checkpointHash+"\n";
    }
    public static KAIVisualLearningYoloXApprovedHeadTrainer resume(
            Path directory,KAIVisualLearningYoloXTensorAdapter source,Configuration config) throws IOException {
        Objects.requireNonNull(directory);Objects.requireNonNull(source);Objects.requireNonNull(config);
        Path root=directory.toAbsolutePath().normalize();
        if(!Files.isDirectory(root,LinkOption.NOFOLLOW_LINKS)||Files.isSymbolicLink(root))
            throw new IOException("Unsafe checkpoint directory");
        for(String f:List.of(HEAD_FILE,BINDING_FILE,"binding.sha256"))
            if(!Files.isRegularFile(root.resolve(f),LinkOption.NOFOLLOW_LINKS)||Files.isSymbolicLink(root.resolve(f)))
                throw new IOException("Missing checkpoint part");
        if(Files.size(root.resolve(HEAD_FILE))>2_000_000 ||
                Files.size(root.resolve(BINDING_FILE))>2048 ||
                Files.size(root.resolve("binding.sha256"))>128)
            throw new IOException("Checkpoint entry too large");
        String binding=Files.readString(root.resolve(BINDING_FILE),StandardCharsets.UTF_8);
        if(binding.length()>2048 || !sha(binding.getBytes(StandardCharsets.UTF_8)).equals(
                Files.readString(root.resolve("binding.sha256"),StandardCharsets.UTF_8).trim()))
            throw new IOException("Checkpoint binding digest differs");
        Path head=root.resolve(HEAD_FILE);
        if(!binding.contains("\nCHECKPOINT\t"+sha(Files.readAllBytes(head))+"\n"))
            throw new IOException("Checkpoint weights/binding disagree");
        var restored=KAIYoloXHeadTrainingCore.loadCheckpoint(head,source.classMapSha256());
        var candidate=new KAIVisualLearningYoloXApprovedHeadTrainer(source,config,
                restored.parameters(),restored.optimizer());
        if(!binding.equals(candidate.binding(sha(Files.readAllBytes(head)))))
            throw new IOException("Checkpoint bound to other dataset, revision, stride or optimizer step");
        return candidate;
    }
    private static String sha(byte[] bytes) {
        try{return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));}
        catch(NoSuchAlgorithmException e){throw new IllegalStateException(e);}
    }
}
