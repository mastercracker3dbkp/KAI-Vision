package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.KAIYoloOnnxModel;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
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

/**
 * Iteration 14/18: supervised Java reference head driven by REAL FROZEN ONNX
 * intermediate feature maps, rather than iteration-13 pixel summary features.
 *
 * This is an opt-in, CPU-only experimental training route. The original YOLOX
 * graph is evaluated without gradients and cannot be updated; a separate
 * reference linear head (NOT the production YOLOX conv head) is optimized.
 * The output weights CANNOT be installed as YOLOX ONNX weights. No JNI/Python,
 * no modifications to existing CUDA/CPU production inference or Marqo catalog.
 */
public final class KAIVisualLearningYoloXFrozenFeatureTrainer {
    public static final String FORMAT="KAI-YOLOX-FROZEN-ONNX-FEATURE-REFERENCE-1";
    private static final int MAX_CELLS=16_384;

    /** Exact NCHW channel-major feature map from a frozen network. */
    public record FeatureMap(int channels,int height,int width,float[] data) {
        public FeatureMap {
            if(channels<1 || channels>4096 || height<1 || width<1 ||
               (long)channels*height*width>2_000_000 || data==null ||
               data.length!=(long)channels*height*width)
                throw new IllegalArgumentException("Invalid frozen feature dimensions");
            data=data.clone();
            for(float f:data)if(!Float.isFinite(f))
                throw new IllegalArgumentException("Nonfinite frozen feature");
        }
        @Override public float[] data(){return data.clone();}
    }

    /** Hook also supports deterministic synthetic fixture sources in tests. */
    public interface FeatureSource {
        FeatureMap extract(KAIVisualLearningYoloXTensorAdapter.Tensor sample);
        String graphFingerprint();
        String tapName();
    }

    /** Actual ONNX feature source; requires user-selected intermediate graph tensor. */
    public static FeatureSource frozenOnnx(KAIYoloOnnxModel model, String intermediate) throws IOException {
        Objects.requireNonNull(model);Objects.requireNonNull(intermediate);
        if(!model.intermediateFeatureNames().contains(intermediate))
            throw new IllegalArgumentException("Unknown ONNX intermediate tensor: "+intermediate);
        Path path=model.path();
        if(Files.isSymbolicLink(path) || !Files.isRegularFile(path,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Unsafe YOLOX ONNX model location");
        String hash=shaFile(path);
        return new FeatureSource() {
            @Override public FeatureMap extract(KAIVisualLearningYoloXTensorAdapter.Tensor sample) {
                try {
                    if(Files.isSymbolicLink(path) || !Files.isRegularFile(path,LinkOption.NOFOLLOW_LINKS) ||
                            !hash.equals(shaFile(path)))
                        throw new IllegalStateException("Frozen ONNX file changed since feature binding");
                } catch(IOException ex) {
                    throw new IllegalStateException("Frozen ONNX fingerprint unavailable",ex);
                }
                var capture=model.captureIntermediateCpu(sample.bgrNchw(),sample.width(),sample.height(),intermediate);
                var feature=capture.activation();
                int[] d=feature.shape();
                if(d.length!=4 || d[0]!=1)throw new IllegalArgumentException("Tap is not NCHW");
                return new FeatureMap(d[1],d[2],d[3],feature.data());
            }
            @Override public String graphFingerprint(){return hash;}
            @Override public String tapName(){return intermediate;}
        };
    }

    public record Configuration(int stride,int maximumImagesPerBatch,long seed,
            KAIYoloXHeadTrainingCore.Hyper hyper) {
        public Configuration {
            if(stride!=8 && stride!=16 && stride!=32)throw new IllegalArgumentException("Unsupported YOLOX stride");
            if(maximumImagesPerBatch<1 || maximumImagesPerBatch>4)throw new IllegalArgumentException("Unsafe batch size");
            Objects.requireNonNull(hyper);
        }
        public static Configuration reference(){return new Configuration(16,2,48151623L,KAIYoloXHeadTrainingCore.Hyper.defaults());}
    }
    public record Evaluation(double meanLoss,int images,int positiveCells,int negativeCells) {}
    private final KAIVisualLearningYoloXTensorAdapter dataset;
    private final FeatureSource featureSource;
    private final Configuration config;
    private final int channels;
    private final KAIYoloXHeadTrainingCore.Optimizer optimizer;
    private KAIYoloXHeadTrainingCore.Parameters weights;

    public KAIVisualLearningYoloXFrozenFeatureTrainer(KAIVisualLearningYoloXTensorAdapter dataset,
            FeatureSource source,Configuration config) {
        this.dataset=Objects.requireNonNull(dataset);
        this.featureSource=Objects.requireNonNull(source);
        this.config=Objects.requireNonNull(config);
        if(source.graphFingerprint()==null || !source.graphFingerprint().matches("[a-f0-9]{64}") ||
                source.tapName()==null || source.tapName().isBlank())
            throw new IllegalArgumentException("Missing frozen model fingerprint/tap");
        List<String> train=dataset.ids(KAIVisualLearningYoloXTensorAdapter.Partition.TRAIN);
        if(train.isEmpty())throw new IllegalArgumentException("No approved train images");
        var first=dataset.trainTensor(train.get(0));
        FeatureMap feature=source.extract(first);
        requireGrid(first,feature);
        this.channels=feature.channels();
        this.weights=new KAIYoloXHeadTrainingCore.Parameters(channels,dataset.classCount(),config.seed());
        this.optimizer=new KAIYoloXHeadTrainingCore.Optimizer(weights);
    }
    public int featureWidth(){return channels;}
    public long steps(){return optimizer.step();}
    public double[] parameterSnapshot(){return weights.copyValues();}
    public String datasetFingerprint(){return dataset.bundleSha256();}
    public String classMapFingerprint(){return dataset.classMapSha256();}
    public String frozenModelFingerprint(){return featureSource.graphFingerprint();}
    public String intermediateName(){return featureSource.tapName();}

    public List<KAIYoloXHeadTrainingCore.Example> examples(KAIVisualLearningYoloXTensorAdapter.Tensor image) {
        Objects.requireNonNull(image);
        FeatureMap f=featureSource.extract(image);
        requireGrid(image,f);
        if(f.channels()!=channels)throw new IllegalArgumentException("Feature width differs from frozen graph binding");
        int fw=f.width(),fh=f.height(),s=config.stride();
        Map<Integer,KAIVisualLearningYoloXTensorAdapter.Target> truth=new HashMap<>();
        for(var target:image.targets()) {
            if(target.classChannel()<0 || target.classChannel()>=dataset.classCount() ||
               target.width()<=0 || target.height()<=0 || target.centerX()<0 || target.centerY()<0 ||
               target.centerX()>=image.width() || target.centerY()>=image.height() ||
               target.centerX()-target.width()/2<-0.01 || target.centerY()-target.height()/2<-0.01 ||
               target.centerX()+target.width()/2>image.width()+0.01 ||
               target.centerY()+target.height()/2>image.height()+0.01)
                throw new IllegalArgumentException("Invalid approved target bounds");
            int gx=(int)(target.centerX()/s),gy=(int)(target.centerY()/s);
            if(truth.putIfAbsent(gy*fw+gx,target)!=null)
                throw new IllegalArgumentException("Two objects in one cell; require assignment algorithm");
        }
        float[] raw=f.data();int plane=fw*fh;
        List<KAIYoloXHeadTrainingCore.Example> examples=new ArrayList<>(plane);
        for(int y=0;y<fh;y++)for(int x=0;x<fw;x++) {
            double[] v=new double[channels];
            for(int c=0;c<channels;c++){
                // Bounded activation transform is deterministic, but NOT YOLOX's native head.
                v[c]=Math.tanh(raw[c*plane+y*fw+x]/16.0);
            }
            var target=truth.get(y*fw+x);
            if(target==null)examples.add(KAIYoloXHeadTrainingCore.Example.negative(v,x,y,s));
            else examples.add(KAIYoloXHeadTrainingCore.Example.positive(v,x,y,s,
                    target.classChannel(),target.centerX(),target.centerY(),target.width(),target.height()));
        }
        return List.copyOf(examples);
    }
    private void requireGrid(KAIVisualLearningYoloXTensorAdapter.Tensor image,FeatureMap f) {
        if((long)f.width()*f.height()>MAX_CELLS ||
           (long)f.width()*config.stride()!=image.width() ||
           (long)f.height()*config.stride()!=image.height())
            throw new IllegalArgumentException("Incompatible tap feature map/YOLOX stride/input size");
    }

    public KAIYoloXHeadTrainingCore.Loss train(List<String> trainIds) {
        if(trainIds==null || trainIds.isEmpty() || trainIds.size()>config.maximumImagesPerBatch() ||
                new HashSet<>(trainIds).size()!=trainIds.size())
            throw new IllegalArgumentException("Invalid train batch");
        List<KAIYoloXHeadTrainingCore.Example> examples=new ArrayList<>();
        for(String id:trainIds)examples.addAll(examples(dataset.trainTensor(id)));
        var step=KAIYoloXHeadTrainingCore.trainBatch(weights,optimizer,examples,config.hyper());
        weights=step.parameters();
        return step.loss();
    }
    public Evaluation validate(List<String> validationIds) {
        if(validationIds==null || validationIds.isEmpty() || new HashSet<>(validationIds).size()!=validationIds.size())
            throw new IllegalArgumentException("Invalid validation set");
        double total=0;int p=0,n=0;
        for(String id:validationIds){
            var e=examples(dataset.validationTensor(id));
            var loss=KAIYoloXHeadTrainingCore.evaluate(weights,e,config.hyper());
            total+=loss.total();p+=loss.positives();n+=loss.negatives();
        }
        return new Evaluation(total/validationIds.size(),validationIds.size(),p,n);
    }
    private static String shaFile(Path path)throws IOException {
        try {
            var digest=MessageDigest.getInstance("SHA-256");
            try(InputStream in=Files.newInputStream(path)){
                byte[] buffer=new byte[65536];int count;
                while((count=in.read(buffer))!=-1)digest.update(buffer,0,count);
            }
            return HexFormat.of().formatHex(digest.digest());
        }catch(NoSuchAlgorithmException ex){throw new IllegalStateException(ex);}
    }
}
