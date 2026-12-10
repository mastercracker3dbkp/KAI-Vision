package cl.mc3d.kai.vision.learning;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.List;
import java.util.Objects;
import java.util.Random;

/**
 * Iteration 8/14: CPU reference implementation of a DIFFERENTIABLE YOLOX-style
 * decoupled detection-output adapter, not the YOLOX backbone/neck training code.
 *
 * The caller supplies backbone features *already computed elsewhere* and
 * explicit grid assignments. This implementation cannot backpropagate into
 * the YOLOX backbone, cannot perform SimOTA dynamic assignment, and is not a
 * replacement for YOLOX ONNX weights. These limitations are intentional and
 * testable, not hidden behind a misleading "full training" API.
 *
 * Channel convention matches KAIYoloXVehicleDecoder:
 * [rawCenterX, rawCenterY, logWidth, logHeight, objectnessLogit, classLogits...].
 * The regression loss here is SmoothL1 in raw coordinates rather than native
 * YOLOX IoU loss. The future full trainer must supply matching and IoU loss.
 * No Python, ONNX, CUDA, Marqo, Swing, KAI-Engine or CSF dependencies.
 */
public final class KAIYoloXHeadTrainingCore {
    public static final String FORMAT = "KAI-YOLOX-HEAD-REFERENCE-1";
    private static final int MAX_FEATURES = 4096;
    private static final int MAX_CLASSES = 4096;
    private static final int MAX_PARAMS = 32_000_000;
    private static final int MAGIC = 0x4b594838; // KYH8
    private static final int SERIAL_VERSION = 1;
    private KAIYoloXHeadTrainingCore() {}

    private static void finite(double v, String name) {
        if (!Double.isFinite(v)) throw new IllegalArgumentException("Non-finite " + name);
    }
    private static void positive(double v, String name) {
        finite(v,name);
        if (!(v > 0)) throw new IllegalArgumentException("Nonpositive " + name);
    }
    public record Hyper(double learningRate, double beta1, double beta2, double epsilon,
                        double weightDecay, double maxGradientNorm, double boxWeight,
                        double objectnessWeight, double classWeight) {
        public Hyper {
            positive(learningRate,"learningRate");
            if (learningRate > 1) throw new IllegalArgumentException("Learning rate too high");
            finite(beta1,"beta1"); finite(beta2,"beta2");
            if (beta1 < 0 || beta1 >= 1 || beta2 < 0 || beta2 >= 1)
                throw new IllegalArgumentException("Adam beta must be [0,1)");
            positive(epsilon,"epsilon"); positive(maxGradientNorm,"maxGradientNorm");
            finite(weightDecay,"weightDecay");
            if (weightDecay < 0 || weightDecay > 1) throw new IllegalArgumentException("Bad decay");
            finite(boxWeight,"boxWeight"); finite(objectnessWeight,"objectnessWeight");
            finite(classWeight,"classWeight");
            if (boxWeight < 0 || objectnessWeight <= 0 || classWeight < 0)
                throw new IllegalArgumentException("Bad loss coefficients");
        }
        public static Hyper defaults() { return new Hyper(0.003,0.9,0.999,1e-8,1e-4,10,5,1,1); }
    }

    /** Bounding box is in IMAGE PIXELS, not the normalized YOLO export format. */
    public record Example(double[] features, int gridX, int gridY, int stride,
                          int classIndex, double cx, double cy, double width, double height) {
        public Example {
            Objects.requireNonNull(features,"features");
            if (features.length < 1 || features.length > MAX_FEATURES)
                throw new IllegalArgumentException("Bad feature width");
            features = features.clone();
            for (double x : features) finite(x,"feature");
            if (gridX < 0 || gridY < 0 || stride < 1 || stride > 4096 || classIndex < -1)
                throw new IllegalArgumentException("Invalid YOLOX grid assignment");
            if (classIndex >= 0) {
                finite(cx,"cx"); finite(cy,"cy");
                KAIYoloXHeadTrainingCore.positive(width,"width"); KAIYoloXHeadTrainingCore.positive(height,"height");
                if (cx < 0 || cy < 0) throw new IllegalArgumentException("Outside image");
            } else if (cx != 0 || cy != 0 || width != 0 || height != 0) {
                throw new IllegalArgumentException("Negative example must not contain box");
            }
        }
        @Override public double[] features() { return features.clone(); }
        public static Example negative(double[] features, int gridX, int gridY, int stride) {
            return new Example(features,gridX,gridY,stride,-1,0,0,0,0);
        }
        public static Example positive(double[] features, int gridX, int gridY, int stride,
                                       int classIndex, double cx, double cy, double w, double h) {
            return new Example(features,gridX,gridY,stride,classIndex,cx,cy,w,h);
        }
    }

    /** Immutable trainable parameters; includes bias column in every output. */
    public static final class Parameters {
        private final int features, classes;
        private final double[] values;
        public Parameters(int features, int classes, long seed) {
            this(features, classes, initial(features,classes,seed));
        }
        private Parameters(int features, int classes, double[] values) {
            if (features < 1 || features > MAX_FEATURES || classes < 1 || classes > MAX_CLASSES ||
                    (long)(features+1)*(classes+5) > MAX_PARAMS ||
                    values.length != (features+1)*(classes+5))
                throw new IllegalArgumentException("Invalid parameter dimensions");
            this.features=features; this.classes=classes;
            this.values=values.clone();
            for (double x:values) finite(x,"weight");
        }
        private static double[] initial(int features,int classes,long seed) {
            if (features < 1 || features > MAX_FEATURES || classes < 1 || classes > MAX_CLASSES ||
                (long)(features+1)*(classes+5) > MAX_PARAMS)
                throw new IllegalArgumentException("Invalid dimensions");
            Random random=new Random(seed);
            double[] out=new double[(features+1)*(classes+5)];
            double scale=0.01/Math.sqrt(features);
            for(int i=0;i<out.length;i++) out[i]=scale*random.nextGaussian();
            // Initial objectness bias suppresses false positives (negative-only cells).
            out[4*(features+1)+features]=-2.0;
            return out;
        }
        public int features() {return features;}
        public int classes() {return classes;}
        public int parameterCount() {return values.length;}
        public double[] copyValues() {return values.clone();}
        public Parameters withValues(double[] v) {return new Parameters(features,classes,v);}
        public double[] logits(double[] feat) {
            Objects.requireNonNull(feat);
            if (feat.length!=features) throw new IllegalArgumentException("Feature dimensionality mismatch");
            double[] out=new double[classes+5]; int pitch=features+1;
            for(int k=0;k<out.length;k++) {
                double sum=values[k*pitch+features];
                for(int j=0;j<features;j++) {finite(feat[j],"feature"); sum+=feat[j]*values[k*pitch+j];}
                finite(sum,"logit"); out[k]=sum;
            }
            return out;
        }
    }
    public record Loss(double total, double box, double objectness, double classification,
                       int positives, int negatives) {}
    public record BatchGradient(Loss loss, double[] gradient, double[][] featureGradients) {
        public BatchGradient {
            gradient=gradient.clone();
            featureGradients=cloneMatrix(featureGradients);
        }
        @Override public double[] gradient() {return gradient.clone();}
        @Override public double[][] featureGradients() {return cloneMatrix(featureGradients);}
        private static double[][] cloneMatrix(double[][] src) {
            double[][] dst=new double[src.length][];
            for(int i=0;i<src.length;i++)dst[i]=src[i].clone();
            return dst;
        }
    }
    public record StepResult(Parameters parameters, Loss loss, long step, double gradientNorm) {}

    private static double sigmoid(double x) {
        return x >= 0 ? 1.0/(1.0+Math.exp(-x)) : Math.exp(x)/(1.0+Math.exp(x));
    }
    /** log(1+exp(logit))-target*logit, stable at large magnitude. */
    private static double bce(double logit,double target) {
        return Math.max(logit,0)-logit*target+Math.log1p(Math.exp(-Math.abs(logit)));
    }
    private static double huber(double residual) {
        double a=Math.abs(residual);
        return a < 1 ? 0.5*residual*residual : a-0.5;
    }
    private static double huberGrad(double residual) {
        return residual < -1 ? -1 : residual > 1 ? 1 : residual;
    }

    /** Differentiable loss for preassigned grid examples and flattened output weights. */
    public static BatchGradient differentiate(Parameters weights,List<Example> examples,Hyper hyper) {
        Objects.requireNonNull(weights); Objects.requireNonNull(examples); Objects.requireNonNull(hyper);
        if (examples.isEmpty()) throw new IllegalArgumentException("Empty batch");
        double[] grad=new double[weights.parameterCount()];
        int pitch=weights.features+1; int pos=0,neg=0;
        double objLoss=0, clsLoss=0, boxLoss=0;
        double[][] outputGradients=new double[examples.size()][];
        int rowIndex=0;
        for (Example e:examples) {
            if (e.features.length!=weights.features) throw new IllegalArgumentException("Wrong feature width");
            if (e.classIndex >= weights.classes) throw new IllegalArgumentException("Unmapped training class");
            double[] logits=weights.logits(e.features);
            double[] rawGradient=new double[logits.length];
            int objectness=e.classIndex >= 0 ? 1 : 0;
            objLoss+=bce(logits[4],objectness);
            rawGradient[4]=hyper.objectnessWeight*(sigmoid(logits[4])-objectness);
            if(objectness==1) {
                pos++;
                double[] t={e.cx/e.stride-e.gridX, e.cy/e.stride-e.gridY,
                            Math.log(e.width/e.stride),Math.log(e.height/e.stride)};
                for(int k=0;k<4;k++) {
                    double r=logits[k]-t[k];
                    boxLoss+=huber(r);
                    rawGradient[k]=hyper.boxWeight*huberGrad(r);
                }
                for(int k=0;k<weights.classes;k++) {
                    int truth=k==e.classIndex?1:0;
                    clsLoss+=bce(logits[k+5],truth);
                    rawGradient[k+5]=hyper.classWeight*(sigmoid(logits[k+5])-truth);
                }
            } else neg++;
            outputGradients[rowIndex++]=rawGradient;
            for(int k=0;k<rawGradient.length;k++) {
                int offset=k*pitch;
                for(int j=0;j<weights.features;j++) grad[offset+j]+=rawGradient[k]*e.features[j];
                grad[offset+weights.features]+=rawGradient[k];
            }
        }
        // Objectness is normalized over ALL cells; regression/class over positives.
        // Rescale each gradient branch consistently with its own loss term.
        // All parameter rows are disjoint, so their normalization is unambiguous.
        int n=examples.size();
        for(int k=0;k<weights.classes+5;k++) {
            double denom=k==4?n:Math.max(1,pos);
            int offset=k*pitch;
            for(int j=0;j<pitch;j++) grad[offset+j]/=denom;
        }
        // Return dLoss/dFeature for eventual upstream CNN autodiff integration.
        // At iteration 8 this gradient is calculated, NOT yet consumed by YOLOX.
        double[][] featureGrads=new double[examples.size()][weights.features];
        for(int row=0;row<examples.size();row++) {
            double[] raw=outputGradients[row];
            for(int k=0;k<raw.length;k++) {
                double scale=raw[k]/(k==4?n:Math.max(1,pos));
                int offset=k*pitch;
                for(int j=0;j<weights.features;j++) featureGrads[row][j]+=scale*weights.values[offset+j];
            }
        }
        Loss loss=new Loss(hyper.objectnessWeight*objLoss/n +
                        (hyper.classWeight*clsLoss+hyper.boxWeight*boxLoss)/Math.max(1,pos),
                        boxLoss/Math.max(1,pos),objLoss/n,clsLoss/Math.max(1,pos),pos,neg);
        finite(loss.total,"total loss");
        for(double x:grad) finite(x,"gradient");
        for(double[] row:featureGrads)for(double x:row)finite(x,"feature gradient");
        return new BatchGradient(loss,grad,featureGrads);
    }

    /** AdamW state with moments; evaluate() never updates it. */
    public static final class Optimizer {
        private long step;
        private final double[] first,second;
        public Optimizer(Parameters p) {
            Objects.requireNonNull(p);
            first=new double[p.parameterCount()];second=first.clone();
        }
        private Optimizer(long step,double[] first,double[] second) {
            if(step<0 || first.length!=second.length) throw new IllegalArgumentException("Bad optimizer");
            this.step=step;this.first=first.clone();this.second=second.clone();
            for(double v:this.first) finite(v,"moment");
            for(double v:this.second) {finite(v,"second moment");if(v<0)throw new IllegalArgumentException("Negative variance");}
        }
        public long step() {return step;}
        public double[] firstMoments() {return first.clone();}
        public double[] secondMoments() {return second.clone();}
    }
    public static StepResult trainBatch(Parameters weights, Optimizer optimizer,
                                        List<Example> examples,Hyper hyper) {
        Objects.requireNonNull(weights);Objects.requireNonNull(optimizer);Objects.requireNonNull(hyper);
        if(weights.parameterCount()!=optimizer.first.length) throw new IllegalArgumentException("Optimizer shape mismatch");
        BatchGradient batch=differentiate(weights,examples,hyper);
        double[] gradient=batch.gradient();
        double sum=0;
        for(double g:gradient) sum+=g*g;
        double norm=Math.sqrt(sum);
        finite(norm,"gradient norm");
        double ratio=norm>hyper.maxGradientNorm ? hyper.maxGradientNorm/norm : 1.0;
        if(optimizer.step==Long.MAX_VALUE) throw new IllegalStateException("Adam step overflow");
        long nextStep=optimizer.step+1;
        double correct1=-Math.expm1(nextStep*Math.log(hyper.beta1==0?Double.MIN_VALUE:hyper.beta1));
        double correct2=-Math.expm1(nextStep*Math.log(hyper.beta2==0?Double.MIN_VALUE:hyper.beta2));
        double[] newWeights=weights.copyValues();
        double[] nextM=optimizer.first.clone(),nextV=optimizer.second.clone();
        for(int i=0;i<gradient.length;i++) {
            double g=gradient[i]*ratio;
            nextM[i]=hyper.beta1*nextM[i]+(1-hyper.beta1)*g;
            nextV[i]=hyper.beta2*nextV[i]+(1-hyper.beta2)*g*g;
            double mHat=nextM[i]/correct1, vHat=nextV[i]/correct2;
            // AdamW: decoupled weight decay, not added to the gradient moments.
            newWeights[i]=newWeights[i]*(1-hyper.learningRate*hyper.weightDecay)-
                hyper.learningRate*mHat/(Math.sqrt(vHat)+hyper.epsilon);
            finite(newWeights[i],"new weight");
        }
        // Commit moments only after every updated parameter has passed validation.
        System.arraycopy(nextM,0,optimizer.first,0,nextM.length);
        System.arraycopy(nextV,0,optimizer.second,0,nextV.length);
        optimizer.step=nextStep;
        return new StepResult(weights.withValues(newWeights),batch.loss(),nextStep,norm);
    }
    public static Loss evaluate(Parameters weights,List<Example> batch,Hyper hyper) {
        return differentiate(weights,batch,hyper).loss();
    }

    /** A reference-only checkpoint; intentionally NOT compatible with ONNX YOLOX. */
    public record Restored(Parameters parameters,Optimizer optimizer,String classMapSha256) {}

    /**
     * Iteration 10: append-only class expansion for the CPU REFERENCE head.
     * The five non-class output rows and every existing class row retain their
     * weights and AdamW moments bit-for-bit. New class channels are initialized
     * deterministically; the global Adam step is preserved, never reset.
     * This does NOT migrate ONNX YOLOX backbone/neck or commercial weights.
     */
    public static Restored appendClasses(Restored prior,int totalClasses,String newClassMapHash,long seed) {
        Objects.requireNonNull(prior,"prior");
        if(newClassMapHash==null || !newClassMapHash.matches("[0-9a-f]{64}"))
            throw new IllegalArgumentException("Invalid new class-map fingerprint");
        Parameters old=prior.parameters();
        if(totalClasses<=old.classes() || totalClasses>MAX_CLASSES)
            throw new IllegalArgumentException("Class expansion must be strictly append-only");
        Parameters created=new Parameters(old.features(),totalClasses,seed);
        double[] w=created.copyValues(),m=new double[w.length],v=new double[w.length];
        int count=old.parameterCount();
        System.arraycopy(old.values,0,w,0,count);
        if(prior.optimizer().first.length!=count || prior.optimizer().second.length!=count)
            throw new IllegalArgumentException("Invalid previous optimizer state");
        System.arraycopy(prior.optimizer().first,0,m,0,count);
        System.arraycopy(prior.optimizer().second,0,v,0,count);
        // Newly appended class logits should start conservative to limit false positives.
        int pitch=old.features()+1;
        for(int cls=old.classes();cls<totalClasses;cls++)w[(5+cls)*pitch+old.features()]=-4.0;
        return new Restored(new Parameters(old.features(),totalClasses,w),
                new Optimizer(prior.optimizer().step,m,v),newClassMapHash);
    }

    public static void saveCheckpoint(Path destination,Parameters weights,Optimizer optimizer,
                                      String classMapSha256) throws IOException {
        Objects.requireNonNull(destination);Objects.requireNonNull(weights);Objects.requireNonNull(optimizer);
        if(optimizer.first.length!=weights.parameterCount() ||
           classMapSha256==null || !classMapSha256.matches("[0-9a-f]{64}"))
            throw new IllegalArgumentException("Invalid checkpoint metadata");
        Path target=destination.toAbsolutePath().normalize();
        Path parent=target.getParent();
        if(parent==null || !Files.isDirectory(parent,LinkOption.NOFOLLOW_LINKS) || Files.isSymbolicLink(parent)
           || Files.exists(target,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Checkpoint destination must not exist and parent must be regular");
        ByteArrayOutputStream raw=new ByteArrayOutputStream();
        try(DataOutputStream out=new DataOutputStream(raw)) {
            out.writeInt(MAGIC);out.writeInt(SERIAL_VERSION);
            out.writeUTF(FORMAT);out.writeUTF(classMapSha256);
            out.writeInt(weights.features);out.writeInt(weights.classes);out.writeLong(optimizer.step);
            for(double v:weights.values)out.writeDouble(v);
            for(double v:optimizer.first)out.writeDouble(v);
            for(double v:optimizer.second)out.writeDouble(v);
        }
        byte[] payload=raw.toByteArray();
        byte[] checksum=digest(payload);
        Path stage=Files.createTempFile(parent,".kai-yolox-head-",".tmp");
        try {
            try(DataOutputStream out=new DataOutputStream(Files.newOutputStream(stage))) {
                out.writeInt(payload.length);out.write(payload);out.write(checksum);
            }
            if(Files.exists(target,LinkOption.NOFOLLOW_LINKS))throw new IOException("Checkpoint already exists");
            try{Files.move(stage,target,StandardCopyOption.ATOMIC_MOVE);}
            catch(AtomicMoveNotSupportedException ex){Files.move(stage,target);}
        } finally {Files.deleteIfExists(stage);}
    }
    public static Restored loadCheckpoint(Path file,String expectedClassMapSha256) throws IOException {
        Objects.requireNonNull(file);
        if(Files.isSymbolicLink(file) || !Files.isRegularFile(file,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Checkpoint missing or symlinked");
        long fileSize=Files.size(file);
        if(fileSize<64 || fileSize>(long)MAX_PARAMS*24+4096)
            throw new IOException("Checkpoint size invalid");
        try(DataInputStream input=new DataInputStream(Files.newInputStream(file))) {
            int length=input.readInt();
            if(length<32 || length+36L!=fileSize) throw new IOException("Checkpoint length mismatch");
            byte[] payload=input.readNBytes(length),actual=input.readNBytes(32);
            if(!MessageDigest.isEqual(digest(payload),actual))throw new IOException("Checkpoint SHA-256 mismatch");
            try(DataInputStream in=new DataInputStream(new ByteArrayInputStream(payload))) {
                if(in.readInt()!=MAGIC || in.readInt()!=SERIAL_VERSION || !FORMAT.equals(in.readUTF()))
                    throw new IOException("Invalid checkpoint header");
                String classHash=in.readUTF();
                if(!classHash.matches("[0-9a-f]{64}") ||
                   expectedClassMapSha256!=null && !classHash.equals(expectedClassMapSha256))
                    throw new IOException("Class map fingerprint differs");
                int features=in.readInt(),classes=in.readInt();long step=in.readLong();
                long count=(long)(features+1)*(classes+5);
                if(features<1 || features>MAX_FEATURES || classes<1 || classes>MAX_CLASSES ||
                   count>MAX_PARAMS || step<0 || (long)in.available()!=count*24)
                    throw new IOException("Invalid checkpoint shapes");
                double[] w=new double[(int)count],m=new double[w.length],v=new double[w.length];
                for(int i=0;i<w.length;i++)w[i]=in.readDouble();
                for(int i=0;i<m.length;i++)m[i]=in.readDouble();
                for(int i=0;i<v.length;i++)v[i]=in.readDouble();
                try{return new Restored(new Parameters(features,classes,w),new Optimizer(step,m,v),classHash);}
                catch(IllegalArgumentException ex){throw new IOException("Corrupt checkpoint parameters",ex);}
            }
        }
    }
    private static byte[] digest(byte[] in) {
        try{return MessageDigest.getInstance("SHA-256").digest(in);}
        catch(NoSuchAlgorithmException e){throw new IllegalStateException(e);}
    }
}
