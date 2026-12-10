package cl.mc3d.kai.vision.learning;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Random;
import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;
import java.util.Iterator;

/**
 * Iteration 9/14: genuine image-to-loss-to-gradient-to-weight CPU training
 * bridge. A small trainable two-convolution FEATURE ADAPTER feeds the existing
 * decoupled linear reference head. It is NOT CSPDarknet/PAN/YOLOX's original
 * convolutional detection head, and its checkpoint CANNOT replace YOLOX ONNX.
 * The explicit CUDA contract fails closed: a physical CUDA trainer is NOT
 * implemented/certified. No CSF, Python, Marqo, JNI or native dependencies.
 *
 * Images are letterboxed top-left as in KAI's existing YOLOX preprocess, and
 * all positive/negative spatial grid cells contribute to the head objective.
 * Matching is center-cell only; collisions reject rather than corrupt labels.
 */
public final class KAIYoloXImageTrainingBridge {
    public static final String FORMAT = "KAI-IMAGE-TRAINABLE-ADAPTER-1";
    private static final int MAGIC = 0x4b593932; // KY92
    private static final int MAX_CHECKPOINT = 8_000_000;
    private KAIYoloXImageTrainingBridge() {}

    public enum Device {CPU_ONLY, CUDA_ONLY, PREFER_CUDA_WITH_CPU_FALLBACK}
    public record Execution(Device requested,String actual,String reason) {}
    public static Execution selectDevice(Device request) {
        Objects.requireNonNull(request,"device");
        if(request==Device.CUDA_ONLY)throw new UnsupportedOperationException(
                "Phoenix CUDA convolution backward/update is not implemented; refusing GPU_ONLY");
        if(request==Device.PREFER_CUDA_WITH_CPU_FALLBACK)
            return new Execution(request,"CPU","CUDA trainer unavailable; explicit CPU fallback");
        return new Execution(request,"CPU","CPU reference only");
    }

    public record Configuration(int canvas,int stride,int channels,
                                KAIYoloXHeadTrainingCore.Hyper hyper,Device device) {
        public Configuration {
            if(canvas<16 || canvas>256 || stride<2 || stride>64 || canvas%stride!=0 ||
               channels<2 || channels>32 || canvas/stride>64) throw new IllegalArgumentException("Invalid training grid");
            Objects.requireNonNull(hyper,"hyper");
            Objects.requireNonNull(device,"device");
            selectDevice(device); // fail closed for unsupported explicit GPU
        }
        public static Configuration smallCpu() {
            return new Configuration(64,8,4,KAIYoloXHeadTrainingCore.Hyper.defaults(),Device.CPU_ONLY);
        }
    }
    public record Metrics(double meanLoss,double box,double objectness,double classification,
                          int images,int positiveCells,int negativeCells,long updates,String device) {}

    // Tensor layout: conv1 [out, RGB, ky, kx], bias1[out],
    // conv2 [out, in, ky, kx], bias2[out]. Both have same padding and leaky-ReLU.
    private static int count(int h) {return h*27+h+h*h*9+h;}
    private static int c1(int out,int in,int y,int x) {return out*27+in*9+y*3+x;}
    private static int b1(int h,int out) {return h*27+out;}
    private static int c2(int h,int out,int in,int y,int x) {
        return h*28+out*h*9+in*9+y*3+x;
    }
    private static int b2(int h,int out) {return h*28+h*h*9+out;}
    private static double activation(double z) {return z>=0?z:0.1*z;}
    private static double slope(double z) {return z>=0?1:0.1;}
    private static void finite(double x,String what) {
        if(!Double.isFinite(x))throw new IllegalArgumentException("Nonfinite "+what);
    }
    private static byte[] sha(byte[] data) {
        try {return MessageDigest.getInstance("SHA-256").digest(data);}
        catch(NoSuchAlgorithmException e){throw new IllegalStateException(e);}
    }
    private static String hex(byte[] data) {return java.util.HexFormat.of().formatHex(sha(data));}

    private record Source(double[][][] input,int width,int height,
                          KAIYoloXFrozenDatasetReader.Sample projected) {}
    /** Decoder validates the image size against signed dataset metadata. */
    private static Source read(KAIYoloXFrozenDatasetReader.Sample sample,Configuration cfg) throws IOException {
        if(!Files.isRegularFile(sample.image(),LinkOption.NOFOLLOW_LINKS) ||
                Files.isSymbolicLink(sample.image()) || Files.size(sample.image())>40_000_000)
            throw new IOException("Unsafe training image");
        // Check encoded dimensions BEFORE allocating a decoded raster.
        BufferedImage image;
        try(ImageInputStream stream=ImageIO.createImageInputStream(sample.image().toFile())) {
            if(stream==null)throw new IOException("Cannot read image stream");
            Iterator<ImageReader> readers=ImageIO.getImageReaders(stream);
            if(!readers.hasNext())throw new IOException("Unsupported image format");
            ImageReader reader=readers.next();
            try {
                reader.setInput(stream,true,true);
                int iw=reader.getWidth(0),ih=reader.getHeight(0);
                if(iw!=sample.imageWidth() || ih!=sample.imageHeight() || iw>8192 || ih>8192 ||
                   (long)iw*ih>16_000_000)throw new IOException("Image dimensions differ from signed dataset metadata");
                image=reader.read(0);
            } finally {reader.dispose();}
        }
        if(image==null)throw new IOException("Invalid decoded training image");
        int canvas=cfg.canvas(), stride=cfg.stride(), side=canvas/stride;
        double scale=Math.min((double)canvas/image.getWidth(),(double)canvas/image.getHeight());
        int nw=Math.max(1,Math.min(canvas,(int)Math.round(image.getWidth()*scale)));
        int nh=Math.max(1,Math.min(canvas,(int)Math.round(image.getHeight()*scale)));
        BufferedImage letter=new BufferedImage(canvas,canvas,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=letter.createGraphics();
        try {
            g.setColor(new Color(114,114,114));g.fillRect(0,0,canvas,canvas);
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(image,0,0,nw,nh,null);
        }finally{g.dispose();}
        // Pool RGB channels within each fixed stride cell, using real decoded pixels.
        double[][][] pooled=new double[side][side][3];
        for(int py=0;py<canvas;py++)for(int px=0;px<canvas;px++) {
            int rgb=letter.getRGB(px,py);double[] p=pooled[py/stride][px/stride];
            p[0]+=((rgb>>>16)&255)/255.0/(stride*stride);
            p[1]+=((rgb>>>8)&255)/255.0/(stride*stride);
            p[2]+=(rgb&255)/255.0/(stride*stride);
        }
        List<KAIYoloXFrozenDatasetReader.Label> resized=new ArrayList<>();
        for(var l:sample.labels()) {
            double cx=l.cx()*nw/canvas,cy=l.cy()*nh/canvas;
            double w=l.width()*nw/canvas,h=l.height()*nh/canvas;
            resized.add(new KAIYoloXFrozenDatasetReader.Label(l.classId(),cx,cy,w,h));
        }
        var projected=new KAIYoloXFrozenDatasetReader.Sample(sample.id(),sample.split(),sample.image(),
               canvas,canvas,resized,sample.synthetic(),sample.groupId());
        return new Source(pooled,side,side,projected);
    }
    private record Cache(double[][][] input,double[][][] z1,double[][][] a1,
                         double[][][] z2,double[][][] feature,
                         List<KAIYoloXHeadTrainingCore.Example> examples) {}
    private static Cache forward(Source source,Configuration cfg,double[] w) {
        int n=source.width,h=cfg.channels(),stride=cfg.stride();
        double[][][] z1=new double[n][n][h],a1=new double[n][n][h];
        double[][][] z2=new double[n][n][h],feat=new double[n][n][h];
        for(int y=0;y<n;y++)for(int x=0;x<n;x++)for(int o=0;o<h;o++) {
            double sum=w[b1(h,o)];
            for(int c=0;c<3;c++)for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++) {
                int iy=y+ky-1,ix=x+kx-1;
                if(iy>=0&&iy<n&&ix>=0&&ix<n)sum+=w[c1(o,c,ky,kx)]*source.input[iy][ix][c];
            }
            z1[y][x][o]=sum;a1[y][x][o]=activation(sum);
        }
        for(int y=0;y<n;y++)for(int x=0;x<n;x++)for(int o=0;o<h;o++) {
            double sum=w[b2(h,o)];
            for(int c=0;c<h;c++)for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++) {
                int iy=y+ky-1,ix=x+kx-1;
                if(iy>=0&&iy<n&&ix>=0&&ix<n)sum+=w[c2(h,o,c,ky,kx)]*a1[iy][ix][c];
            }
            z2[y][x][o]=sum;feat[y][x][o]=activation(sum);
        }
        List<KAIYoloXFrozenDatasetReader.GridFeature> cells=new ArrayList<>(n*n);
        for(int y=0;y<n;y++)for(int x=0;x<n;x++)
            cells.add(new KAIYoloXFrozenDatasetReader.GridFeature(x,y,stride,feat[y][x]));
        var examples=KAIYoloXFrozenDatasetReader.centerCellAssignments(source.projected,cells);
        return new Cache(source.input,z1,a1,z2,feat,examples);
    }
    private static double[] backward(Configuration cfg,double[] w,Cache cache,double[][] featureGrad) {
        int n=cache.input.length,h=cfg.channels();
        if(featureGrad.length!=n*n)throw new IllegalStateException("Head feature gradient cells mismatch");
        double[] gw=new double[w.length];double[][][] ga1=new double[n][n][h];
        int row=0;
        for(int y=0;y<n;y++)for(int x=0;x<n;x++) {
            for(int o=0;o<h;o++) {
                double grad=featureGrad[row][o]*slope(cache.z2[y][x][o]);
                gw[b2(h,o)]+=grad;
                for(int c=0;c<h;c++)for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++) {
                    int iy=y+ky-1,ix=x+kx-1;
                    if(iy>=0&&iy<n&&ix>=0&&ix<n) {
                        int wi=c2(h,o,c,ky,kx);
                        gw[wi]+=grad*cache.a1[iy][ix][c];
                        ga1[iy][ix][c]+=grad*w[wi];
                    }
                }
            }
            row++;
        }
        for(int y=0;y<n;y++)for(int x=0;x<n;x++)for(int o=0;o<h;o++) {
            double grad=ga1[y][x][o]*slope(cache.z1[y][x][o]);
            gw[b1(h,o)]+=grad;
            for(int c=0;c<3;c++)for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++) {
                int iy=y+ky-1,ix=x+kx-1;
                if(iy>=0&&iy<n&&ix>=0&&ix<n)gw[c1(o,c,ky,kx)]+=grad*cache.input[iy][ix][c];
            }
        }
        for(double g:gw)finite(g,"convolution gradient");
        return gw;
    }

    /** Trainable CPU adapter; it deliberately never touches original YOLOX/ONNX weights. */
    public static final class Session {
        private final Configuration cfg;
        private final KAIYoloXFrozenDatasetReader.Bundle source;
        private final String classSha;
        private final Execution execution;
        private double[] conv,first,second;
        private KAIYoloXHeadTrainingCore.Parameters head;
        private KAIYoloXHeadTrainingCore.Optimizer headOptimizer;
        private long step;
        public Session(KAIYoloXFrozenDatasetReader.Bundle bundle,Configuration config,long seed) {
            this.source=Objects.requireNonNull(bundle);this.cfg=Objects.requireNonNull(config);
            classSha=bundle.classMapSha256();execution=selectDevice(cfg.device());
            conv=new double[count(cfg.channels())];Random random=new Random(seed);
            for(int i=0;i<conv.length;i++)conv[i]=random.nextGaussian()*0.03;
            first=new double[conv.length];second=new double[conv.length];
            head=new KAIYoloXHeadTrainingCore.Parameters(cfg.channels(),bundle.classes().classes().size(),seed+1);
            headOptimizer=new KAIYoloXHeadTrainingCore.Optimizer(head);
        }
        private Session(KAIYoloXFrozenDatasetReader.Bundle bundle,Configuration cfg,
                        double[] conv,double[] first,double[] second,long step,
                        KAIYoloXHeadTrainingCore.Restored restored) {
            this.source=Objects.requireNonNull(bundle);this.cfg=cfg;this.classSha=bundle.classMapSha256();this.execution=selectDevice(cfg.device());
            this.conv=conv;this.first=first;this.second=second;this.step=step;
            head=restored.parameters();headOptimizer=restored.optimizer();
            if(head.features()!=cfg.channels() || head.classes()!=bundle.classes().classes().size() ||
               step!=headOptimizer.step())throw new IllegalArgumentException("Checkpoint shapes/step differ");
        }
        /** Resume the reference image trainer on an append-only class map. No ONNX edits. */
        public static Session expand(Path oldCheckpoint,KAIYoloXFrozenDatasetReader.Bundle previous,
                                     KAIYoloXFrozenDatasetReader.Bundle next,long seed) throws IOException {
            KAIYoloXIncrementalLearning.validate(previous,next);
            Session original=load(oldCheckpoint,previous);
            var head=KAIYoloXHeadTrainingCore.appendClasses(
                    new KAIYoloXHeadTrainingCore.Restored(original.head,original.headOptimizer,
                                                           previous.classMapSha256()),
                    next.classes().classes().size(),next.classMapSha256(),seed);
            return new Session(next,original.cfg,original.conv.clone(),original.first.clone(),
                               original.second.clone(),original.step,head);
        }
        /** Validation subset is immutable, data reverified; does not update parameters. */
        public double validationLoss(KAIYoloXFrozenDatasetReader.Bundle bundle,List<String> ids) throws IOException {
            recheck(bundle);Objects.requireNonNull(ids,"ids");
            if(ids.isEmpty())throw new IllegalArgumentException("Empty holdout selection");
            java.util.Set<String> uniq=new java.util.HashSet<>();double loss=0;
            for(String id:ids) {
                if(!uniq.add(id))throw new IllegalArgumentException("Duplicate holdout ID");
                KAIYoloXFrozenDatasetReader.Sample item=bundle.forSplit(
                  KAIYoloXFrozenDatasetReader.Split.VALIDATION).stream()
                  .filter(s->s.id().equals(id)).findFirst()
                  .orElseThrow(()->new IllegalArgumentException("Not a validation sample: "+id));
                loss+=loss(item);
            }
            return loss/ids.size();
        }
        public long steps(){return step;}
        public Execution execution(){return execution;}
        public double[] convWeights(){return conv.clone();}
        public double[] headWeights(){return head.copyValues();}
        private void requireSameBundle(KAIYoloXFrozenDatasetReader.Bundle b) {
            if(!classSha.equals(b.classMapSha256()) || head.classes()!=b.classes().classes().size())
                throw new IllegalArgumentException("Class map mismatch");
        }
        private void recheck(KAIYoloXFrozenDatasetReader.Bundle b) throws IOException {
            requireSameBundle(b);
            var fresh=KAIYoloXFrozenDatasetReader.open(b.root());
            if(fresh.sourceRevision()!=b.sourceRevision() ||
               !fresh.classMapSha256().equals(b.classMapSha256()) ||
               !fresh.samples().equals(b.samples()))
                throw new IOException("Frozen dataset changed since session opened");
        }
        private record Diff(KAIYoloXHeadTrainingCore.BatchGradient head,double[] convGrad) {}
        private Diff differentiate(KAIYoloXFrozenDatasetReader.Sample sample) throws IOException {
            Source src=read(sample,cfg);
            Cache cache=forward(src,cfg,conv);
            var d=KAIYoloXHeadTrainingCore.differentiate(head,cache.examples,cfg.hyper());
            return new Diff(d,backward(cfg,conv,cache,d.featureGradients()));
        }
        /** Numerical gradient testing: copies the current model's analytical dLoss/dConv. */
        public double[] convGradient(KAIYoloXFrozenDatasetReader.Sample s) throws IOException {
            return differentiate(s).convGrad.clone();
        }
        public double loss(KAIYoloXFrozenDatasetReader.Sample s) throws IOException {
            return lossWith(s,conv);
        }
        private double lossWith(KAIYoloXFrozenDatasetReader.Sample s,double[] weights) throws IOException {
            return KAIYoloXHeadTrainingCore.evaluate(head,forward(read(s,cfg),cfg,weights).examples,cfg.hyper()).total();
        }
        /** Nonmutating central difference useful for convolution gradient certification. */
        public double finiteDifferenceConv(KAIYoloXFrozenDatasetReader.Sample s,int index,double eps) throws IOException {
            if(index<0 || index>=conv.length || !Double.isFinite(eps) || eps<=0 || eps>0.01)
                throw new IllegalArgumentException("Bad finite difference arguments");
            double[] changed=conv.clone();changed[index]+=eps;
            double higher=lossWith(s,changed);changed[index]-=2*eps;
            return (higher-lossWith(s,changed))/(2*eps);
        }
        /** Train ONLY explicitly supplied TRAIN sample, never a holdout sample. */
        public double train(KAIYoloXFrozenDatasetReader.Sample sample) throws IOException {
            recheck(source);
            if(!source.forSplit(KAIYoloXFrozenDatasetReader.Split.TRAIN).contains(sample))
                throw new IllegalArgumentException("Sample is not in the verified TRAIN split");
            return trainVerified(sample);
        }
        private double trainVerified(KAIYoloXFrozenDatasetReader.Sample sample) throws IOException {
            if(sample.split()!=KAIYoloXFrozenDatasetReader.Split.TRAIN)
                throw new IllegalArgumentException("Refusing optimizer on validation/test split");
            Source src=read(sample,cfg);
            Cache cache=forward(src,cfg,conv);
            var gradient=KAIYoloXHeadTrainingCore.differentiate(head,cache.examples,cfg.hyper());
            double[] cg=backward(cfg,conv,cache,gradient.featureGradients());
            // Both branches are differentiated at the SAME pre-step weights.
            var headStep=KAIYoloXHeadTrainingCore.trainBatch(head,headOptimizer,cache.examples,cfg.hyper());
            long next=step+1;if(next<1)throw new IllegalStateException("Step overflow");
            double norm=0;for(double v:cg)norm+=v*v;
            norm=Math.sqrt(norm);finite(norm,"CNN gradient norm");
            double ratio=norm>cfg.hyper().maxGradientNorm()?cfg.hyper().maxGradientNorm()/norm:1;
            double b1=cfg.hyper().beta1(),b2=cfg.hyper().beta2(),rate=cfg.hyper().learningRate();
            double correct1=1-Math.pow(b1,next),correct2=1-Math.pow(b2,next);
            double[] newConv=conv.clone(),newFirst=first.clone(),newSecond=second.clone();
            for(int i=0;i<cg.length;i++) {
                double g=cg[i]*ratio;
                newFirst[i]=b1*newFirst[i]+(1-b1)*g;
                newSecond[i]=b2*newSecond[i]+(1-b2)*g*g;
                double updated=conv[i]*(1-rate*cfg.hyper().weightDecay())-
                  rate*(newFirst[i]/correct1)/(Math.sqrt(newSecond[i]/correct2)+cfg.hyper().epsilon());
                finite(updated,"updated convolution");newConv[i]=updated;
            }
            conv=newConv;first=newFirst;second=newSecond;
            head=headStep.parameters();step=next;
            return gradient.loss().total();
        }
        /** Integrity is RECHECKED before each train/evaluation pass. No fake features. */
        public Metrics runSplit(KAIYoloXFrozenDatasetReader.Bundle b,
                                KAIYoloXFrozenDatasetReader.Split split,boolean train) throws IOException {
            Objects.requireNonNull(split);recheck(b);
            if(train&&split!=KAIYoloXFrozenDatasetReader.Split.TRAIN)
                throw new IllegalArgumentException("Refusing holdout optimization");
            List<KAIYoloXFrozenDatasetReader.Sample> samples=b.forSplit(split);
            if(samples.isEmpty())throw new IllegalArgumentException("Empty requested split");
            double loss=0,box=0,obj=0,cls=0;int positive=0,negative=0;
            for(var s:samples) {
                // Using the actual features and boxes for loss AND gradient.
                var cache=forward(read(s,cfg),cfg,conv);
                var value=KAIYoloXHeadTrainingCore.evaluate(head,cache.examples,cfg.hyper());
                if(train)trainVerified(s);
                loss+=value.total();box+=value.box();obj+=value.objectness();cls+=value.classification();
                positive+=value.positives();negative+=value.negatives();
            }
            return new Metrics(loss/samples.size(),box/samples.size(),obj/samples.size(),
                    cls/samples.size(),samples.size(),positive,negative,step,execution.actual());
        }
        /** Saves a separate, non-ONNX, binding-verified adapter+head checkpoint. */
        public void save(Path target) throws IOException {
            Path output=target.toAbsolutePath().normalize();Path parent=output.getParent();
            if(parent==null || !Files.isDirectory(parent,LinkOption.NOFOLLOW_LINKS) ||
               Files.isSymbolicLink(parent) || Files.exists(output,LinkOption.NOFOLLOW_LINKS))
                throw new IOException("Checkpoint destination unavailable");
            Path stage=Files.createTempDirectory(parent,".kai-image-training-");
            try {
                Path headPath=stage.resolve("head.kaiyolohead");
                KAIYoloXHeadTrainingCore.saveCheckpoint(headPath,head,headOptimizer,classSha);
                byte[] headBytes=Files.readAllBytes(headPath);
                ByteArrayOutputStream buffer=new ByteArrayOutputStream();
                try(var d=new DataOutputStream(buffer)) {
                    d.writeInt(MAGIC);d.writeUTF(FORMAT);d.writeUTF(classSha);
                    d.writeInt(cfg.canvas());d.writeInt(cfg.stride());d.writeInt(cfg.channels());
                    var h=cfg.hyper();
                    for(double x:new double[]{h.learningRate(),h.beta1(),h.beta2(),h.epsilon(),h.weightDecay(),
                              h.maxGradientNorm(),h.boxWeight(),h.objectnessWeight(),h.classWeight()})d.writeDouble(x);
                    d.writeLong(step);d.writeInt(conv.length);d.write(sha(headBytes));
                    for(double[] ar:new double[][]{conv,first,second})for(double x:ar)d.writeDouble(x);
                }
                byte[] bytes=buffer.toByteArray();
                try(var d=new DataOutputStream(Files.newOutputStream(stage.resolve("adapter.kaiyolocnn")))) {
                    d.writeInt(bytes.length);d.write(bytes);d.write(sha(bytes));
                }
                try{Files.move(stage,output,StandardCopyOption.ATOMIC_MOVE);}
                catch(AtomicMoveNotSupportedException ex){Files.move(stage,output);}
            }finally{
                if(Files.exists(stage)) {
                    try(var listing=Files.list(stage)) {for(Path p:listing.toList())Files.deleteIfExists(p);}
                    Files.deleteIfExists(stage);
                }
            }
        }
        public static Session load(Path source,KAIYoloXFrozenDatasetReader.Bundle bundle) throws IOException {
            if(!Files.isDirectory(source,LinkOption.NOFOLLOW_LINKS) || Files.isSymbolicLink(source))
                throw new IOException("Checkpoint directory missing/symlinked");
            Path cnn=source.resolve("adapter.kaiyolocnn"),hd=source.resolve("head.kaiyolohead");
            if(Files.isSymbolicLink(cnn)||Files.isSymbolicLink(hd)||!Files.isRegularFile(cnn)||!Files.isRegularFile(hd)||
               Files.size(cnn)>MAX_CHECKPOINT)throw new IOException("Checkpoint files missing/unsafe");
            try(var in=new DataInputStream(Files.newInputStream(cnn))) {
                int len=in.readInt();if(len<64 || len>MAX_CHECKPOINT || Files.size(cnn)!=len+36L)
                    throw new IOException("Adapter checkpoint length invalid");
                byte[] payload=in.readNBytes(len),digest=in.readNBytes(32);
                if(!MessageDigest.isEqual(sha(payload),digest))throw new IOException("CNN checkpoint checksum mismatch");
                try(var data=new DataInputStream(new ByteArrayInputStream(payload))) {
                    if(data.readInt()!=MAGIC || !FORMAT.equals(data.readUTF()) ||
                       !bundle.classMapSha256().equals(data.readUTF()))
                        throw new IOException("Adapter or class map mismatch");
                    int canvas=data.readInt(),stride=data.readInt(),channels=data.readInt();
                    double[] v=new double[9];for(int i=0;i<v.length;i++)v[i]=data.readDouble();
                    KAIYoloXHeadTrainingCore.Hyper h=new KAIYoloXHeadTrainingCore.Hyper(
                        v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8]);
                    Configuration cfg=new Configuration(canvas,stride,channels,h,Device.CPU_ONLY);
                    long step=data.readLong();int size=data.readInt();
                    if(size!=count(channels)||step<0 || data.available()!=32+size*24)
                        throw new IOException("Bad CNN shape/step");
                    byte[] headHash=data.readNBytes(32);
                    if(!MessageDigest.isEqual(headHash,sha(Files.readAllBytes(hd))))
                        throw new IOException("Head and convolution checkpoints do not belong together");
                    double[][] ar=new double[3][size];
                    for(double[] arr:ar)for(int i=0;i<arr.length;i++) {
                        arr[i]=data.readDouble();finite(arr[i],"checkpoint parameter");
                    }
                    for(double moment:ar[2])if(moment<0)throw new IOException("Invalid second moments");
                    var head=KAIYoloXHeadTrainingCore.loadCheckpoint(hd,bundle.classMapSha256());
                    try{return new Session(bundle,cfg,ar[0],ar[1],ar[2],step,head);}
                    catch(IllegalArgumentException ex){throw new IOException("Invalid checkpoint state",ex);}
                }
            } catch(IllegalArgumentException ex){throw new IOException("Invalid checkpoint hyperparameters",ex);}
        }
    }
}
