package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.List;


import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

/**
 * Iteration 9: coordinated, transactional AdamW for a verified, explicitly
 * selected ONNX trainable-subgraph. The source ONNX is NEVER modified.
 * A proposal cannot be installed without an iteration-10 retention verdict.
 */
public final class KAIYoloXProductiveGraphOptimizer {
    private KAIYoloXProductiveGraphOptimizer() {}
    public record LayerSpec(KAIYoloXTrainableConvolution.Spec spec,float[] weight,float[] bias) {
        public LayerSpec {
            Objects.requireNonNull(spec);
            weight=weight.clone();bias=bias.clone();
            if(weight.length!=spec.weightCount()||bias.length!=spec.outChannels())throw new IllegalArgumentException("Layer shape mismatch");
            finite(weight);finite(bias);
        }
        @Override public float[] weight(){return weight.clone();}
        @Override public float[] bias(){return bias.clone();}
    }
    /** Immutable to callers; returns defensive copies of all arrays. */
    public record Layer(KAIYoloXTrainableConvolution.Spec spec,float[] weight,float[] bias,
                        float[] mw,float[] vw,float[] mb,float[] vb) {
        public Layer {
            Objects.requireNonNull(spec);
            weight=weight.clone();bias=bias.clone();mw=mw.clone();vw=vw.clone();mb=mb.clone();vb=vb.clone();
            if(weight.length!=spec.weightCount()||mw.length!=weight.length||vw.length!=weight.length||
                    bias.length!=spec.outChannels()||mb.length!=bias.length||vb.length!=bias.length)
                throw new IllegalArgumentException("Optimizer state shape mismatch");
            finite(weight);finite(bias);finite(mw);finite(vw);finite(mb);finite(vb);
        }
        @Override public float[] weight(){return weight.clone();}
        @Override public float[] bias(){return bias.clone();}
        @Override public float[] mw(){return mw.clone();}
        @Override public float[] vw(){return vw.clone();}
        @Override public float[] mb(){return mb.clone();}
        @Override public float[] vb(){return vb.clone();}
    }
    public record State(String onnxSha256,String classMapSha256,long revision,Map<String,Layer> layers,String digest){
        public State {
            requireSha(onnxSha256);requireSha(classMapSha256);
            if(revision<0||layers==null||layers.isEmpty()||layers.size()>512)throw new IllegalArgumentException("Invalid optimizer state");
            layers=Collections.unmodifiableMap(new TreeMap<>(layers));
            if(layers.containsValue(null))throw new IllegalArgumentException("Missing layer");
            for(String name:layers.keySet())if(name.isBlank())throw new IllegalArgumentException("Empty output tensor");
            String expected=fingerprint(onnxSha256,classMapSha256,revision,layers);
            if(digest==null||!expected.equals(digest))throw new IllegalArgumentException("Tampered optimizer state digest");
        }
    }
    public record Candidate(State state,String baseDigest,long baseRevision,double gradientNorm,double appliedClip){
        public Candidate {
            Objects.requireNonNull(state);requireSha(baseDigest);
            if(baseRevision<0||state.revision()!=baseRevision+1||!Double.isFinite(gradientNorm)||gradientNorm<0||
                    !Double.isFinite(appliedClip)||appliedClip<=0||appliedClip>1)throw new IllegalArgumentException("Invalid training candidate");
        }
    }
    public static final class Session {
        private State current;
        public Session(String originalOnnxSha256,String classMapSha256,Map<String,LayerSpec> selected){
            requireSha(originalOnnxSha256);requireSha(classMapSha256);
            if(selected==null||selected.isEmpty()||selected.size()>512)throw new IllegalArgumentException("No trainable layers");
            Map<String,Layer> initial=new TreeMap<>();
            for(var e:selected.entrySet()){
                if(e.getKey()==null||e.getKey().isBlank()||e.getValue()==null)throw new IllegalArgumentException("Invalid layer identity");
                LayerSpec s=e.getValue();float[] w=s.weight(),b=s.bias();
                initial.put(e.getKey(),new Layer(s.spec(),w,b,new float[w.length],new float[w.length],new float[b.length],new float[b.length]));
            }
            current=state(originalOnnxSha256,classMapSha256,0,initial);
        }
        public synchronized State snapshot(){return current;}
        /** Load a safe training prefix using parameter copies verified against the original file. */
        public synchronized KAIYoloXBackboneAutodiff.Tape tapeFromOnnx(Path onnx,String inputName,
                   KAIYoloXTrainableConvolution.Tensor input,String targetTensor) throws IOException {
            byte[] bytes=checkedOnnx(onnx);
            String digest=KAIYoloXProductionGraphAudit.digest(bytes);
            if(!digest.equals(current.onnxSha256()))throw new IOException("ONNX changed after training state was created");
            KAIOnnxLite.Model parsed=KAIOnnxLite.parse(bytes);
            var tape=KAIYoloXBackboneAutodiff.fromModel(parsed,digest,inputName,input,targetTensor,current.layers());
            if(!tape.tensors().containsAll(current.layers().keySet()))
                throw new IllegalArgumentException("Selected optimizer layers not on requested ONNX subgraph");
            return tape;
        }
        /** Build optimizer state using only explicit, audited Conv indexes from an ONNX file. */
        public static Session fromOnnx(Path onnx,String classMapSha256,List<Integer> selectedNodes) throws IOException {
            byte[] bytes=checkedOnnx(onnx);String sha=KAIYoloXProductionGraphAudit.digest(bytes);
            KAIOnnxLite.Model model=KAIOnnxLite.parse(bytes);
            if(selectedNodes==null||selectedNodes.isEmpty()||selectedNodes.size()>512||
                    selectedNodes.size()!=new java.util.HashSet<>(selectedNodes).size())
                throw new IllegalArgumentException("Explicit unique Conv indexes required");
            Map<String,LayerSpec> selected=new TreeMap<>();
            for(Integer index:selectedNodes){
                if(index==null||index<0||index>=model.graph.nodes.size())throw new IllegalArgumentException("ONNX node index invalid");
                var bound=KAIYoloXProductiveConvBinding.bind(model,sha,index);
                var node=model.graph.nodes.get(index);
                if(node.outputs.size()!=1)throw new IllegalArgumentException("Ambiguous Conv outputs");
                String out=node.outputs.get(0);
                if(selected.put(out,new LayerSpec(bound.spec(),bound.trainable().weights(),bound.trainable().bias()))!=null)
                    throw new IllegalArgumentException("Duplicate Conv output");
            }
            return new Session(sha,classMapSha256,selected);
        }
        private static byte[] checkedOnnx(Path path) throws IOException {
            if(path==null||Files.isSymbolicLink(path)||!Files.isRegularFile(path,LinkOption.NOFOLLOW_LINKS)||
                    Files.size(path)<1||Files.size(path)>350L*1024*1024)
                throw new IOException("Untrusted/missing ONNX file");
            return Files.readAllBytes(path);
        }
        /** Bind one selected layer to its current CLONED parameters in a new training tape. */
        public synchronized KAIYoloXBackboneAutodiff.Tape attach(
                KAIYoloXBackboneAutodiff.Tape tape,String outputName,String inputName){
            Objects.requireNonNull(tape);
            Layer layer=current.layers().get(outputName);
            if(layer==null)throw new IllegalArgumentException("Unregistered ONNX Conv output: "+outputName);
            return tape.conv(outputName,inputName,layer.spec(),layer.weight(),layer.bias());
        }
        /** Build one proposal from the completed multi-scale Tape.backward() result. No mutation. */
        public synchronized Candidate propose(KAIYoloXBackboneAutodiff.Backward backward,
                        KAIYoloXTrainableConvolution.Hyper hyper){
            Objects.requireNonNull(backward);Objects.requireNonNull(hyper);
            var old=current;var gradients=backward.convolutionGradients();
            if(!gradients.keySet().containsAll(old.layers().keySet()))
                throw new IllegalArgumentException("Missing/extra Conv gradients for selected trainable subgraph");
            double sq=0;
            for(var e:old.layers().entrySet()){
                var g=gradients.get(e.getKey());var l=e.getValue();
                if(g==null||g.weight().length!=l.weight().length||g.bias().length!=l.bias().length)
                    throw new IllegalArgumentException("Wrong Conv gradient size");
                for(float v:g.weight())sq+=(double)v*v;
                for(float v:g.bias())sq+=(double)v*v;
            }
            if(!Double.isFinite(sq))throw new IllegalArgumentException("Gradient norm overflow");
            double norm=Math.sqrt(sq),clip=Math.min(1,hyper.maxGlobalGradientNorm()/Math.max(norm,1e-30));
            Map<String,Layer> next=new TreeMap<>();
            for(var e:old.layers().entrySet()){
                Layer l=e.getValue();var g=gradients.get(e.getKey());
                float[] w=l.weight(),b=l.bias(),mw=l.mw(),vw=l.vw(),mb=l.mb(),vb=l.vb();
                adam(w,mw,vw,g.weight(),hyper,old.revision()+1,clip,true);
                adam(b,mb,vb,g.bias(),hyper,old.revision()+1,clip,false);
                next.put(e.getKey(),new Layer(l.spec(),w,b,mw,vw,mb,vb));
            }
            return new Candidate(state(old.onnxSha256(),old.classMapSha256(),old.revision()+1,next),
                    old.digest(),old.revision(),norm,clip);
        }
        /** Fail-closed promotion: no standalone 'apply' or ONNX writer exists. */
        public synchronized State commit(Candidate candidate,KAIYoloXProductiveRetentionGate.Verdict verdict){
            Objects.requireNonNull(candidate);Objects.requireNonNull(verdict);
            if(!verdict.accepted()||!candidate.baseDigest().equals(current.digest())||
                    candidate.baseRevision()!=current.revision()||
                    !verdict.oldDigest().equals(current.digest())||
                    !verdict.newDigest().equals(candidate.state().digest())||
                    !candidate.state().onnxSha256().equals(current.onnxSha256())||
                    !candidate.state().classMapSha256().equals(current.classMapSha256())||
                    !candidate.state().layers().keySet().equals(current.layers().keySet()))
                throw new IllegalStateException("Candidate not accepted / stale / incompatible");
            for(String key:current.layers().keySet())if(!candidate.state().layers().get(key).spec().equals(current.layers().get(key).spec()))
                throw new IllegalStateException("Training changed Conv topology");
            current=candidate.state();return current;
        }
    }
    private static void adam(float[] parameters,float[] moment,float[] variance,float[] gradient,
                             KAIYoloXTrainableConvolution.Hyper h,long step,double clip,boolean weightDecay){
        double correct1=1-Math.pow(h.beta1(),step),correct2=1-Math.pow(h.beta2(),step);
        for(int i=0;i<parameters.length;i++){
            double p=parameters[i],g=gradient[i]*clip;
            double m=h.beta1()*moment[i]+(1-h.beta1())*g;
            double v=h.beta2()*variance[i]+(1-h.beta2())*g*g;
            double next=p-h.learningRate()*(m/correct1/(Math.sqrt(v/correct2)+h.epsilon())+(weightDecay?h.weightDecay()*p:0));
            if(!Double.isFinite(next)||!Double.isFinite(m)||!Double.isFinite(v)||
                    Math.abs(next)>Float.MAX_VALUE||m>Float.MAX_VALUE||v>Float.MAX_VALUE)
                throw new IllegalArgumentException("Unsafe multi-layer AdamW update");
            parameters[i]=(float)next;moment[i]=(float)m;variance[i]=(float)v;
        }
    }
    private static State state(String model,String classes,long revision,Map<String,Layer> layers){
        return new State(model,classes,revision,layers,fingerprint(model,classes,revision,layers));
    }
    private static String fingerprint(String model,String classes,long revision,Map<String,Layer> layers){
        try{
            MessageDigest md=MessageDigest.getInstance("SHA-256");
            add(md,model);add(md,classes);number(md,revision);
            for(var e:new TreeMap<>(layers).entrySet()){
                add(md,e.getKey());var l=e.getValue();
                var s=l.spec();for(int v:new int[]{s.inChannels(),s.outChannels(),s.kernelH(),s.kernelW(),s.strideH(),s.strideW(),
                    s.padTop(),s.padLeft(),s.padBottom(),s.padRight(),s.dilationH(),s.dilationW(),s.groups()})number(md,v);
                for(float[] a:new float[][]{l.weight(),l.bias(),l.mw(),l.vw(),l.mb(),l.vb()}){
                    number(md,a.length);for(float f:a)number(md,Float.floatToRawIntBits(f));
                }
            }
            return java.util.HexFormat.of().formatHex(md.digest());
        }catch(NoSuchAlgorithmException e){throw new IllegalStateException(e);}
    }
    private static void add(MessageDigest digest,String value){byte[] b=value.getBytes(StandardCharsets.UTF_8);number(digest,b.length);digest.update(b);}
    private static void number(MessageDigest digest,long v){digest.update(ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN).putLong(v).array());}
    private static void requireSha(String v){if(v==null||!v.matches("[0-9a-f]{64}"))throw new IllegalArgumentException("Invalid SHA-256");}
    private static void finite(float[] v){for(float a:v)if(!Float.isFinite(a))throw new IllegalArgumentException("Nonfinite parameter");}
}
