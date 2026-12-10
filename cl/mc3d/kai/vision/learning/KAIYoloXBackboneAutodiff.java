package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Productive YOLOX training, iteration 4: fail-closed, reverse-topological NCHW
 * autodiff of a supported ONNX backbone/neck SUBGRAPH. Preserves residual and PAN
 * multi-branch gradient accumulation. It is NOT end-to-end YOLOX training:
 * unsupported ONNX ops, head/loss, and ONNX export remain out of scope.
 */
public final class KAIYoloXBackboneAutodiff {
    private KAIYoloXBackboneAutodiff() {}
    public record Backward(Map<String,KAIYoloXTrainableConvolution.Tensor> tensorGradients,
                           Map<String,KAIYoloXTrainableConvolution.Gradients> convolutionGradients){
        public Backward {tensorGradients=Collections.unmodifiableMap(new LinkedHashMap<>(tensorGradients));
            convolutionGradients=Collections.unmodifiableMap(new LinkedHashMap<>(convolutionGradients));}
    }
    private interface Reverse {List<KAIYoloXTrainableConvolution.Tensor> backward(KAIYoloXTrainableConvolution.Tensor gradient);}
    private record Entry(String output,List<String> inputs,Reverse derivative) {}
    public static final class Tape {
        private final LinkedHashMap<String,KAIYoloXTrainableConvolution.Tensor> values=new LinkedHashMap<>();
        private final ArrayList<Entry> entries=new ArrayList<>();
        private final LinkedHashMap<String,KAIYoloXTrainableConvolution.Pass> convolutions=new LinkedHashMap<>();
        public Tape(String inputName,KAIYoloXTrainableConvolution.Tensor input){
            if(inputName==null||inputName.isBlank())throw new IllegalArgumentException("Input name required");
            values.put(inputName,Objects.requireNonNull(input));
        }
        public KAIYoloXTrainableConvolution.Tensor value(String name){
            var t=values.get(name);if(t==null)throw new IllegalArgumentException("Unknown tensor: "+name);return t;
        }
        public Set<String> tensors(){return Collections.unmodifiableSet(values.keySet());}
        private Tape link(String output,List<String> inputs,KAIYoloXBackboneGradientOps.Pass pass){
            if(output==null||output.isBlank()||values.containsKey(output)||entries.size()>=512)
                throw new IllegalArgumentException("Duplicate/invalid output or graph too large");
            for(String in:inputs)if(!values.containsKey(in))throw new IllegalArgumentException("Missing parent tensor: "+in);
            values.put(output,pass.output());entries.add(new Entry(output,List.copyOf(inputs),pass::backward));return this;
        }
        public Tape reshape(String output,String input,long[] target){
            return link(output,List.of(input),KAIYoloXGraphShapeOps.reshape(value(input),target));
        }
        public Tape transpose(String output,String input,long[] perm){
            return link(output,List.of(input),KAIYoloXGraphShapeOps.transpose(value(input),perm));
        }
        public Tape sigmoid(String output,String input){return link(output,List.of(input),KAIYoloXBackboneGradientOps.sigmoid(value(input)));}
        public Tape mul(String output,String first,String second){return link(output,List.of(first,second),
                KAIYoloXBackboneGradientOps.mul(value(first),value(second)));}
        public Tape add(String output,String first,String second){return link(output,List.of(first,second),
                KAIYoloXBackboneGradientOps.add(value(first),value(second)));}
        public Tape concat(String output,List<String> inputs){
            List<KAIYoloXTrainableConvolution.Tensor> ts=new ArrayList<>();for(String in:inputs)ts.add(value(in));
            return link(output,inputs,KAIYoloXBackboneGradientOps.concatChannels(ts));
        }
        public Tape slice(String output,String input,int start,int end){
            return sliceAxis(output,input,1,start,end,1);
        }
        public Tape sliceAxis(String output,String input,int axis,int start,int end,int step){
            return link(output,List.of(input),KAIYoloXBackboneGradientOps.sliceAxis(value(input),axis,start,end,step));
        }
        public Tape maxPool(String output,String input,int kh,int kw,int sh,int sw,int pt,int pl,int pb,int pr){
            return link(output,List.of(input),KAIYoloXBackboneGradientOps.maxPool(value(input),kh,kw,sh,sw,pt,pl,pb,pr));
        }
        public Tape resize(String output,String input,int h,int w){return link(output,List.of(input),
                KAIYoloXBackboneGradientOps.resizeNearest(value(input),h,w));}
        public Tape conv(String output,String input,KAIYoloXTrainableConvolution.Spec spec,float[] weights,float[] bias){
            var pass=KAIYoloXTrainableConvolution.forward(spec,value(input),weights,bias);
            link(output,List.of(input),new KAIYoloXBackboneGradientOps.Pass(){
                public KAIYoloXTrainableConvolution.Tensor output(){return pass.output();}
                public List<KAIYoloXTrainableConvolution.Tensor> backward(KAIYoloXTrainableConvolution.Tensor grad){
                    return List.of(new KAIYoloXTrainableConvolution.Tensor(value(input).n(),value(input).c(),
                            value(input).h(),value(input).w(),pass.backward(grad).input()));}
            });
            convolutions.put(output,pass);return this;
        }
        public Backward backward(String target,KAIYoloXTrainableConvolution.Tensor gradient){
            return backward(Map.of(target,gradient));
        }
        /** Reverse accumulation from multiple detector feature scales in ONE pass. */
        public Backward backward(Map<String,KAIYoloXTrainableConvolution.Tensor> seeds){
            if(seeds==null||seeds.isEmpty())throw new IllegalArgumentException("Missing seed gradients");
            Map<String,KAIYoloXTrainableConvolution.Tensor> grads=new LinkedHashMap<>();
            Map<String,KAIYoloXTrainableConvolution.Gradients> weightGrads=new LinkedHashMap<>();
            for(var seed:seeds.entrySet()){
                if(seed.getValue()==null)throw new IllegalArgumentException("Null seed gradient");
                var result=value(seed.getKey());var gradient=seed.getValue();
                if(result.n()!=gradient.n()||result.c()!=gradient.c()||result.h()!=gradient.h()||result.w()!=gradient.w())
                    throw new IllegalArgumentException("Seed gradient dimensions differ");
                grads.merge(seed.getKey(),gradient,KAIYoloXBackboneAutodiff::sum);
            }
            for(int i=entries.size()-1;i>=0;i--){Entry e=entries.get(i);
                var dy=grads.get(e.output());if(dy==null)continue;
                var cg=convolutions.get(e.output());
                if(cg!=null)weightGrads.put(e.output(),cg.backward(dy));
                List<KAIYoloXTrainableConvolution.Tensor> partial=e.derivative().backward(dy);
                if(partial.size()!=e.inputs().size())throw new IllegalStateException("Incorrect gradient arity");
                for(int j=0;j<partial.size();j++){
                    String parent=e.inputs().get(j);var dx=partial.get(j);
                    var original=value(parent);
                    if(dx.n()!=original.n()||dx.c()!=original.c()||dx.h()!=original.h()||dx.w()!=original.w())
                        throw new IllegalStateException("Incorrect gradient dimensions: "+parent);
                    grads.merge(parent,dx,KAIYoloXBackboneAutodiff::sum);
                }
            }
            return new Backward(grads,weightGrads);
        }
    }
    private static KAIYoloXTrainableConvolution.Tensor sum(KAIYoloXTrainableConvolution.Tensor a,
                                                             KAIYoloXTrainableConvolution.Tensor b){
        float[] x=a.data(),y=b.data();if(x.length!=y.length)throw new IllegalArgumentException("Gradient shape mismatch");
        for(int i=0;i<x.length;i++)x[i]+=y[i];
        return new KAIYoloXTrainableConvolution.Tensor(a.n(),a.c(),a.h(),a.w(),x);
    }
    /** Safe path adapter: only ONNX operators and shapes implemented above are accepted. */
    public static Tape fromOnnx(Path path,String inputName,KAIYoloXTrainableConvolution.Tensor input,
                                String targetTensor) throws IOException{
        if(path==null||Files.isSymbolicLink(path)||!Files.isRegularFile(path,LinkOption.NOFOLLOW_LINKS)||
                Files.size(path)<1||Files.size(path)>350L*1024*1024)
            throw new IOException("ONNX path rejected");
        byte[] bytes=Files.readAllBytes(path);
        return fromModel(KAIOnnxLite.parse(bytes),KAIYoloXProductionGraphAudit.digest(bytes),inputName,input,targetTensor);
    }
    /** In-memory adapter for isolated ONNX tests; caller must provide trustworthy fingerprint. */
    public static Tape fromModel(KAIOnnxLite.Model model,String sha,String inputName,
                                 KAIYoloXTrainableConvolution.Tensor input,String targetTensor){
        return fromModel(model,sha,inputName,input,targetTensor,Map.of());
    }
    /** Iteration 9: explicitly bind current Java optimizer parameter snapshots to
     * supported ONNX Conv nodes. The legacy overload stays read-only. */
    public static Tape fromModel(KAIOnnxLite.Model model,String sha,String inputName,
                                 KAIYoloXTrainableConvolution.Tensor input,String targetTensor,
                                 Map<String,KAIYoloXProductiveGraphOptimizer.Layer> trainedLayers){
        Objects.requireNonNull(trainedLayers);
        Objects.requireNonNull(model);Objects.requireNonNull(model.graph);
        if(targetTensor==null||targetTensor.isBlank()||!model.graph.inputs.contains(inputName))
            throw new IllegalArgumentException("Missing graph input/target");
        var audit=KAIYoloXProductionGraphAudit.inspect(model,sha);
        if(audit.status()==KAIYoloXProductionGraphAudit.Status.GRAPH_INVALID)
            throw new IllegalArgumentException("Invalid ONNX structure: "+audit.problems());
        var nodes=model.graph.nodes;
        // Backward dependency closure to target; irrelevant head/unsupported ops do not contaminate a safe prefix.
        Set<String> required=new HashSet<>();required.add(targetTensor);
        boolean produced=false;
        for(int idx=nodes.size()-1;idx>=0;idx--){var node=nodes.get(idx);
            if(node.outputs.stream().noneMatch(required::contains))continue;
            produced=true;
            for(String parent:node.inputs)if(!model.graph.initializers.containsKey(parent)&&parent!=null&&!parent.isBlank())required.add(parent);
        }
        if(!produced||!required.contains(inputName))throw new IllegalArgumentException("Target not dependent on selected input");
        Tape tape=new Tape(inputName,input);
        for(int idx=0;idx<nodes.size();idx++){
            KAIOnnxLite.Node node=nodes.get(idx);
            if(node.outputs.stream().noneMatch(required::contains))continue;
            if(!node.domain.isBlank()&&!node.domain.equals("ai.onnx"))
                throw new IllegalArgumentException("Custom ONNX domain unsupported: "+node.domain);
            if(node.outputs.size()!=1)throw new IllegalArgumentException("Multiple ONNX outputs unsupported: "+idx);
            String out=node.outputs.get(0);List<String> in=node.inputs;
            switch(node.opType){
                case "Conv" -> {
                    var binding=KAIYoloXProductiveConvBinding.bind(model,sha,idx);
                    var trained=trainedLayers.get(out);
                    if(trained!=null){
                        if(!trained.spec().equals(binding.spec()))
                            throw new IllegalArgumentException("Trainable Conv spec differs from ONNX: "+out);
                        tape.conv(out,in.get(0),trained.spec(),trained.weight(),trained.bias());
                    } else tape.conv(out,in.get(0),binding.spec(),binding.trainable().weights(),binding.trainable().bias());
                }
                case "Transpose" -> {
                    requireArity(in,1);
                    tape.transpose(out,in.get(0),node.ints("perm",3,2,1,0));
                }
                case "Reshape" -> {
                    requireArity(in,2);
                    if(node.i("allowzero",0)!=0)throw new IllegalArgumentException("Reshape allowzero unsupported");
                    tape.reshape(out,in.get(0),longs(model,in.get(1)));
                }
                case "Sigmoid" -> {requireArity(in,1);tape.sigmoid(out,in.get(0));}
                case "Mul" -> {requireArity(in,2);tape.mul(out,in.get(0),in.get(1));}
                case "Add" -> {requireArity(in,2);tape.add(out,in.get(0),in.get(1));}
                case "Concat" -> {if(node.i("axis",1)!=1)throw new IllegalArgumentException("Concat axis unsupported");tape.concat(out,in);}
                case "Slice" -> {
                    if(in.size()<3||in.size()>5)throw new IllegalArgumentException("Slice missing parameters");
                    long[] starts=longs(model,in.get(1)),ends=longs(model,in.get(2));
                    long[] axes=in.size()>3&&!in.get(3).isBlank()?longs(model,in.get(3)):
                            java.util.stream.LongStream.range(0,starts.length).toArray();
                    long[] steps=in.size()>4&&!in.get(4).isBlank()?longs(model,in.get(4)):
                            java.util.stream.LongStream.generate(()->1L).limit(starts.length).toArray();
                    if(starts.length<1||starts.length>4||ends.length!=starts.length||
                            axes.length!=starts.length||steps.length!=starts.length)
                        throw new IllegalArgumentException("Unsupported ONNX Slice axis lengths");
                    String source=in.get(0);
                    for(int i=0;i<starts.length;i++){
                        int axis=exact(axes[i]);if(axis>3||steps[i]<1||steps[i]>16)
                            throw new IllegalArgumentException("Slice axis/stride unsupported");
                        var current=tape.value(source);
                        int[] dims={current.n(),current.c(),current.h(),current.w()};
                        int begin=normalize(starts[i],dims[axis]),finish=normalize(ends[i],dims[axis]);
                        String part=(i==starts.length-1)?out:out+"#slice"+i;
                        tape.sliceAxis(part,source,axis,begin,finish,exact(steps[i]));
                        source=part;
                    }
                }
                case "MaxPool" -> {
                    requireArity(in,1);long[] k=node.ints("kernel_shape"),s=node.ints("strides",1,1),p=node.ints("pads",0,0,0,0);
                    if(k.length!=2||s.length!=2||p.length!=4||node.i("ceil_mode",0)!=0||
                        !Arrays.equals(node.ints("dilations",1,1),new long[]{1,1})||
                        !node.s("auto_pad","NOTSET").equals("NOTSET"))throw new IllegalArgumentException("MaxPool attributes unsupported");
                    tape.maxPool(out,in.get(0),exact(k[0]),exact(k[1]),exact(s[0]),exact(s[1]),
                            exact(p[0]),exact(p[1]),exact(p[2]),exact(p[3]));
                }
                case "Resize" -> {
                    if(in.size()<3||!node.s("mode","nearest").equals("nearest")||
                            !node.s("coordinate_transformation_mode","half_pixel").equals("asymmetric")||
                            !node.s("nearest_mode","round_prefer_floor").equals("floor"))
                        throw new IllegalArgumentException("Resize semantic mismatch: only nearest/asymmetric/floor supported");
                    var shape=tape.value(in.get(0));int newH,newW;
                    if(in.size()>3&&!in.get(3).isBlank()){
                        long[] sizes=longs(model,in.get(3));
                        if(sizes.length!=4||sizes[0]!=shape.n()||sizes[1]!=shape.c())
                            throw new IllegalArgumentException("Resize N/C size unsupported");
                        newH=exact(sizes[2]);newW=exact(sizes[3]);
                    }else{
                        float[] scales=floats(model,in.get(2));
                        if(scales.length!=4||scales[0]!=1f||scales[1]!=1f||!Float.isFinite(scales[2])||!Float.isFinite(scales[3]))
                            throw new IllegalArgumentException("Resize scale unsupported");
                        newH=exact(Math.round((double)shape.h()*scales[2]));
                        newW=exact(Math.round((double)shape.w()*scales[3]));
                    }
                    tape.resize(out,in.get(0),newH,newW);
                }
                default -> throw new IllegalArgumentException("ONNX backward not yet supported: "+node.opType+" at node "+idx);
            }
        }
        tape.value(targetTensor);
        return tape;
    }
    private static void requireArity(List<String> in,int count){if(in.size()!=count)throw new IllegalArgumentException("Unexpected ONNX arity");}
    private static int normalize(long index,int dimension){
        long value=index<0?index+dimension:index;
        return exact(Math.max(0,Math.min(dimension,value)));
    }
    private static int exact(long v){if(v<0||v>Integer.MAX_VALUE)throw new IllegalArgumentException("Invalid integer parameter "+v);return (int)v;}
    private static long[] longs(KAIOnnxLite.Model m,String name){
        var t=m.graph.initializers.get(name);if(t==null)throw new IllegalArgumentException("Dynamic ONNX parameter unsupported: "+name);
        return t.longs();
    }
    private static float[] floats(KAIOnnxLite.Model m,String name){
        var t=m.graph.initializers.get(name);if(t==null)throw new IllegalArgumentException("Dynamic ONNX parameter unsupported: "+name);
        return t.floats();
    }
}
