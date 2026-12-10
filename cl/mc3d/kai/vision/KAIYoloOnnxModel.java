package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIOnnxLite;
import cl.mc3d.kai.face.KAIFaceCpuPrimitives;
import cl.mc3d.kai.face.KAIFaceTensor;

import java.io.IOException;
import java.nio.file.Path;
import java.util.*;

/**
 * Dependency-free native Java ONNX executor for YOLO-class visual detectors.
 * V6.32.0 keeps CPU as the numerical authority and persists a validated
 * real-graph CUDA numerical/performance gate by model/GPU/driver/input fingerprint.
 */
public final class KAIYoloOnnxModel implements AutoCloseable {
    public record Tensor(int[] shape, float[] data) {
        public Tensor {
            if (shape == null || data == null) throw new IllegalArgumentException("shape/data required");
            shape = shape.clone(); data = data.clone();
            long n=1; for(int d:shape){ if(d<=0) throw new IllegalArgumentException("invalid tensor shape"); n=Math.multiplyExact(n,d); }
            if(n!=data.length) throw new IllegalArgumentException("shape/data length mismatch");
        }
        @Override public int[] shape(){ return shape.clone(); }
        @Override public float[] data(){ return data.clone(); }
        int[] shapeInternal(){ return shape; }
        float[] dataInternal(){ return data; }
    }
    public record Run(Map<String,Tensor> outputs,double inferenceMs,String backend) {
        public Run {
            if(outputs==null||outputs.isEmpty()) throw new IllegalArgumentException("outputs required");
            outputs=Collections.unmodifiableMap(new LinkedHashMap<>(outputs));
            if(inferenceMs<0) throw new IllegalArgumentException("negative inference time");
            backend=backend==null||backend.isBlank()?"UNKNOWN":backend;
        }
    }
    private final Path path;
    private final KAIOnnxLite.Model model;
    private final String input;
    private final List<String> outputs;
    private final Map<String,V> init = new LinkedHashMap<>();
    private final Map<String,Integer> ops = new LinkedHashMap<>();
    private final KAIVisionCudaConvExecutor cudaConv;
    private final String gateDomain;
    private volatile int cudaDecision; // 0=candidate, 1=promoted, -1=rejected/unavailable
    private volatile String cudaRejection = "";
    private volatile String cudaDecisionKey = "";

    private KAIYoloOnnxModel(Path path, KAIOnnxLite.Model model) {
        this(path, model, "vehicle-yolo-cuda");
    }

    private KAIYoloOnnxModel(Path path, KAIOnnxLite.Model model, String gateDomain) {
        this.path = path;
        this.model = model;
        this.gateDomain = gateDomain == null || gateDomain.isBlank() ? "vision-onnx-cuda" : gateDomain.trim();
        for (var e : model.graph.initializers.entrySet()) init.put(e.getKey(), V.of(e.getValue()));
        this.input = chooseInput(model.graph);
        this.outputs = List.copyOf(model.graph.outputs);
        if (input == null || outputs.isEmpty()) throw new IllegalArgumentException("YOLO ONNX I/O missing/unsupported outputs=" + outputs);
        for (var n : model.graph.nodes) {
            ops.merge(n.opType, 1, Integer::sum);
            if (!supportsOperation(n.opType)) throw new IllegalArgumentException("unsupported YOLO ONNX op=" + n.opType + " all=" + ops);
        }
        this.cudaConv = KAIVisionCudaConvExecutor.tryOpen();
        if (this.cudaConv == null) this.cudaDecision = -1;
    }

    public static KAIYoloOnnxModel load(Path path) throws IOException {
        return load(path, "vehicle-yolo-cuda");
    }

    /** General vision/OCR caller can isolate the persisted CUDA gate by domain. */
    public static KAIYoloOnnxModel load(Path path, String gateDomain) throws IOException {
        long t = System.nanoTime();
        KAIOnnxLite.Model m = KAIOnnxLite.load(path);
        KAIYoloOnnxModel out = new KAIYoloOnnxModel(path, m, gateDomain);
        System.out.printf(Locale.ROOT,
                "[KAI-YOLO-ONNX] READY path=%s load.ms=%.3f input=%s outputs=%s nodes=%d ops=%s backend=%s%n",
                path.toAbsolutePath(), (System.nanoTime()-t)/1e6, out.input, out.outputs,
                m.graph.nodes.size(), out.ops, out.backendId());
        return out;
    }

    public Path path() { return path; }
    public String inputName() { return input; }
    public List<String> outputNames() { return outputs; }
    public Map<String,Integer> operations() { return Collections.unmodifiableMap(new LinkedHashMap<>(ops)); }
    public String summary() { return "nativeYOLO nodes=" + model.graph.nodes.size() + " ops=" + ops + " outputs=" + outputs; }

    public String backendId() {
        if (cudaConv == null || cudaDecision < 0) return "KAI_NATIVE_YOLO_ONNX_CPU_V6.32.0";
        if (cudaDecision > 0) return "KAI_NATIVE_YOLO_ONNX_CUDA_CONV_V6.32.0";
        return "KAI_NATIVE_YOLO_ONNX_CPU_CUDA_CANDIDATE_V6.32.0";
    }

    public synchronized Run run(float[] nchwRgbNormalized, int width, int height) {
        if (nchwRgbNormalized == null || width <= 0 || height <= 0 || nchwRgbNormalized.length != 3*width*height) {
            throw new IllegalArgumentException("YOLO input must be 1x3xHxW");
        }
        if (cudaConv != null) {
            String key=cudaGateKey(width,height);
            if(!key.equals(cudaDecisionKey)){
                cudaDecisionKey=key; cudaDecision=0; cudaRejection="";
                String persisted=KAIVisionGateProfile.load(key);
                if("PROMOTED".equals(persisted)) cudaDecision=1;
                else if("REJECTED".equals(persisted)){cudaDecision=-1;cudaRejection="PERSISTED_GATE_REJECTED";}
                if(cudaDecision!=0) System.out.printf(Locale.ROOT,
                        "[KAI-YOLO-CUDA-GATE-CACHE] hit=true key=%s input=%dx%d decision=%s refresh=%s%n",
                        KAIVisionGateProfile.shortId(key),width,height,cudaDecision>0?"PROMOTED":"CPU",KAIVisionGateProfile.refreshRequested());
            }
        }
        if (cudaConv == null || cudaDecision < 0) return runInternal(nchwRgbNormalized,width,height,false,backendId());
        if (cudaDecision > 0) {
            try { return runInternal(nchwRgbNormalized,width,height,true,backendId()); }
            catch (Throwable t) {
                cudaDecision=-1; cudaRejection=oneLine(t);
                System.out.println("[KAI-YOLO-CUDA-GATE] runtimeRejected=true fallback=CPU reason="+cudaRejection);
                return runInternal(nchwRgbNormalized,width,height,false,backendId());
            }
        }

        // First real tensor is the authority gate: compare the complete graph outputs,
        // not an isolated synthetic convolution, then promote only if faster and close.
        Run cpu = runInternal(nchwRgbNormalized,width,height,false,"KAI_NATIVE_YOLO_ONNX_CPU_GATE_V6.32.0");
        Run gpu;
        try { gpu = runInternal(nchwRgbNormalized,width,height,true,"KAI_NATIVE_YOLO_ONNX_CUDA_CONV_CANDIDATE_V6.32.0"); }
        catch (Throwable t) {
            cudaDecision=-1; cudaRejection=oneLine(t);
            System.out.println("[KAI-YOLO-CUDA-GATE] candidateFailed=true decision=CPU reason="+cudaRejection);
            return cpu;
        }
        GateStats gs=compareOutputs(cpu.outputs(),gpu.outputs());
        String prefix = gateDomain.startsWith("ocr-") ? "kai.ocr.cuda." : "kai.vehicle.detector.cuda.";
        double minSpeedup=Double.parseDouble(System.getProperty(prefix+"minSpeedup","1.05"));
        double maxAbsLimit=Double.parseDouble(System.getProperty(prefix+"maxAbs","0.02"));
        double rmsLimit=Double.parseDouble(System.getProperty(prefix+"rms","0.002"));
        double speedup=cpu.inferenceMs()/Math.max(1e-9,gpu.inferenceMs());
        boolean numerical=gs.maxAbs<=maxAbsLimit && gs.rms<=rmsLimit;
        boolean performance=speedup>=minSpeedup;
        if(numerical&&performance){cudaDecision=1;}
        else {cudaDecision=-1;cudaRejection="numerical="+numerical+" performance="+performance;}
        KAIVisionGateProfile.store(cudaDecisionKey,cudaDecision>0?"PROMOTED":"REJECTED");
        System.out.printf(Locale.ROOT,
                "[KAI-YOLO-CUDA-GATE] cpu.ms=%.3f gpuHybrid.ms=%.3f speedup=%.3fx maxAbs=%.9g rms=%.9g numerical=%s performance=%s minSpeedup=%.3f decision=%s persisted=true key=%s%n",
                cpu.inferenceMs(),gpu.inferenceMs(),speedup,gs.maxAbs,gs.rms,numerical,performance,minSpeedup,cudaDecision>0?"PROMOTED":"CPU",KAIVisionGateProfile.shortId(cudaDecisionKey));
        return cudaDecision>0 ? new Run(gpu.outputs(),gpu.inferenceMs(),backendId()) : cpu;
    }

    /**
     * Iteration 14: OPTIONAL CPU-only observation of a named ONNX intermediate activation.
     * This does NOT change run(), CUDA certification, graph weights or production outputs.
     * A tap must be the output of a graph node, and not a final output, input or initializer.
     * A rank-4 NCHW float activation is copied; the returned snapshot is immutable.
     * The caller chooses the exact node output after inspecting the real model graph.
     */
    public record FrozenFeatureCapture(Tensor activation, Run productionOutputs) {
        public FrozenFeatureCapture {
            Objects.requireNonNull(activation);
            Objects.requireNonNull(productionOutputs);
        }
    }

    public List<String> intermediateFeatureNames() {
        LinkedHashSet<String> names = new LinkedHashSet<>();
        for (KAIOnnxLite.Node node : model.graph.nodes)
            for (String name : node.outputs)
                if (name != null && !name.isBlank() && !outputs.contains(name)) names.add(name);
        return List.copyOf(names);
    }

    public synchronized FrozenFeatureCapture captureIntermediateCpu(
            float[] nchwBgr, int width, int height, String tapName) {
        Objects.requireNonNull(tapName, "tapName");
        if (width < 32 || height < 32 || width > 1280 || height > 1280 ||
                nchwBgr == null || nchwBgr.length != 3L*width*height)
            throw new IllegalArgumentException("Invalid YOLOX image input");
        if (!intermediateFeatureNames().contains(tapName))
            throw new IllegalArgumentException("Tap must be a declared intermediate graph output");
        Map<String,V> env = new HashMap<>(init);
        env.put(input,V.f(new int[]{1,3,height,width},nchwBgr.clone()));
        Tensor activation=null;
        long start=System.nanoTime();
        int i=0;
        for (KAIOnnxLite.Node node : model.graph.nodes) {
            try { exec(node,env,false); }
            catch (Throwable error) {
                throw new IllegalStateException("CPU feature tap failed at ONNX node="+i+
                        " op="+node.opType, error);
            }
            if (node.outputs.contains(tapName)) {
                V v=env.get(tapName);
                if (v==null || v.f==null || v.shape.length!=4 || v.shape[0]!=1 ||
                        v.shape[1]<1 || v.shape[1]>4096 || v.f.length>2_000_000)
                    throw new IllegalArgumentException("Unsafe/non-NCHW feature tap");
                for (float value : v.f)
                    if (!Float.isFinite(value)) throw new IllegalArgumentException("Nonfinite ONNX activation");
                activation=new Tensor(v.shape,v.f);
            }
            i++;
        }
        if(activation==null)throw new IllegalStateException("Feature tap was not produced");
        Map<String,Tensor> finalOutputs = new LinkedHashMap<>();
        for(String name:outputs){
            V v=env.get(name);
            if(v==null || v.f==null)throw new IllegalStateException("Missing ONNX output "+name);
            finalOutputs.put(name,new Tensor(v.shape,v.f));
        }
        return new FrozenFeatureCapture(activation,
                new Run(finalOutputs,(System.nanoTime()-start)/1e6,"KAI_NATIVE_YOLO_ONNX_CPU_FEATURE_TAP_ONLY"));
    }

    private Run runInternal(float[] nchwRgbNormalized,int width,int height,boolean useCudaConv,String backend) {
        long t = System.nanoTime();
        Map<String,V> env = new HashMap<>(init);
        env.put(input, V.f(new int[]{1,3,height,width}, nchwRgbNormalized));
        int index = 0;
        for (KAIOnnxLite.Node n : model.graph.nodes) {
            try { exec(n, env, useCudaConv); }
            catch (Throwable z) {
                throw new IllegalStateException("YOLO node failed index="+index+" name="+n.name+" op="+n.opType+
                        " in="+n.inputs+" shapes="+inputShapes(n,env)+" out="+n.outputs+" cause="+z, z);
            }
            index++;
        }
        Map<String,Tensor> result = new LinkedHashMap<>();
        for (String name : outputs) {
            V v = env.get(name);
            if (v == null) throw new IllegalStateException("YOLO output missing " + name);
            if (v.f == null) throw new IllegalStateException("YOLO output is not float " + name);
            result.put(name, new Tensor(v.shape, v.f));
        }
        return new Run(result, (System.nanoTime()-t)/1e6, backend);
    }

    private String cudaGateKey(int width,int height){
        String prefix = gateDomain.startsWith("ocr-") ? "kai.ocr.cuda." : "kai.vehicle.detector.cuda.";
        String config="input="+width+"x"+height
                +"|minSpeedup="+System.getProperty(prefix+"minSpeedup","1.05")
                +"|maxAbs="+System.getProperty(prefix+"maxAbs","0.02")
                +"|rms="+System.getProperty(prefix+"rms","0.002");
        return KAIVisionGateProfile.buildKey(gateDomain,path,cudaConv.deviceName(),cudaConv.driverVersion(),
                "YOLO_CUDA_GATE_V6.32.0",config);
    }

    private record GateStats(double maxAbs,double rms) { }
    private static GateStats compareOutputs(Map<String,Tensor>a,Map<String,Tensor>b){
        double max=0,sum=0;long n=0;
        if(!a.keySet().equals(b.keySet()))return new GateStats(Double.POSITIVE_INFINITY,Double.POSITIVE_INFINITY);
        for(String k:a.keySet()){
            Tensor x=a.get(k),y=b.get(k); if(!Arrays.equals(x.shape(),y.shape())||x.data().length!=y.data().length)return new GateStats(Double.POSITIVE_INFINITY,Double.POSITIVE_INFINITY);
            float[] xf=x.data(),yf=y.data();
            for(int i=0;i<xf.length;i++){double d=Math.abs((double)xf[i]-yf[i]);if(!Double.isFinite(d))return new GateStats(Double.POSITIVE_INFINITY,Double.POSITIVE_INFINITY);max=Math.max(max,d);sum+=d*d;n++;}
        }
        return new GateStats(max,n==0?0:Math.sqrt(sum/n));
    }

    private static String oneLine(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return (r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');}

    public static boolean supportsOperation(String op) {
        return switch (op) {
            case "Conv","ConvTranspose","BatchNormalization","PRelu","Relu","LeakyRelu","Sigmoid","HardSigmoid","HardSwish","Clip",
                    "Tanh","Abs","Neg","Log","Erf","LayerNormalization",
                    "Add","Sub","Mul","Div","Flatten","Gemm","MatMul","GlobalAveragePool",
                    "AveragePool","MaxPool","Reshape","Transpose","Identity","Dropout",
                    "Constant","Shape","Gather","Unsqueeze","Squeeze","Concat","Softmax","ReduceMean",
                    "Resize","InstanceNormalization","Cast","Sqrt","Pow","SiLU","Exp","Slice","Split","Pad","Max","Min","ConstantOfShape","Expand" -> true;
            default -> false;
        };
    }

    public static Set<String> supportedOperations() {
        LinkedHashSet<String> out = new LinkedHashSet<>();
        String[] ops = {
                "Conv","ConvTranspose","BatchNormalization","PRelu","Relu","LeakyRelu","Sigmoid","HardSigmoid","HardSwish","Clip",
                "Tanh","Abs","Neg","Log","Erf","LayerNormalization",
                "Add","Sub","Mul","Div","Flatten","Gemm","MatMul","GlobalAveragePool",
                "AveragePool","MaxPool","Reshape","Transpose","Identity","Dropout",
                "Constant","Shape","Gather","Unsqueeze","Squeeze","Concat","Softmax","ReduceMean",
                "Resize","InstanceNormalization","Cast","Sqrt","Pow","SiLU","Exp","Slice","Split","Pad","Max","Min","ConstantOfShape","Expand"
        };
        Collections.addAll(out, ops);
        return Collections.unmodifiableSet(out);
    }

    private static String chooseInput(KAIOnnxLite.Graph g) {
        for (String s : g.inputs) if (!g.initializers.containsKey(s)) return s;
        return null;
    }

    private static String inputShapes(KAIOnnxLite.Node n, Map<String,V> e) {
        StringBuilder b = new StringBuilder("[");
        for (int i=0;i<n.inputs.size();i++) {
            if (i>0) b.append(',');
            String k=n.inputs.get(i); V v=e.get(k);
            b.append(k).append('=').append(v==null?"<missing>":Arrays.toString(v.shape));
        }
        return b.append(']').toString();
    }

    private static V get(KAIOnnxLite.Node n,Map<String,V>e,int i){if(i>=n.inputs.size())throw new IllegalArgumentException("missing input "+i);V v=e.get(n.inputs.get(i));if(v==null)throw new IllegalArgumentException("unresolved "+n.inputs.get(i));return v;}
    private static V opt(KAIOnnxLite.Node n,Map<String,V>e,int i){if(i>=n.inputs.size()||n.inputs.get(i).isEmpty())return null;return e.get(n.inputs.get(i));}
    private static void put(KAIOnnxLite.Node n,Map<String,V>e,V v){if(n.outputs.isEmpty())throw new IllegalArgumentException("node no output");e.put(n.outputs.get(0),v);}

    private void exec(KAIOnnxLite.Node n, Map<String,V> e, boolean useCudaConv) {
        switch(n.opType) {
            case "Conv" -> { if(useCudaConv) convCuda(n,e); else conv(n,e); }
            case "ConvTranspose" -> convTranspose(n,e);
            case "BatchNormalization" -> bn(n,e);
            case "PRelu" -> prelu(n,e);
            case "Relu" -> unary(n,e,a->Math.max(0,a));
            case "LeakyRelu" -> { float alpha=n.f("alpha",0.01f); unary(n,e,a->a>=0?a:alpha*a); }
            case "Sigmoid" -> unary(n,e,a->(float)(1.0/(1.0+Math.exp(-a))));
            case "HardSigmoid" -> { float alpha=n.f("alpha",0.2f), beta=n.f("beta",0.5f); unary(n,e,a->Math.max(0f,Math.min(1f,alpha*a+beta))); }
            case "HardSwish" -> unary(n,e,a->a*Math.max(0f,Math.min(1f,a/6f+0.5f)));
            case "Tanh" -> unary(n,e,a->(float)Math.tanh(a));
            case "Abs" -> unary(n,e,Math::abs);
            case "Neg" -> unary(n,e,a->-a);
            case "Log" -> unary(n,e,a->(float)Math.log(a));
            case "Erf" -> unary(n,e,KAIYoloOnnxModel::erfApprox);
            case "LayerNormalization" -> layerNorm(n,e);
            case "Clip" -> clip(n,e);
            case "Add" -> binary(n,e,(a,b)->a+b);
            case "Sub" -> binary(n,e,(a,b)->a-b);
            case "Mul" -> binary(n,e,(a,b)->a*b);
            case "Div" -> binary(n,e,(a,b)->a/b);
            case "Flatten" -> flatten(n,e);
            case "Gemm" -> gemm(n,e);
            case "MatMul" -> matmul(n,e);
            case "GlobalAveragePool" -> gap(n,e);
            case "AveragePool" -> pool(n,e,false);
            case "MaxPool" -> pool(n,e,true);
            case "Reshape" -> reshape(n,e);
            case "Transpose" -> transpose(n,e);
            case "Identity","Dropout" -> put(n,e,get(n,e,0));
            case "Constant" -> constant(n,e);
            case "Shape" -> shape(n,e);
            case "Gather" -> gather(n,e);
            case "Unsqueeze" -> unsqueeze(n,e);
            case "Squeeze" -> squeeze(n,e);
            case "Concat" -> concat(n,e);
            case "Softmax" -> softmax(n,e);
            case "ReduceMean" -> reduceMean(n,e);
            case "Resize" -> resize(n,e);
            case "InstanceNormalization" -> instanceNorm(n,e);
            case "Cast" -> cast(n,e);
            case "Sqrt" -> unary(n,e,a->(float)Math.sqrt(a));
            case "Pow" -> binary(n,e,(a,b)->(float)Math.pow(a,b));
            case "SiLU" -> unary(n,e,a->(float)(a/(1.0+Math.exp(-a))));
            case "Exp" -> unary(n,e,a->(float)Math.exp(a));
            case "Max" -> binary(n,e,Math::max);
            case "Min" -> binary(n,e,Math::min);
            case "Slice" -> slice(n,e);
            case "Split" -> split(n,e);
            case "Pad" -> pad(n,e);
            case "ConstantOfShape" -> constantOfShape(n,e);
            case "Expand" -> expand(n,e);
            default -> throw new UnsupportedOperationException(n.opType);
        }
    }

    private void convCuda(KAIOnnxLite.Node n,Map<String,V>e){
        if(cudaConv==null)throw new IllegalStateException("YOLO CUDA unavailable");
        V x=get(n,e,0),w=get(n,e,1),b=opt(n,e,2);rank(x,4);rank(w,4);if(x.shape[0]!=1)throw new UnsupportedOperationException("batch");
        int[] st=pair(n.ints("strides",1,1)),di=pair(n.ints("dilations",1,1));int g=(int)n.i("group",1);int kh=w.shape[2],kw=w.shape[3];
        int[] p=pads(n,x.shape[2],x.shape[3],kh,kw,st[0],st[1],di[0],di[1]);
        // Phoenix Conv currently accepts symmetric top/left padding geometry. YOLO exports
        // used by KAI are symmetric; fail closed if a graph uses asymmetric padding.
        if(p[0]!=p[2]||p[1]!=p[3])throw new UnsupportedOperationException("CUDA asymmetric Conv padding "+Arrays.toString(p));
        String wn=n.inputs.get(1),bn=(n.inputs.size()>2&&!n.inputs.get(2).isEmpty())?n.inputs.get(2):null;
        KAIVisionCudaConvExecutor.ConvResult r=cudaConv.conv(wn,bn,x.shape,x.f(),w.shape,w.f(),b==null?null:b.f(),st[0],st[1],p[0],p[1],di[0],di[1],g);
        put(n,e,V.f(r.shape(),r.data()));
    }

    private static void conv(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0),w=get(n,e,1),b=opt(n,e,2);rank(x,4);rank(w,4);if(x.shape[0]!=1)throw new UnsupportedOperationException("batch");int[] st=pair(n.ints("strides",1,1)),di=pair(n.ints("dilations",1,1));int g=(int)n.i("group",1);int kh=w.shape[2],kw=w.shape[3];int[] p=pads(n,x.shape[2],x.shape[3],kh,kw,st[0],st[1],di[0],di[1]);KAIFaceTensor y=KAIFaceCpuPrimitives.conv2d(new KAIFaceTensor(x.shape[1],x.shape[2],x.shape[3],x.f()),w.f(),b==null?null:b.f(),w.shape[0],kh,kw,st[0],st[1],p[0],p[1],p[2],p[3],di[0],di[1],g);put(n,e,V.f(new int[]{1,y.channels(),y.height(),y.width()},y.data()));}
    /** ONNX ConvTranspose NCHW reference path. Weight layout is [C_in, C_out/group, kH, kW]. */
    private static void convTranspose(KAIOnnxLite.Node n,Map<String,V>e){
        V x=get(n,e,0),w=get(n,e,1),b=opt(n,e,2);rank(x,4);rank(w,4);
        int N=x.shape[0],cin=x.shape[1],ih=x.shape[2],iw=x.shape[3];
        if(w.shape[0]!=cin)throw new IllegalArgumentException("ConvTranspose weight C_in="+w.shape[0]+" input="+cin);
        int g=(int)n.i("group",1);if(g<=0||cin%g!=0)throw new IllegalArgumentException("ConvTranspose group="+g+" cin="+cin);
        int coutPerGroup=w.shape[1],cout=Math.multiplyExact(coutPerGroup,g),kh=w.shape[2],kw=w.shape[3];
        if(b!=null&&b.f().length!=cout)throw new IllegalArgumentException("ConvTranspose bias="+b.f().length+" cout="+cout);
        int[] st=pair(n.ints("strides",1,1)),di=pair(n.ints("dilations",1,1)),op=pair(n.ints("output_padding",0,0));
        if(st[0]<=0||st[1]<=0||di[0]<=0||di[1]<=0||op[0]<0||op[1]<0)throw new IllegalArgumentException("ConvTranspose strides/dilations/output_padding");
        long[] ks=n.ints("kernel_shape");if(ks.length!=0&&(ks.length!=2||ks[0]!=kh||ks[1]!=kw))throw new IllegalArgumentException("ConvTranspose kernel_shape="+Arrays.toString(ks)+" weight="+kh+"x"+kw);
        TransposeGeometry geom=convTransposeGeometry(n,ih,iw,kh,kw,st[0],st[1],di[0],di[1],op[0],op[1]);
        int oh=geom.outH,ow=geom.outW;if(oh<=0||ow<=0)throw new IllegalArgumentException("ConvTranspose output="+oh+"x"+ow);
        float[]src=x.f(),ww=w.f(),out=new float[Math.multiplyExact(Math.multiplyExact(Math.multiplyExact(N,cout),oh),ow)];
        int cinPerGroup=cin/g;
        for(int bn=0;bn<N;bn++){
            for(int ic=0;ic<cin;ic++){
                int group=ic/cinPerGroup,ocBase=group*coutPerGroup;
                for(int iy=0;iy<ih;iy++)for(int ix=0;ix<iw;ix++){
                    float xv=src[((bn*cin+ic)*ih+iy)*iw+ix];if(xv==0f)continue;
                    for(int ocLocal=0;ocLocal<coutPerGroup;ocLocal++){
                        int oc=ocBase+ocLocal,wBase=(ic*coutPerGroup+ocLocal)*kh*kw,outBase=(bn*cout+oc)*oh*ow;
                        for(int ky=0;ky<kh;ky++){
                            int oy=iy*st[0]+ky*di[0]-geom.padTop;if(oy<0||oy>=oh)continue;
                            int row=outBase+oy*ow,wrow=wBase+ky*kw;
                            for(int kx=0;kx<kw;kx++){
                                int ox=ix*st[1]+kx*di[1]-geom.padLeft;if(ox<0||ox>=ow)continue;
                                out[row+ox]+=xv*ww[wrow+kx];
                            }
                        }
                    }
                }
            }
        }
        if(b!=null){float[]bb=b.f();for(int bn=0;bn<N;bn++)for(int oc=0;oc<cout;oc++){float bv=bb[oc];if(bv==0f)continue;int base=(bn*cout+oc)*oh*ow;for(int z=0;z<oh*ow;z++)out[base+z]+=bv;}}
        put(n,e,V.f(new int[]{N,cout,oh,ow},out));
    }

    private record TransposeGeometry(int outH,int outW,int padTop,int padLeft,int padBottom,int padRight){}
    private static TransposeGeometry convTransposeGeometry(KAIOnnxLite.Node n,int ih,int iw,int kh,int kw,int sh,int sw,int dh,int dw,int oph,int opw){
        int kernelH=dh*(kh-1)+1,kernelW=dw*(kw-1)+1;
        int baseH=(ih-1)*sh+oph+kernelH,baseW=(iw-1)*sw+opw+kernelW;
        long[] rawPads=n.ints("pads"), rawOut=n.ints("output_shape");
        String auto=n.s("auto_pad","NOTSET");
        int pt=0,pl=0,pb=0,pr=0,oh,ow;
        if(rawPads.length!=0){if(rawPads.length!=4)throw new IllegalArgumentException("ConvTranspose pads="+Arrays.toString(rawPads));pt=(int)rawPads[0];pl=(int)rawPads[1];pb=(int)rawPads[2];pr=(int)rawPads[3];}
        if(rawOut.length!=0){
            if(rawOut.length!=2)throw new IllegalArgumentException("ConvTranspose output_shape="+Arrays.toString(rawOut));
            oh=(int)rawOut[0];ow=(int)rawOut[1];int totalH=baseH-oh,totalW=baseW-ow;
            if(rawPads.length==0){int[] hp=splitTransposePadding(totalH,auto),wp=splitTransposePadding(totalW,auto);pt=hp[0];pb=hp[1];pl=wp[0];pr=wp[1];}
            else {pb=totalH-pt;pr=totalW-pl;}
        } else if("SAME_UPPER".equals(auto)||"SAME_LOWER".equals(auto)){
            oh=ih*sh;ow=iw*sw;int[]hp=splitTransposePadding(baseH-oh,auto),wp=splitTransposePadding(baseW-ow,auto);pt=hp[0];pb=hp[1];pl=wp[0];pr=wp[1];
        } else if("VALID".equals(auto)||"NOTSET".equals(auto)||auto.isEmpty()){
            oh=baseH-pt-pb;ow=baseW-pl-pr;
        } else throw new UnsupportedOperationException("ConvTranspose auto_pad="+auto);
        if(pt<0||pl<0||pb<0||pr<0)throw new IllegalArgumentException("ConvTranspose negative pads="+Arrays.toString(new int[]{pt,pl,pb,pr}));
        return new TransposeGeometry(oh,ow,pt,pl,pb,pr);
    }
    private static int[] splitTransposePadding(int total,String auto){
        if(total<0)throw new IllegalArgumentException("ConvTranspose output_shape requires negative total padding="+total);
        if("SAME_LOWER".equals(auto)){int end=total/2;return new int[]{total-end,end};}
        int begin=total/2;return new int[]{begin,total-begin};
    }

    /** Package-private numerical hook used by the focused ConvTranspose self-test. */
    static Tensor convTransposeReference(Tensor input,Tensor weights,float[]bias,int[]strides,int[]pads,int[]dilations,int group,int[]outputPadding){
        int[]xs=input.shape(),ws=weights.shape();if(xs.length!=4||ws.length!=4)throw new IllegalArgumentException("rank");
        int N=xs[0],cin=xs[1],ih=xs[2],iw=xs[3],coutPerGroup=ws[1],cout=coutPerGroup*group,kh=ws[2],kw=ws[3];
        if(ws[0]!=cin||cin%group!=0)throw new IllegalArgumentException("channels/group");
        int sh=strides[0],sw=strides[1],pt=pads[0],pl=pads[1],pb=pads[2],pr=pads[3],dh=dilations[0],dw=dilations[1],oph=outputPadding[0],opw=outputPadding[1];
        int oh=(ih-1)*sh+oph+dh*(kh-1)+1-pt-pb,ow=(iw-1)*sw+opw+dw*(kw-1)+1-pl-pr;
        float[]src=input.dataInternal(),ww=weights.dataInternal(),out=new float[N*cout*oh*ow];int cinPerGroup=cin/group;
        for(int bn=0;bn<N;bn++)for(int ic=0;ic<cin;ic++){int grp=ic/cinPerGroup,ocBase=grp*coutPerGroup;for(int iy=0;iy<ih;iy++)for(int ix=0;ix<iw;ix++){float xv=src[((bn*cin+ic)*ih+iy)*iw+ix];for(int ocLocal=0;ocLocal<coutPerGroup;ocLocal++){int oc=ocBase+ocLocal,wBase=(ic*coutPerGroup+ocLocal)*kh*kw,outBase=(bn*cout+oc)*oh*ow;for(int ky=0;ky<kh;ky++){int oy=iy*sh+ky*dh-pt;if(oy<0||oy>=oh)continue;for(int kx=0;kx<kw;kx++){int ox=ix*sw+kx*dw-pl;if(ox>=0&&ox<ow)out[outBase+oy*ow+ox]+=xv*ww[wBase+ky*kw+kx];}}}}}
        if(bias!=null)for(int bn=0;bn<N;bn++)for(int oc=0;oc<cout;oc++){int base=(bn*cout+oc)*oh*ow;for(int z=0;z<oh*ow;z++)out[base+z]+=bias[oc];}
        return new Tensor(new int[]{N,cout,oh,ow},out);
    }
    private static int[] pads(KAIOnnxLite.Node n,int h,int w,int kh,int kw,int sh,int sw,int dh,int dw){long[] q=n.ints("pads");if(q.length==4)return new int[]{(int)q[0],(int)q[1],(int)q[2],(int)q[3]};String a=n.s("auto_pad","NOTSET");if(a.equals("NOTSET")||a.equals("VALID")||a.isEmpty())return new int[4];if(a.startsWith("SAME")){int oh=(int)Math.ceil(h/(double)sh),ow=(int)Math.ceil(w/(double)sw),nh=Math.max(0,(oh-1)*sh+dh*(kh-1)+1-h),nw=Math.max(0,(ow-1)*sw+dw*(kw-1)+1-w);int t=nh/2,l=nw/2;if(a.equals("SAME_LOWER")){t=nh-nh/2;l=nw-nw/2;}return new int[]{t,l,nh-t,nw-l};}throw new UnsupportedOperationException("auto_pad="+a);}

    private static void bn(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);if(x.shape.length<2)throw new IllegalArgumentException("BatchNormalization rank="+Arrays.toString(x.shape));int channels=x.shape[1];float[] scale=get(n,e,1).f(),bias=get(n,e,2).f(),mean=get(n,e,3).f(),variance=get(n,e,4).f();if(scale.length!=channels||bias.length!=channels||mean.length!=channels||variance.length!=channels)throw new IllegalArgumentException("BatchNormalization channels");float eps=n.f("epsilon",1e-5f);int inner=1;for(int d=2;d<x.shape.length;d++)inner=Math.multiplyExact(inner,x.shape[d]);int outer=x.shape[0];float[] src=x.f(),out=new float[src.length];int sampleStride=Math.multiplyExact(channels,inner);for(int b=0;b<outer;b++)for(int ch=0;ch<channels;ch++){float mul=(float)(scale[ch]/Math.sqrt((double)variance[ch]+eps));float add=bias[ch]-mean[ch]*mul;int base=b*sampleStride+ch*inner;for(int i=0;i<inner;i++)out[base+i]=src[base+i]*mul+add;}put(n,e,V.f(x.shape,out));}
    private static void prelu(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0),s=get(n,e,1);rank(x,4);float[] sl=s.f();if(sl.length!=1&&sl.length!=x.shape[1])throw new IllegalArgumentException("PRelu slope="+Arrays.toString(s.shape));KAIFaceTensor y=KAIFaceCpuPrimitives.prelu(new KAIFaceTensor(x.shape[1],x.shape[2],x.shape[3],x.f()),sl);put(n,e,V.f(x.shape,y.data()));}
    private interface U{float a(float x);} private interface B{float a(float x,float y);}
    private static void unary(KAIOnnxLite.Node n,Map<String,V>e,U f){V x=get(n,e,0);float[]o=new float[x.f().length];for(int i=0;i<o.length;i++)o[i]=f.a(x.f()[i]);put(n,e,V.f(x.shape,o));}
    private static void binary(KAIOnnxLite.Node n,Map<String,V>e,B f){V a=get(n,e,0),b=get(n,e,1);if(a.f==null||b.f==null)throw new IllegalArgumentException("binary float only");int[] os=bshape(a.shape,b.shape);float[] af=a.f(),bf=b.f(),o=new float[count(os)];if(Arrays.equals(a.shape,b.shape)){for(int i=0;i<o.length;i++)o[i]=f.a(af[i],bf[i]);}else if(af.length==1){float av=af[0];for(int i=0;i<o.length;i++)o[i]=f.a(av,bf[i]);}else if(bf.length==1){float bv=bf[0];for(int i=0;i<o.length;i++)o[i]=f.a(af[i],bv);}else{int r=os.length;int[] coord=new int[r],as=strides(a.shape),bs=strides(b.shape);int ao=r-a.shape.length,bo=r-b.shape.length;for(int idx=0;idx<o.length;idx++){int ai=0,bi=0;for(int d=0;d<r;d++){int ca=d<ao?0:(a.shape[d-ao]==1?0:coord[d]);int cb=d<bo?0:(b.shape[d-bo]==1?0:coord[d]);if(d>=ao)ai+=ca*as[d-ao];if(d>=bo)bi+=cb*bs[d-bo];}o[idx]=f.a(af[ai],bf[bi]);for(int d=r-1;d>=0;d--){if(++coord[d]<os[d])break;coord[d]=0;}}}put(n,e,V.f(os,o));}

    private static float erfApprox(float x){
        // Abramowitz/Stegun 7.1.26, sufficient for GELU-style ONNX graphs.
        double sign=x<0?-1.0:1.0,a=Math.abs((double)x);
        double t=1.0/(1.0+0.3275911*a);
        double y=1.0-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-a*a);
        return (float)(sign*y);
    }
    private static void layerNorm(KAIOnnxLite.Node n,Map<String,V>e){
        V x=get(n,e,0),scale=get(n,e,1),bias=opt(n,e,2);
        if(x.f==null||scale.f==null||(bias!=null&&bias.f==null))throw new IllegalArgumentException("LayerNormalization float only");
        int axis=(int)n.i("axis",-1);if(axis<0)axis+=x.shape.length;if(axis<0||axis>=x.shape.length)throw new IllegalArgumentException("LayerNormalization axis="+axis);
        int inner=1;for(int d=axis;d<x.shape.length;d++)inner=Math.multiplyExact(inner,x.shape[d]);
        int outer=x.f.length/inner;float[]sf=scale.f(),bf=bias==null?null:bias.f();
        if(sf.length!=1&&sf.length!=inner)throw new UnsupportedOperationException("LayerNormalization scale="+Arrays.toString(scale.shape)+" normalized="+inner);
        if(bf!=null&&bf.length!=1&&bf.length!=inner)throw new UnsupportedOperationException("LayerNormalization bias="+Arrays.toString(bias.shape)+" normalized="+inner);
        float eps=n.f("epsilon",1e-5f);float[]o=new float[x.f.length];float[]means=new float[outer],invstd=new float[outer];
        for(int q=0;q<outer;q++){int base=q*inner;double sum=0;for(int i=0;i<inner;i++)sum+=x.f[base+i];double mean=sum/inner,var=0;for(int i=0;i<inner;i++){double d=x.f[base+i]-mean;var+=d*d;}var/=inner;float inv=(float)(1.0/Math.sqrt(var+eps));means[q]=(float)mean;invstd[q]=inv;for(int i=0;i<inner;i++){float sc=sf.length==1?sf[0]:sf[i],bb=bf==null?0f:(bf.length==1?bf[0]:bf[i]);o[base+i]=(x.f[base+i]-(float)mean)*inv*sc+bb;}}
        if(n.outputs.isEmpty())throw new IllegalArgumentException("node no output");e.put(n.outputs.get(0),V.f(x.shape,o));
        if(n.outputs.size()>1&&!n.outputs.get(1).isEmpty()){int[]ms=Arrays.copyOf(x.shape,axis);if(ms.length==0)ms=new int[]{1};e.put(n.outputs.get(1),V.f(ms,means));}
        if(n.outputs.size()>2&&!n.outputs.get(2).isEmpty()){int[]vs=Arrays.copyOf(x.shape,axis);if(vs.length==0)vs=new int[]{1};e.put(n.outputs.get(2),V.f(vs,invstd));}
    }

    private static void clip(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);float lo=n.f("min",Float.NEGATIVE_INFINITY),hi=n.f("max",Float.POSITIVE_INFINITY);V mn=opt(n,e,1),mx=opt(n,e,2);if(mn!=null&&mn.f!=null&&mn.f.length>0)lo=mn.f[0];if(mx!=null&&mx.f!=null&&mx.f.length>0)hi=mx.f[0];final float a=lo,b=hi;unary(n,e,v->Math.max(a,Math.min(b,v)));}
    private static void flatten(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);int ax=(int)n.i("axis",1);if(ax<0)ax+=x.shape.length;if(ax<0||ax>x.shape.length)throw new IllegalArgumentException("Flatten axis="+ax);int a=1,b=1;for(int i=0;i<ax;i++)a*=x.shape[i];for(int i=ax;i<x.shape.length;i++)b*=x.shape[i];put(n,e,x.f!=null?V.f(new int[]{a,b},x.f):V.l(new int[]{a,b},x.l));}
    private static void gemm(KAIOnnxLite.Node n,Map<String,V>e){V A=get(n,e,0),W=get(n,e,1),C=opt(n,e,2);rank(A,2);rank(W,2);boolean ta=n.i("transA",0)!=0,tb=n.i("transB",0)!=0;float alpha=n.f("alpha",1),beta=n.f("beta",1);int m=ta?A.shape[1]:A.shape[0],k=ta?A.shape[0]:A.shape[1],k2=tb?W.shape[1]:W.shape[0],nn=tb?W.shape[0]:W.shape[1];if(k!=k2)throw new IllegalArgumentException("Gemm K");float[]o=new float[m*nn],aa=A.f(),ww=W.f();for(int i=0;i<m;i++)for(int j=0;j<nn;j++){double s=0;for(int q=0;q<k;q++){float av=ta?aa[q*A.shape[1]+i]:aa[i*A.shape[1]+q];float bv=tb?ww[j*W.shape[1]+q]:ww[q*W.shape[1]+j];s+=(double)av*bv;}o[i*nn+j]=(float)(alpha*s);}if(C!=null){float[]cc=C.f();for(int i=0;i<m;i++)for(int j=0;j<nn;j++)o[i*nn+j]+=beta*cc[cc.length==1?0:j];}put(n,e,V.f(new int[]{m,nn},o));}
    private static void matmul(KAIOnnxLite.Node n,Map<String,V>e){V A=get(n,e,0),Bv=get(n,e,1);if(A.f==null||Bv.f==null)throw new IllegalArgumentException("MatMul float only");Tensor r=matmulReference(new Tensor(A.shape,A.f),new Tensor(Bv.shape,Bv.f));put(n,e,V.f(r.shapeInternal(),r.dataInternal()));}
    /** Package-private ONNX MatMul reference with NumPy-style batch broadcasting. */
    static Tensor matmulReference(Tensor left,Tensor right){
        int[]as0=left.shapeInternal(),bs0=right.shapeInternal();if(as0.length<1||bs0.length<1)throw new IllegalArgumentException("MatMul rank");boolean aVector=as0.length==1,bVector=bs0.length==1;int[]as=aVector?new int[]{1,as0[0]}:as0,bs=bVector?new int[]{bs0[0],1}:bs0;int ar=as.length,br=bs.length,m=as[ar-2],k=as[ar-1],k2=bs[br-2],nn=bs[br-1];if(k!=k2)throw new IllegalArgumentException("MatMul K "+k+" != "+k2);int[]ab=Arrays.copyOf(as,ar-2),bb=Arrays.copyOf(bs,br-2),batch=bshape(ab,bb);int[]normOut=Arrays.copyOf(batch,batch.length+2);normOut[batch.length]=m;normOut[batch.length+1]=nn;float[]out=new float[count(normOut)],a=left.dataInternal(),b=right.dataInternal();int[]batchCoord=new int[batch.length];int batchCount=count(batch),aMatrix=m*k,bMatrix=k*nn;
        for(int bi=0;bi<batchCount;bi++){if(batch.length>0)unr(bi,batch,batchCoord);int aBatch=batchOffset(batchCoord,batch,ab),bBatch=batchOffset(batchCoord,batch,bb),aBase=aBatch*aMatrix,bBase=bBatch*bMatrix,oBase=bi*m*nn;for(int i=0;i<m;i++)for(int j=0;j<nn;j++){double sum=0;for(int q=0;q<k;q++)sum+=(double)a[aBase+i*k+q]*b[bBase+q*nn+j];out[oBase+i*nn+j]=(float)sum;}}
        int[]finalShape;if(aVector&&bVector)finalShape=new int[0];else if(aVector){finalShape=Arrays.copyOf(batch,batch.length+1);finalShape[batch.length]=nn;}else if(bVector){finalShape=Arrays.copyOf(batch,batch.length+1);finalShape[batch.length]=m;}else finalShape=normOut;return new Tensor(finalShape,out);
    }
    private static int batchOffset(int[]outCoord,int[]outShape,int[]inBatch){if(inBatch.length==0)return 0;int off=outShape.length-inBatch.length,idx=0;for(int d=0;d<inBatch.length;d++){int c=inBatch[d]==1?0:outCoord[d+off];idx=idx*inBatch[d]+c;}return idx;}
    private static void gap(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);rank(x,4);float[]o=KAIFaceCpuPrimitives.globalAveragePool(new KAIFaceTensor(x.shape[1],x.shape[2],x.shape[3],x.f()));put(n,e,V.f(new int[]{1,x.shape[1],1,1},o));}
    private static void pool(KAIOnnxLite.Node n,Map<String,V>e,boolean mx){V x=get(n,e,0);rank(x,4);int[]k=pair(n.ints("kernel_shape")),s=pair(n.ints("strides",1,1));long[]pp=n.ints("pads",0,0,0,0);KAIFaceTensor t=new KAIFaceTensor(x.shape[1],x.shape[2],x.shape[3],x.f());KAIFaceTensor y=mx?KAIFaceCpuPrimitives.maxPool2d(t,k[0],k[1],s[0],s[1],(int)pp[0],(int)pp[1],(int)pp[2],(int)pp[3]):KAIFaceCpuPrimitives.avgPool2d(t,k[0],k[1],s[0],s[1],(int)pp[0],(int)pp[1],(int)pp[2],(int)pp[3],n.i("count_include_pad",0)!=0);put(n,e,V.f(new int[]{1,y.channels(),y.height(),y.width()},y.data()));}
    private static void reshape(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]d=get(n,e,1).l();int[]s=new int[d.length];long known=1;int inf=-1;for(int i=0;i<d.length;i++){if(d[i]==0)s[i]=x.shape[i];else if(d[i]==-1){inf=i;s[i]=1;}else s[i]=(int)d[i];known*=s[i];}if(inf>=0)s[inf]=count(x.shape)/(int)known;if(count(s)!=count(x.shape))throw new IllegalArgumentException("reshape");put(n,e,x.f!=null?V.f(s,x.f):V.l(s,x.l));}
    private static void transpose(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]lp=n.ints("perm");int r=x.shape.length;int[]p=new int[r];if(lp.length==0)for(int i=0;i<r;i++)p[i]=r-1-i;else for(int i=0;i<r;i++)p[i]=(int)lp[i];int[]os=new int[r];for(int i=0;i<r;i++)os[i]=x.shape[p[i]];int total=count(os);int[]oc=new int[r],ic=new int[r];if(x.f!=null){float[]o=new float[total];for(int z=0;z<o.length;z++){unr(z,os,oc);for(int d=0;d<r;d++)ic[p[d]]=oc[d];o[z]=x.f[rav(ic,x.shape)];}put(n,e,V.f(os,o));}else{long[]o=new long[total];for(int z=0;z<o.length;z++){unr(z,os,oc);for(int d=0;d<r;d++)ic[p[d]]=oc[d];o[z]=x.l[rav(ic,x.shape)];}put(n,e,V.l(os,o));}}

    private static void constant(KAIOnnxLite.Node n,Map<String,V>e){KAIOnnxLite.Attr a=n.attrs.get("value");if(a==null||a.t==null)throw new UnsupportedOperationException("Constant without tensor value");put(n,e,V.of(a.t));}
    private static void shape(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]v=new long[x.shape.length];for(int i=0;i<v.length;i++)v[i]=x.shape[i];put(n,e,V.l(new int[]{v.length},v));}
    private static void gather(KAIOnnxLite.Node n,Map<String,V>e){V data=get(n,e,0),idx=get(n,e,1);int axis=normalizeAxis(n.i("axis",0),data.shape.length,"Gather");if(axis!=0||data.shape.length!=1)throw new UnsupportedOperationException("Gather currently supports rank1 axis0");long[] ids=idx.l();int[] os=idx.shape.clone();if(data.f!=null){float[]o=new float[ids.length];for(int i=0;i<o.length;i++){int j=(int)ids[i];if(j<0)j+=data.shape[0];o[i]=data.f[j];}put(n,e,V.f(os,o));}else{long[]o=new long[ids.length];for(int i=0;i<o.length;i++){int j=(int)ids[i];if(j<0)j+=data.shape[0];o[i]=data.l[j];}put(n,e,V.l(os,o));}}
    private static long[] axes(KAIOnnxLite.Node n,Map<String,V>e){V av=opt(n,e,1);return av!=null?av.l():n.ints("axes");}
    private static int normalizeAxis(long raw,int rank,String op){int axis=(int)raw;if(axis<0)axis+=rank;if(axis<0||axis>=rank)throw new IllegalArgumentException(op+" axis="+raw+" rank="+rank);return axis;}
    private static int[] normalizeAxes(long[]raw,int rank,String op,boolean emptyMeansAll){
        if(raw.length==0){if(!emptyMeansAll)return new int[0];int[]all=new int[rank];for(int i=0;i<rank;i++)all[i]=i;return all;}
        boolean[]seen=new boolean[rank];int[]out=new int[raw.length];for(int i=0;i<raw.length;i++){int a=normalizeAxis(raw[i],rank,op);if(seen[a])throw new IllegalArgumentException(op+" duplicate axis="+raw[i]);seen[a]=true;out[i]=a;}Arrays.sort(out);return out;
    }
    private static void unsqueeze(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]ax=axes(n,e);if(ax.length==0)throw new IllegalArgumentException("Unsqueeze axes");int nr=x.shape.length+ax.length;int[]norm=normalizeAxes(ax,nr,"Unsqueeze",false);boolean[]ins=new boolean[nr];for(int a:norm)ins[a]=true;int[]s=new int[nr];int j=0;for(int i=0;i<nr;i++)s[i]=ins[i]?1:x.shape[j++];put(n,e,x.f!=null?V.f(s,x.f):V.l(s,x.l));}
    private static void squeeze(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]ax=axes(n,e);boolean[]drop=new boolean[x.shape.length];if(ax.length==0){for(int i=0;i<x.shape.length;i++)drop[i]=x.shape[i]==1;}else for(int a:normalizeAxes(ax,x.shape.length,"Squeeze",false)){if(x.shape[a]!=1)throw new IllegalArgumentException("Squeeze axis="+a+" dim="+x.shape[a]);drop[a]=true;}int nr=0;for(boolean b:drop)if(!b)nr++;int[]s=new int[nr];for(int i=0,j=0;i<x.shape.length;i++)if(!drop[i])s[j++]=x.shape[i];put(n,e,x.f!=null?V.f(s,x.f):V.l(s,x.l));}
    private static void concat(KAIOnnxLite.Node n,Map<String,V>e){if(n.inputs.isEmpty())throw new IllegalArgumentException("Concat inputs");List<V>xs=new ArrayList<>();for(int i=0;i<n.inputs.size();i++)xs.add(get(n,e,i));int rank=xs.get(0).shape.length,axis=normalizeAxis(n.i("axis",0),rank,"Concat");int[]os=xs.get(0).shape.clone();int sum=0;boolean floats=xs.get(0).f!=null;for(V x:xs){if(x.shape.length!=rank||(x.f!=null)!=floats)throw new IllegalArgumentException("Concat type/rank");for(int d=0;d<rank;d++)if(d!=axis&&x.shape[d]!=os[d])throw new IllegalArgumentException("Concat shape");sum+=x.shape[axis];}os[axis]=sum;int inner=1;for(int d=axis+1;d<rank;d++)inner*=os[d];int outer=1;for(int d=0;d<axis;d++)outer*=os[d];if(floats){float[]o=new float[count(os)];for(int out=0;out<outer;out++){int dst=out*sum*inner;for(V x:xs){int len=x.shape[axis]*inner;System.arraycopy(x.f,out*len,o,dst,len);dst+=len;}}put(n,e,V.f(os,o));}else{long[]o=new long[count(os)];for(int out=0;out<outer;out++){int dst=out*sum*inner;for(V x:xs){int len=x.shape[axis]*inner;System.arraycopy(x.l,out*len,o,dst,len);dst+=len;}}put(n,e,V.l(os,o));}}
    private static void softmax(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);int axis=normalizeAxis(n.i("axis",-1),x.shape.length,"Softmax");int inner=1;for(int d=axis+1;d<x.shape.length;d++)inner*=x.shape[d];int dim=x.shape[axis];int outer=x.f.length/(dim*inner);float[]o=new float[x.f.length];for(int q=0;q<outer;q++)for(int in=0;in<inner;in++){int base=q*dim*inner+in;float max=-Float.MAX_VALUE;for(int j=0;j<dim;j++)max=Math.max(max,x.f[base+j*inner]);double sum=0;for(int j=0;j<dim;j++){double v=Math.exp(x.f[base+j*inner]-max);o[base+j*inner]=(float)v;sum+=v;}for(int j=0;j<dim;j++)o[base+j*inner]/=(float)sum;}put(n,e,V.f(x.shape,o));}
    private static void reduceMean(KAIOnnxLite.Node n,Map<String,V>e){
        V x=get(n,e,0);if(x.f==null)throw new IllegalArgumentException("ReduceMean float only");V av=opt(n,e,1);long[]raw=av!=null?av.l():n.ints("axes");boolean noop=n.i("noop_with_empty_axes",0)!=0,keep=n.i("keepdims",1)!=0;Tensor r=reduceMeanReference(new Tensor(x.shape,x.f),raw,keep,noop);put(n,e,V.f(r.shapeInternal(),r.dataInternal()));
    }
    /** Package-private numerical hook for ONNX ReduceMean axis normalization/self-tests. */
    static Tensor reduceMeanReference(Tensor input,long[]rawAxes,boolean keep,boolean noopWithEmptyAxes){
        int[]shape=input.shapeInternal();float[]src=input.dataInternal();long[]raw=rawAxes==null?new long[0]:rawAxes.clone();if(raw.length==0&&noopWithEmptyAxes)return new Tensor(shape,src);if(shape.length==0)return new Tensor(shape,src);int[]axes=normalizeAxes(raw,shape.length,"ReduceMean",true);boolean[]reduce=new boolean[shape.length];for(int a:axes)reduce[a]=true;int first=axes[0];boolean suffix=true;for(int d=first;d<shape.length;d++)if(!reduce[d]){suffix=false;break;}for(int d=0;d<first;d++)if(reduce[d]){suffix=false;break;}int[]os=reduceShape(shape,reduce,keep);float[]out=new float[count(os)];
        if(suffix){int inner=1;for(int d=first;d<shape.length;d++)inner=Math.multiplyExact(inner,shape[d]);int outer=src.length/inner;for(int q=0;q<outer;q++){double sum=0;int base=q*inner;for(int i=0;i<inner;i++)sum+=src[base+i];out[q]=(float)(sum/inner);}return new Tensor(os,out);}
        int divisor=1;for(int a:axes)divisor=Math.multiplyExact(divisor,shape[a]);int[]ic=new int[shape.length],oc=new int[os.length];for(int z=0;z<src.length;z++){unr(z,shape,ic);int oi=0;if(keep){for(int d=0;d<shape.length;d++)oc[oi++]=reduce[d]?0:ic[d];}else{for(int d=0;d<shape.length;d++)if(!reduce[d])oc[oi++]=ic[d];}out[rav(oc,os)]+=src[z];}for(int i=0;i<out.length;i++)out[i]/=divisor;return new Tensor(os,out);
    }
    private static int[] reduceShape(int[]shape,boolean[]reduce,boolean keep){if(keep){int[]o=shape.clone();for(int i=0;i<o.length;i++)if(reduce[i])o[i]=1;return o;}int n=0;for(boolean r:reduce)if(!r)n++;int[]o=new int[n];for(int i=0,j=0;i<shape.length;i++)if(!reduce[i])o[j++]=shape[i];return o;}
    private static void instanceNorm(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0),scale=get(n,e,1),bias=get(n,e,2);if(x.shape.length<3)throw new IllegalArgumentException("InstanceNormalization rank");int N=x.shape[0],C=x.shape[1],inner=1;for(int d=2;d<x.shape.length;d++)inner*=x.shape[d];if(scale.f().length!=C||bias.f().length!=C)throw new IllegalArgumentException("InstanceNormalization channels");float eps=n.f("epsilon",1e-5f);float[]src=x.f(),out=new float[src.length];for(int b=0;b<N;b++)for(int c=0;c<C;c++){int base=(b*C+c)*inner;double mean=0;for(int i=0;i<inner;i++)mean+=src[base+i];mean/=inner;double var=0;for(int i=0;i<inner;i++){double d=src[base+i]-mean;var+=d*d;}var/=inner;float mul=(float)(scale.f()[c]/Math.sqrt(var+eps));float add=(float)(bias.f()[c]-mean*mul);for(int i=0;i<inner;i++)out[base+i]=src[base+i]*mul+add;}put(n,e,V.f(x.shape,out));}
    private static void cast(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);int to=(int)n.i("to",KAIOnnxLite.FLOAT);if(to==KAIOnnxLite.FLOAT||to==KAIOnnxLite.FLOAT16||to==KAIOnnxLite.DOUBLE){if(x.f!=null){put(n,e,x);return;}float[]o=new float[x.l.length];for(int i=0;i<o.length;i++)o[i]=x.l[i];put(n,e,V.f(x.shape,o));return;}if(to==KAIOnnxLite.INT32||to==KAIOnnxLite.INT64||to==KAIOnnxLite.BOOL){if(x.l!=null){put(n,e,x);return;}long[]o=new long[x.f.length];for(int i=0;i<o.length;i++)o[i]=(long)x.f[i];put(n,e,V.l(x.shape,o));return;}throw new UnsupportedOperationException("Cast to="+to);}

    private static long[] longsInputOrAttr(KAIOnnxLite.Node n,Map<String,V>e,int input,String attr,long... def){
        V v=opt(n,e,input); if(v!=null) return v.l(); return n.ints(attr,def);
    }
    private static void slice(KAIOnnxLite.Node n,Map<String,V>e){
        V x=get(n,e,0); long[] starts=longsInputOrAttr(n,e,1,"starts"); long[] ends=longsInputOrAttr(n,e,2,"ends");
        if(starts.length==0||starts.length!=ends.length) throw new IllegalArgumentException("Slice starts/ends");
        long[] axes=longsInputOrAttr(n,e,3,"axes"); if(axes.length==0){axes=new long[starts.length];for(int i=0;i<axes.length;i++)axes[i]=i;}
        long[] steps=longsInputOrAttr(n,e,4,"steps"); if(steps.length==0){steps=new long[starts.length];Arrays.fill(steps,1);}
        if(axes.length!=starts.length||steps.length!=starts.length) throw new IllegalArgumentException("Slice axes/steps");
        int r=x.shape.length; int[] begin=new int[r], step=new int[r], os=x.shape.clone(); Arrays.fill(step,1);
        for(int i=0;i<starts.length;i++){
            int a=normalizeAxis(axes[i],r,"Slice");
            int st=(int)steps[i]; if(st<=0)throw new UnsupportedOperationException("Slice negative/zero step");
            long ss=starts[i], ee=ends[i], dim=x.shape[a];
            int b=(int)Math.max(0,Math.min(dim,ss<0?dim+ss:ss));
            long rawEnd=ee<0?dim+ee:ee; int en=(int)Math.max(0,Math.min(dim,rawEnd));
            begin[a]=b; step[a]=st; os[a]=Math.max(0,(en-b+st-1)/st);
        }
        int total=count(os); int[] oc=new int[r],ic=new int[r];
        if(x.f!=null){float[]o=new float[total];for(int z=0;z<total;z++){unr(z,os,oc);for(int d=0;d<r;d++)ic[d]=begin[d]+oc[d]*step[d];o[z]=x.f[rav(ic,x.shape)];}put(n,e,V.f(os,o));}
        else{long[]o=new long[total];for(int z=0;z<total;z++){unr(z,os,oc);for(int d=0;d<r;d++)ic[d]=begin[d]+oc[d]*step[d];o[z]=x.l[rav(ic,x.shape)];}put(n,e,V.l(os,o));}
    }
    private static void split(KAIOnnxLite.Node n,Map<String,V>e){
        V x=get(n,e,0); int axis=normalizeAxis(n.i("axis",0),x.shape.length,"Split");
        long[] sl=longsInputOrAttr(n,e,1,"split"); int parts=n.outputs.size(); int[] sizes=new int[parts];
        if(sl.length==0){if(x.shape[axis]%parts!=0)throw new IllegalArgumentException("Split equal");Arrays.fill(sizes,x.shape[axis]/parts);}else{if(sl.length!=parts)throw new IllegalArgumentException("Split sizes");for(int i=0;i<parts;i++)sizes[i]=(int)sl[i];}
        int sum=0;for(int q:sizes)sum+=q;if(sum!=x.shape[axis])throw new IllegalArgumentException("Split total");
        int inner=1;for(int d=axis+1;d<x.shape.length;d++)inner*=x.shape[d];int outer=1;for(int d=0;d<axis;d++)outer*=x.shape[d];int offsetAxis=0;
        for(int p=0;p<parts;p++){int[]os=x.shape.clone();os[axis]=sizes[p];int len=count(os);if(x.f!=null){float[]o=new float[len];for(int out=0;out<outer;out++)System.arraycopy(x.f,(out*x.shape[axis]+offsetAxis)*inner,o,out*sizes[p]*inner,sizes[p]*inner);e.put(n.outputs.get(p),V.f(os,o));}else{long[]o=new long[len];for(int out=0;out<outer;out++)System.arraycopy(x.l,(out*x.shape[axis]+offsetAxis)*inner,o,out*sizes[p]*inner,sizes[p]*inner);e.put(n.outputs.get(p),V.l(os,o));}offsetAxis+=sizes[p];}
    }
    private static void pad(KAIOnnxLite.Node n,Map<String,V>e){
        V x=get(n,e,0); String mode=n.s("mode","constant"); if(!"constant".equals(mode))throw new UnsupportedOperationException("Pad mode="+mode);
        long[] pp=longsInputOrAttr(n,e,1,"pads"); int r=x.shape.length;if(pp.length!=2*r)throw new IllegalArgumentException("Pad pads");
        float fv=0; long lv=0; V val=opt(n,e,2); if(val!=null){if(val.f!=null&&val.f.length>0)fv=val.f[0];else if(val.l!=null&&val.l.length>0)lv=val.l[0];}
        int[]os=new int[r],pre=new int[r];for(int d=0;d<r;d++){pre[d]=(int)pp[d];os[d]=Math.addExact(x.shape[d],Math.addExact((int)pp[d],(int)pp[d+r]));}
        int total=count(os);int[]ic=new int[r],oc=new int[r];
        if(x.f!=null){float[]o=new float[total];if(fv!=0)Arrays.fill(o,fv);for(int z=0;z<x.f.length;z++){unr(z,x.shape,ic);for(int d=0;d<r;d++)oc[d]=ic[d]+pre[d];o[rav(oc,os)]=x.f[z];}put(n,e,V.f(os,o));}
        else{long[]o=new long[total];if(lv!=0)Arrays.fill(o,lv);for(int z=0;z<x.l.length;z++){unr(z,x.shape,ic);for(int d=0;d<r;d++)oc[d]=ic[d]+pre[d];o[rav(oc,os)]=x.l[z];}put(n,e,V.l(os,o));}
    }
    private static void constantOfShape(KAIOnnxLite.Node n,Map<String,V>e){
        long[] ls=get(n,e,0).l();int[]s=new int[ls.length];for(int i=0;i<s.length;i++)s[i]=(int)ls[i];KAIOnnxLite.Attr a=n.attrs.get("value");
        if(a!=null&&a.t!=null&&(a.t.dataType==KAIOnnxLite.INT32||a.t.dataType==KAIOnnxLite.INT64||a.t.dataType==KAIOnnxLite.BOOL)){long v=a.t.longs().length==0?0:a.t.longs()[0];long[]o=new long[count(s)];if(v!=0)Arrays.fill(o,v);put(n,e,V.l(s,o));}
        else{float v=0;if(a!=null&&a.t!=null&&a.t.floats().length>0)v=a.t.floats()[0];float[]o=new float[count(s)];if(v!=0)Arrays.fill(o,v);put(n,e,V.f(s,o));}
    }
    private static void expand(KAIOnnxLite.Node n,Map<String,V>e){
        V x=get(n,e,0);long[]ls=get(n,e,1).l();int[]os=new int[ls.length];for(int i=0;i<os.length;i++)os[i]=(int)ls[i];int[]bs=bshape(x.shape,os);if(!Arrays.equals(bs,os))throw new IllegalArgumentException("Expand incompatible");int total=count(os),r=os.length,off=r-x.shape.length;int[]oc=new int[r],ic=new int[x.shape.length];int[]xs=strides(x.shape);
        if(x.f!=null){float[]o=new float[total];for(int z=0;z<total;z++){unr(z,os,oc);int idx=0;for(int d=0;d<x.shape.length;d++){int c=x.shape[d]==1?0:oc[d+off];idx+=c*xs[d];}o[z]=x.f[idx];}put(n,e,V.f(os,o));}
        else{long[]o=new long[total];for(int z=0;z<total;z++){unr(z,os,oc);int idx=0;for(int d=0;d<x.shape.length;d++){int c=x.shape[d]==1?0:oc[d+off];idx+=c*xs[d];}o[z]=x.l[idx];}put(n,e,V.l(os,o));}
    }
    private static void resize(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);rank(x,4);String mode=n.s("mode","nearest");String ctm=n.s("coordinate_transformation_mode","half_pixel");int[]os=x.shape.clone();V scales=opt(n,e,2),sizes=opt(n,e,3);if(sizes!=null&&sizes.l!=null&&sizes.l.length==4){for(int i=0;i<4;i++)os[i]=(int)sizes.l[i];}else if(scales!=null&&scales.f!=null&&scales.f.length==4){for(int i=0;i<4;i++)os[i]=Math.max(1,(int)Math.floor(x.shape[i]*scales.f[i]+1e-6));}else throw new UnsupportedOperationException("Resize requires 4D scales/sizes");if(os[0]!=x.shape[0]||os[1]!=x.shape[1])throw new UnsupportedOperationException("Resize N/C change");int N=x.shape[0],C=x.shape[1],ih=x.shape[2],iw=x.shape[3],oh=os[2],ow=os[3];float[]src=x.f(),out=new float[N*C*oh*ow];for(int b=0;b<N;b++)for(int c=0;c<C;c++){int inBase=(b*C+c)*ih*iw,outBase=(b*C+c)*oh*ow;for(int y=0;y<oh;y++){double sy=coord(y,ih,oh,ctm);if(mode.equals("nearest")){int iy=nearestIndex(sy,ih,n.s("nearest_mode","round_prefer_floor"));for(int xx=0;xx<ow;xx++){double sx=coord(xx,iw,ow,ctm);int ix=nearestIndex(sx,iw,n.s("nearest_mode","round_prefer_floor"));out[outBase+y*ow+xx]=src[inBase+iy*iw+ix];}}else if(mode.equals("linear")){int y0=clamp((int)Math.floor(sy),0,ih-1),y1=clamp(y0+1,0,ih-1);double fy=Math.max(0,Math.min(1,sy-Math.floor(sy)));for(int xx=0;xx<ow;xx++){double sx=coord(xx,iw,ow,ctm);int x0=clamp((int)Math.floor(sx),0,iw-1),x1=clamp(x0+1,0,iw-1);double fx=Math.max(0,Math.min(1,sx-Math.floor(sx)));double a=src[inBase+y0*iw+x0]*(1-fx)+src[inBase+y0*iw+x1]*fx;double bb=src[inBase+y1*iw+x0]*(1-fx)+src[inBase+y1*iw+x1]*fx;out[outBase+y*ow+xx]=(float)(a*(1-fy)+bb*fy);}}else throw new UnsupportedOperationException("Resize mode="+mode);}}put(n,e,V.f(os,out));}
    private static double coord(int out,int inSize,int outSize,String mode){return switch(mode){case "asymmetric"->out*(inSize/(double)outSize);case "align_corners"->outSize<=1?0:out*((inSize-1.0)/(outSize-1.0));case "half_pixel","pytorch_half_pixel"->(out+0.5)*(inSize/(double)outSize)-0.5;default->throw new UnsupportedOperationException("Resize coordinate_transformation_mode="+mode);};}
    private static int nearestIndex(double x,int size,String mode){double v=switch(mode){case "floor"->Math.floor(x);case "ceil"->Math.ceil(x);case "round_prefer_ceil"->Math.floor(x+0.5);case "round_prefer_floor"->Math.ceil(x-0.5);default->Math.ceil(x-0.5);};return clamp((int)v,0,size-1);}

    private static int[] pair(long[]a){if(a.length==1)return new int[]{(int)a[0],(int)a[0]};if(a.length!=2)throw new IllegalArgumentException("pair "+Arrays.toString(a));return new int[]{(int)a[0],(int)a[1]};}
    private static void rank(V v,int r){if(v.shape.length!=r)throw new IllegalArgumentException("rank "+Arrays.toString(v.shape));}
    private static int count(int[]s){int n=1;for(int d:s)n=Math.multiplyExact(n,d);return n;}
    private static int[] bshape(int[]a,int[]b){int r=Math.max(a.length,b.length),ai=a.length-1,bi=b.length-1;int[]o=new int[r];for(int i=r-1;i>=0;i--){int x=ai>=0?a[ai--]:1,y=bi>=0?b[bi--]:1;if(x!=y&&x!=1&&y!=1)throw new IllegalArgumentException("broadcast");o[i]=Math.max(x,y);}return o;}
    private static int[] strides(int[]s){int[]r=new int[s.length];int v=1;for(int i=s.length-1;i>=0;i--){r[i]=v;v*=s[i];}return r;}
    private static void unr(int i,int[]s,int[]c){for(int d=s.length-1;d>=0;d--){c[d]=i%s[d];i/=s[d];}}
    private static int rav(int[]c,int[]s){int i=0;for(int d=0;d<s.length;d++)i=i*s[d]+c[d];return i;}
    private static int clamp(int v,int lo,int hi){return Math.max(lo,Math.min(hi,v));}

    @Override public synchronized void close(){ if(cudaConv!=null) try{cudaConv.close();}catch(Throwable ignored){} }

    private static final class V {
        final int[] shape; final float[] f; final long[] l;
        private V(int[]s,float[]f,long[]l){this.shape=s.clone();this.f=f;this.l=l;if(count(s)!=(f!=null?f.length:l.length))throw new IllegalArgumentException("shape/data");}
        static V f(int[]s,float[]f){return new V(s,f,null);} static V l(int[]s,long[]l){return new V(s,null,l);}
        static V of(KAIOnnxLite.Tensor t){int[]s=new int[t.dims.length];for(int i=0;i<s.length;i++)s[i]=(int)t.dims[i];return switch(t.dataType){case KAIOnnxLite.FLOAT,KAIOnnxLite.FLOAT16,KAIOnnxLite.DOUBLE->f(s,t.floats());case KAIOnnxLite.INT32,KAIOnnxLite.INT64,KAIOnnxLite.BOOL->l(s,t.longs());default->throw new UnsupportedOperationException("initializer type="+t.dataType);};}
        float[] f(){if(f==null)throw new IllegalStateException("not f32");return f;} long[] l(){if(l==null)throw new IllegalStateException("not int");return l;}
    }
}
