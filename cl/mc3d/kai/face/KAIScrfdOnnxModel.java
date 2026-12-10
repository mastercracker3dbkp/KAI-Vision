package cl.mc3d.kai.face;

import java.io.IOException;
import java.nio.file.Path;
import java.util.*;

/**
 * Dependency-free native Java ONNX executor for SCRFD-class face detectors.
 * V6.32.0 intentionally starts with CPU authority; the detector contract keeps
 * acceleration independent so a certified CUDA route can be added without changing
 * search/video code.
 */
public final class KAIScrfdOnnxModel implements KAIScrfdInferenceModel {
    private final Path path;
    private final KAIOnnxLite.Model model;
    private final String input;
    private final List<String> outputs;
    private final Map<String,V> init = new LinkedHashMap<>();
    private final Map<String,Integer> ops = new LinkedHashMap<>();
    private final KAIScrfdCudaConvExecutor cudaConv;
    private volatile int cudaDecision; // 0=candidate, 1=promoted, -1=rejected/unavailable
    private volatile String cudaRejection = "";

    private KAIScrfdOnnxModel(Path path, KAIOnnxLite.Model model) {
        this.path = path;
        this.model = model;
        for (var e : model.graph.initializers.entrySet()) init.put(e.getKey(), V.of(e.getValue()));
        this.input = chooseInput(model.graph);
        this.outputs = List.copyOf(model.graph.outputs);
        if (input == null || outputs.size() < 6) throw new IllegalArgumentException("SCRFD ONNX I/O missing/unsupported outputs=" + outputs);
        for (var n : model.graph.nodes) {
            ops.merge(n.opType, 1, Integer::sum);
            if (!supported(n.opType)) throw new IllegalArgumentException("unsupported SCRFD ONNX op=" + n.opType + " all=" + ops);
        }
        this.cudaConv = KAIScrfdCudaConvExecutor.tryOpen();
        if (this.cudaConv == null) this.cudaDecision = -1;
    }

    public static KAIScrfdOnnxModel load(Path path) throws IOException {
        long t = System.nanoTime();
        KAIOnnxLite.Model m = KAIOnnxLite.load(path);
        KAIScrfdOnnxModel out = new KAIScrfdOnnxModel(path, m);
        System.out.printf(Locale.ROOT,
                "[KAI-SCRFD-ONNX] READY path=%s load.ms=%.3f input=%s outputs=%s nodes=%d ops=%s backend=%s%n",
                path.toAbsolutePath(), (System.nanoTime()-t)/1e6, out.input, out.outputs,
                m.graph.nodes.size(), out.ops, out.backendId());
        return out;
    }

    public Path path() { return path; }
    public String summary() { return "nativeSCRFD nodes=" + model.graph.nodes.size() + " ops=" + ops + " outputs=" + outputs; }

    @Override public String backendId() {
        if (cudaConv == null || cudaDecision < 0) return "KAI_NATIVE_SCRFD_ONNX_CPU_V6.32.0";
        if (cudaDecision > 0) return "KAI_NATIVE_SCRFD_ONNX_CUDA_CONV_V6.32.0";
        return "KAI_NATIVE_SCRFD_ONNX_CPU_CUDA_CANDIDATE_V6.32.0";
    }

    @Override
    public synchronized Run run(float[] nchwRgbNormalized, int width, int height) {
        if (nchwRgbNormalized == null || width <= 0 || height <= 0 || nchwRgbNormalized.length != 3*width*height) {
            throw new IllegalArgumentException("SCRFD input must be 1x3xHxW");
        }
        if (cudaConv == null || cudaDecision < 0) return runInternal(nchwRgbNormalized,width,height,false,backendId());
        if (cudaDecision > 0) {
            try { return runInternal(nchwRgbNormalized,width,height,true,backendId()); }
            catch (Throwable t) {
                cudaDecision=-1; cudaRejection=oneLine(t);
                System.out.println("[KAI-SCRFD-CUDA-GATE] runtimeRejected=true fallback=CPU reason="+cudaRejection);
                return runInternal(nchwRgbNormalized,width,height,false,backendId());
            }
        }

        // First real tensor is the authority gate: compare the complete graph outputs,
        // not an isolated synthetic convolution, then promote only if faster and close.
        Run cpu = runInternal(nchwRgbNormalized,width,height,false,"KAI_NATIVE_SCRFD_ONNX_CPU_GATE_V6.32.0");
        Run gpu;
        try { gpu = runInternal(nchwRgbNormalized,width,height,true,"KAI_NATIVE_SCRFD_ONNX_CUDA_CONV_CANDIDATE_V6.32.0"); }
        catch (Throwable t) {
            cudaDecision=-1; cudaRejection=oneLine(t);
            System.out.println("[KAI-SCRFD-CUDA-GATE] candidateFailed=true decision=CPU reason="+cudaRejection);
            return cpu;
        }
        GateStats gs=compareOutputs(cpu.outputs(),gpu.outputs());
        double minSpeedup=Double.parseDouble(System.getProperty("kai.face.scrfd.cuda.minSpeedup","1.05"));
        double maxAbsLimit=Double.parseDouble(System.getProperty("kai.face.scrfd.cuda.maxAbs","0.02"));
        double rmsLimit=Double.parseDouble(System.getProperty("kai.face.scrfd.cuda.rms","0.002"));
        double speedup=cpu.inferenceMs()/Math.max(1e-9,gpu.inferenceMs());
        boolean numerical=gs.maxAbs<=maxAbsLimit && gs.rms<=rmsLimit;
        boolean performance=speedup>=minSpeedup;
        if(numerical&&performance){cudaDecision=1;}
        else {cudaDecision=-1;cudaRejection="numerical="+numerical+" performance="+performance;}
        System.out.printf(Locale.ROOT,
                "[KAI-SCRFD-CUDA-GATE] cpu.ms=%.3f gpuHybrid.ms=%.3f speedup=%.3fx maxAbs=%.9g rms=%.9g numerical=%s performance=%s minSpeedup=%.3f decision=%s%n",
                cpu.inferenceMs(),gpu.inferenceMs(),speedup,gs.maxAbs,gs.rms,numerical,performance,minSpeedup,cudaDecision>0?"PROMOTED":"CPU");
        return cudaDecision>0 ? new Run(gpu.outputs(),gpu.inferenceMs(),backendId()) : cpu;
    }

    private Run runInternal(float[] nchwRgbNormalized,int width,int height,boolean useCudaConv,String backend) {
        long t = System.nanoTime();
        Map<String,V> env = new HashMap<>(init);
        env.put(input, V.f(new int[]{1,3,height,width}, nchwRgbNormalized));
        int index = 0;
        for (KAIOnnxLite.Node n : model.graph.nodes) {
            try { exec(n, env, useCudaConv); }
            catch (Throwable z) {
                throw new IllegalStateException("SCRFD node failed index="+index+" name="+n.name+" op="+n.opType+
                        " in="+n.inputs+" shapes="+inputShapes(n,env)+" out="+n.outputs+" cause="+z, z);
            }
            index++;
        }
        Map<String,Tensor> result = new LinkedHashMap<>();
        for (String name : outputs) {
            V v = env.get(name);
            if (v == null) throw new IllegalStateException("SCRFD output missing " + name);
            if (v.f == null) throw new IllegalStateException("SCRFD output is not float " + name);
            result.put(name, new Tensor(v.shape, v.f));
        }
        return new Run(result, (System.nanoTime()-t)/1e6, backend);
    }

    private record GateStats(double maxAbs,double rms) { }
    private static GateStats compareOutputs(Map<String,Tensor>a,Map<String,Tensor>b){
        double max=0,sum=0;long n=0;
        if(!a.keySet().equals(b.keySet()))return new GateStats(Double.POSITIVE_INFINITY,Double.POSITIVE_INFINITY);
        for(String k:a.keySet()){
            Tensor x=a.get(k),y=b.get(k); if(!Arrays.equals(x.shape(),y.shape())||x.dataInternal().length!=y.dataInternal().length)return new GateStats(Double.POSITIVE_INFINITY,Double.POSITIVE_INFINITY);
            float[] xf=x.dataInternal(),yf=y.dataInternal();
            for(int i=0;i<xf.length;i++){double d=Math.abs((double)xf[i]-yf[i]);if(!Double.isFinite(d))return new GateStats(Double.POSITIVE_INFINITY,Double.POSITIVE_INFINITY);max=Math.max(max,d);sum+=d*d;n++;}
        }
        return new GateStats(max,n==0?0:Math.sqrt(sum/n));
    }

    private static String oneLine(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return (r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');}

    private static boolean supported(String op) {
        return switch (op) {
            case "Conv","BatchNormalization","PRelu","Relu","LeakyRelu","Sigmoid","Clip",
                    "Add","Sub","Mul","Div","Flatten","Gemm","MatMul","GlobalAveragePool",
                    "AveragePool","MaxPool","Reshape","Transpose","Identity","Dropout",
                    "Constant","Shape","Gather","Unsqueeze","Squeeze","Concat","Softmax","ReduceMean",
                    "Resize","InstanceNormalization","Cast","Sqrt","Pow" -> true;
            default -> false;
        };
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
            case "BatchNormalization" -> bn(n,e);
            case "PRelu" -> prelu(n,e);
            case "Relu" -> unary(n,e,a->Math.max(0,a));
            case "LeakyRelu" -> { float alpha=n.f("alpha",0.01f); unary(n,e,a->a>=0?a:alpha*a); }
            case "Sigmoid" -> unary(n,e,a->(float)(1.0/(1.0+Math.exp(-a))));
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
            default -> throw new UnsupportedOperationException(n.opType);
        }
    }

    private void convCuda(KAIOnnxLite.Node n,Map<String,V>e){
        if(cudaConv==null)throw new IllegalStateException("SCRFD CUDA unavailable");
        V x=get(n,e,0),w=get(n,e,1),b=opt(n,e,2);rank(x,4);rank(w,4);if(x.shape[0]!=1)throw new UnsupportedOperationException("batch");
        int[] st=pair(n.ints("strides",1,1)),di=pair(n.ints("dilations",1,1));int g=(int)n.i("group",1);int kh=w.shape[2],kw=w.shape[3];
        int[] p=pads(n,x.shape[2],x.shape[3],kh,kw,st[0],st[1],di[0],di[1]);
        // Phoenix Conv currently accepts symmetric top/left padding geometry. SCRFD exports
        // used by KAI are symmetric; fail closed if a graph uses asymmetric padding.
        if(p[0]!=p[2]||p[1]!=p[3])throw new UnsupportedOperationException("CUDA asymmetric Conv padding "+Arrays.toString(p));
        String wn=n.inputs.get(1),bn=(n.inputs.size()>2&&!n.inputs.get(2).isEmpty())?n.inputs.get(2):null;
        KAIScrfdCudaConvExecutor.ConvResult r=cudaConv.conv(wn,bn,x.shape,x.f(),w.shape,w.f(),b==null?null:b.f(),st[0],st[1],p[0],p[1],di[0],di[1],g);
        put(n,e,V.f(r.shape(),r.data()));
    }

    private static void conv(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0),w=get(n,e,1),b=opt(n,e,2);rank(x,4);rank(w,4);if(x.shape[0]!=1)throw new UnsupportedOperationException("batch");int[] st=pair(n.ints("strides",1,1)),di=pair(n.ints("dilations",1,1));int g=(int)n.i("group",1);int kh=w.shape[2],kw=w.shape[3];int[] p=pads(n,x.shape[2],x.shape[3],kh,kw,st[0],st[1],di[0],di[1]);KAIFaceTensor y=KAIFaceCpuPrimitives.conv2d(KAIFaceTensor.wrapTrusted(x.shape[1],x.shape[2],x.shape[3],x.f()),w.f(),b==null?null:b.f(),w.shape[0],kh,kw,st[0],st[1],p[0],p[1],p[2],p[3],di[0],di[1],g);put(n,e,V.f(new int[]{1,y.channels(),y.height(),y.width()},y.dataInternal()));}
    private static int[] pads(KAIOnnxLite.Node n,int h,int w,int kh,int kw,int sh,int sw,int dh,int dw){long[] q=n.ints("pads");if(q.length==4)return new int[]{(int)q[0],(int)q[1],(int)q[2],(int)q[3]};String a=n.s("auto_pad","NOTSET");if(a.equals("NOTSET")||a.equals("VALID")||a.isEmpty())return new int[4];if(a.startsWith("SAME")){int oh=(int)Math.ceil(h/(double)sh),ow=(int)Math.ceil(w/(double)sw),nh=Math.max(0,(oh-1)*sh+dh*(kh-1)+1-h),nw=Math.max(0,(ow-1)*sw+dw*(kw-1)+1-w);int t=nh/2,l=nw/2;if(a.equals("SAME_LOWER")){t=nh-nh/2;l=nw-nw/2;}return new int[]{t,l,nh-t,nw-l};}throw new UnsupportedOperationException("auto_pad="+a);}

    private static void bn(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);if(x.shape.length<2)throw new IllegalArgumentException("BatchNormalization rank="+Arrays.toString(x.shape));int channels=x.shape[1];float[] scale=get(n,e,1).f(),bias=get(n,e,2).f(),mean=get(n,e,3).f(),variance=get(n,e,4).f();if(scale.length!=channels||bias.length!=channels||mean.length!=channels||variance.length!=channels)throw new IllegalArgumentException("BatchNormalization channels");float eps=n.f("epsilon",1e-5f);int inner=1;for(int d=2;d<x.shape.length;d++)inner=Math.multiplyExact(inner,x.shape[d]);int outer=x.shape[0];float[] src=x.f(),out=new float[src.length];int sampleStride=Math.multiplyExact(channels,inner);for(int b=0;b<outer;b++)for(int ch=0;ch<channels;ch++){float mul=(float)(scale[ch]/Math.sqrt((double)variance[ch]+eps));float add=bias[ch]-mean[ch]*mul;int base=b*sampleStride+ch*inner;for(int i=0;i<inner;i++)out[base+i]=src[base+i]*mul+add;}put(n,e,V.f(x.shape,out));}
    private static void prelu(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0),s=get(n,e,1);rank(x,4);float[] sl=s.f();if(sl.length!=1&&sl.length!=x.shape[1])throw new IllegalArgumentException("PRelu slope="+Arrays.toString(s.shape));KAIFaceTensor y=KAIFaceCpuPrimitives.prelu(KAIFaceTensor.wrapTrusted(x.shape[1],x.shape[2],x.shape[3],x.f()),sl);put(n,e,V.f(x.shape,y.dataInternal()));}
    private interface U{float a(float x);} private interface B{float a(float x,float y);}
    private static void unary(KAIOnnxLite.Node n,Map<String,V>e,U f){V x=get(n,e,0);float[]o=new float[x.f().length];for(int i=0;i<o.length;i++)o[i]=f.a(x.f()[i]);put(n,e,V.f(x.shape,o));}
    private static void binary(KAIOnnxLite.Node n,Map<String,V>e,B f){V a=get(n,e,0),b=get(n,e,1);if(a.f==null||b.f==null)throw new IllegalArgumentException("binary float only");int[] os=bshape(a.shape,b.shape);float[] af=a.f(),bf=b.f(),o=new float[count(os)];if(Arrays.equals(a.shape,b.shape)){for(int i=0;i<o.length;i++)o[i]=f.a(af[i],bf[i]);}else if(af.length==1){float av=af[0];for(int i=0;i<o.length;i++)o[i]=f.a(av,bf[i]);}else if(bf.length==1){float bv=bf[0];for(int i=0;i<o.length;i++)o[i]=f.a(af[i],bv);}else{int r=os.length;int[] coord=new int[r],as=strides(a.shape),bs=strides(b.shape);int ao=r-a.shape.length,bo=r-b.shape.length;for(int idx=0;idx<o.length;idx++){int ai=0,bi=0;for(int d=0;d<r;d++){int ca=d<ao?0:(a.shape[d-ao]==1?0:coord[d]);int cb=d<bo?0:(b.shape[d-bo]==1?0:coord[d]);if(d>=ao)ai+=ca*as[d-ao];if(d>=bo)bi+=cb*bs[d-bo];}o[idx]=f.a(af[ai],bf[bi]);for(int d=r-1;d>=0;d--){if(++coord[d]<os[d])break;coord[d]=0;}}}put(n,e,V.f(os,o));}

    private static void clip(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);float lo=n.f("min",Float.NEGATIVE_INFINITY),hi=n.f("max",Float.POSITIVE_INFINITY);V mn=opt(n,e,1),mx=opt(n,e,2);if(mn!=null&&mn.f!=null&&mn.f.length>0)lo=mn.f[0];if(mx!=null&&mx.f!=null&&mx.f.length>0)hi=mx.f[0];final float a=lo,b=hi;unary(n,e,v->Math.max(a,Math.min(b,v)));}
    private static void flatten(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);int ax=(int)n.i("axis",1);if(ax<0)ax+=x.shape.length;int a=1,b=1;for(int i=0;i<ax;i++)a*=x.shape[i];for(int i=ax;i<x.shape.length;i++)b*=x.shape[i];put(n,e,x.f!=null?V.f(new int[]{a,b},x.f):V.l(new int[]{a,b},x.l));}
    private static void gemm(KAIOnnxLite.Node n,Map<String,V>e){V A=get(n,e,0),W=get(n,e,1),C=opt(n,e,2);rank(A,2);rank(W,2);boolean ta=n.i("transA",0)!=0,tb=n.i("transB",0)!=0;float alpha=n.f("alpha",1),beta=n.f("beta",1);int m=ta?A.shape[1]:A.shape[0],k=ta?A.shape[0]:A.shape[1],k2=tb?W.shape[1]:W.shape[0],nn=tb?W.shape[0]:W.shape[1];if(k!=k2)throw new IllegalArgumentException("Gemm K");float[]o=new float[m*nn],aa=A.f(),ww=W.f();for(int i=0;i<m;i++)for(int j=0;j<nn;j++){double s=0;for(int q=0;q<k;q++){float av=ta?aa[q*A.shape[1]+i]:aa[i*A.shape[1]+q];float bv=tb?ww[j*W.shape[1]+q]:ww[q*W.shape[1]+j];s+=(double)av*bv;}o[i*nn+j]=(float)(alpha*s);}if(C!=null){float[]cc=C.f();for(int i=0;i<m;i++)for(int j=0;j<nn;j++)o[i*nn+j]+=beta*cc[cc.length==1?0:j];}put(n,e,V.f(new int[]{m,nn},o));}
    private static void matmul(KAIOnnxLite.Node n,Map<String,V>e){V A=get(n,e,0),W=get(n,e,1);rank(A,2);rank(W,2);int m=A.shape[0],k=A.shape[1],nn=W.shape[1];if(W.shape[0]!=k)throw new IllegalArgumentException("MatMul K");float[]o=new float[m*nn],a=A.f(),w=W.f();for(int i=0;i<m;i++)for(int j=0;j<nn;j++){double s=0;for(int q=0;q<k;q++)s+=(double)a[i*k+q]*w[q*nn+j];o[i*nn+j]=(float)s;}put(n,e,V.f(new int[]{m,nn},o));}
    private static void gap(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);rank(x,4);float[]o=KAIFaceCpuPrimitives.globalAveragePool(KAIFaceTensor.wrapTrusted(x.shape[1],x.shape[2],x.shape[3],x.f()));put(n,e,V.f(new int[]{1,x.shape[1],1,1},o));}
    private static void pool(KAIOnnxLite.Node n,Map<String,V>e,boolean mx){V x=get(n,e,0);rank(x,4);int[]k=pair(n.ints("kernel_shape")),s=pair(n.ints("strides",1,1));long[]pp=n.ints("pads",0,0,0,0);KAIFaceTensor t=KAIFaceTensor.wrapTrusted(x.shape[1],x.shape[2],x.shape[3],x.f());KAIFaceTensor y=mx?KAIFaceCpuPrimitives.maxPool2d(t,k[0],k[1],s[0],s[1],(int)pp[0],(int)pp[1],(int)pp[2],(int)pp[3]):KAIFaceCpuPrimitives.avgPool2d(t,k[0],k[1],s[0],s[1],(int)pp[0],(int)pp[1],(int)pp[2],(int)pp[3],n.i("count_include_pad",0)!=0);put(n,e,V.f(new int[]{1,y.channels(),y.height(),y.width()},y.dataInternal()));}
    private static void reshape(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]d=get(n,e,1).l();int[]s=new int[d.length];long known=1;int inf=-1;for(int i=0;i<d.length;i++){if(d[i]==0)s[i]=x.shape[i];else if(d[i]==-1){inf=i;s[i]=1;}else s[i]=(int)d[i];known*=s[i];}if(inf>=0)s[inf]=count(x.shape)/(int)known;if(count(s)!=count(x.shape))throw new IllegalArgumentException("reshape");put(n,e,x.f!=null?V.f(s,x.f):V.l(s,x.l));}
    private static void transpose(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]lp=n.ints("perm");int r=x.shape.length;int[]p=new int[r];if(lp.length==0)for(int i=0;i<r;i++)p[i]=r-1-i;else for(int i=0;i<r;i++)p[i]=(int)lp[i];int[]os=new int[r];for(int i=0;i<r;i++)os[i]=x.shape[p[i]];int total=count(os);int[]oc=new int[r],ic=new int[r];if(x.f!=null){float[]o=new float[total];for(int z=0;z<o.length;z++){unr(z,os,oc);for(int d=0;d<r;d++)ic[p[d]]=oc[d];o[z]=x.f[rav(ic,x.shape)];}put(n,e,V.f(os,o));}else{long[]o=new long[total];for(int z=0;z<o.length;z++){unr(z,os,oc);for(int d=0;d<r;d++)ic[p[d]]=oc[d];o[z]=x.l[rav(ic,x.shape)];}put(n,e,V.l(os,o));}}

    private static void constant(KAIOnnxLite.Node n,Map<String,V>e){KAIOnnxLite.Attr a=n.attrs.get("value");if(a==null||a.t==null)throw new UnsupportedOperationException("Constant without tensor value");put(n,e,V.of(a.t));}
    private static void shape(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]v=new long[x.shape.length];for(int i=0;i<v.length;i++)v[i]=x.shape[i];put(n,e,V.l(new int[]{v.length},v));}
    private static void gather(KAIOnnxLite.Node n,Map<String,V>e){V data=get(n,e,0),idx=get(n,e,1);int axis=(int)n.i("axis",0);if(axis<0)axis+=data.shape.length;if(axis!=0||data.shape.length!=1)throw new UnsupportedOperationException("Gather currently supports rank1 axis0");long[] ids=idx.l();int[] os=idx.shape.clone();if(data.f!=null){float[]o=new float[ids.length];for(int i=0;i<o.length;i++){int j=(int)ids[i];if(j<0)j+=data.shape[0];o[i]=data.f[j];}put(n,e,V.f(os,o));}else{long[]o=new long[ids.length];for(int i=0;i<o.length;i++){int j=(int)ids[i];if(j<0)j+=data.shape[0];o[i]=data.l[j];}put(n,e,V.l(os,o));}}
    private static long[] axes(KAIOnnxLite.Node n,Map<String,V>e){V av=opt(n,e,1);return av!=null?av.l():n.ints("axes");}
    private static void unsqueeze(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]ax=axes(n,e);if(ax.length==0)throw new IllegalArgumentException("Unsqueeze axes");int nr=x.shape.length+ax.length;boolean[]ins=new boolean[nr];for(long q:ax){int a=(int)q;if(a<0)a+=nr;if(a<0||a>=nr||ins[a])throw new IllegalArgumentException("Unsqueeze axis");ins[a]=true;}int[]s=new int[nr];int j=0;for(int i=0;i<nr;i++)s[i]=ins[i]?1:x.shape[j++];put(n,e,x.f!=null?V.f(s,x.f):V.l(s,x.l));}
    private static void squeeze(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]ax=axes(n,e);boolean[]drop=new boolean[x.shape.length];if(ax.length==0){for(int i=0;i<x.shape.length;i++)drop[i]=x.shape[i]==1;}else for(long q:ax){int a=(int)q;if(a<0)a+=x.shape.length;if(a<0||a>=x.shape.length||x.shape[a]!=1)throw new IllegalArgumentException("Squeeze axis");drop[a]=true;}int nr=0;for(boolean b:drop)if(!b)nr++;int[]s=new int[nr];for(int i=0,j=0;i<x.shape.length;i++)if(!drop[i])s[j++]=x.shape[i];put(n,e,x.f!=null?V.f(s,x.f):V.l(s,x.l));}
    private static void concat(KAIOnnxLite.Node n,Map<String,V>e){if(n.inputs.isEmpty())throw new IllegalArgumentException("Concat inputs");List<V>xs=new ArrayList<>();for(int i=0;i<n.inputs.size();i++)xs.add(get(n,e,i));int rank=xs.get(0).shape.length,axis=(int)n.i("axis",0);if(axis<0)axis+=rank;int[]os=xs.get(0).shape.clone();int sum=0;boolean floats=xs.get(0).f!=null;for(V x:xs){if(x.shape.length!=rank||(x.f!=null)!=floats)throw new IllegalArgumentException("Concat type/rank");for(int d=0;d<rank;d++)if(d!=axis&&x.shape[d]!=os[d])throw new IllegalArgumentException("Concat shape");sum+=x.shape[axis];}os[axis]=sum;int inner=1;for(int d=axis+1;d<rank;d++)inner*=os[d];int outer=1;for(int d=0;d<axis;d++)outer*=os[d];if(floats){float[]o=new float[count(os)];for(int out=0;out<outer;out++){int dst=out*sum*inner;for(V x:xs){int len=x.shape[axis]*inner;System.arraycopy(x.f,out*len,o,dst,len);dst+=len;}}put(n,e,V.f(os,o));}else{long[]o=new long[count(os)];for(int out=0;out<outer;out++){int dst=out*sum*inner;for(V x:xs){int len=x.shape[axis]*inner;System.arraycopy(x.l,out*len,o,dst,len);dst+=len;}}put(n,e,V.l(os,o));}}
    private static void softmax(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);int axis=(int)n.i("axis",-1);if(axis<0)axis+=x.shape.length;int inner=1;for(int d=axis+1;d<x.shape.length;d++)inner*=x.shape[d];int dim=x.shape[axis];int outer=x.f.length/(dim*inner);float[]o=new float[x.f.length];for(int q=0;q<outer;q++)for(int in=0;in<inner;in++){int base=q*dim*inner+in;float max=-Float.MAX_VALUE;for(int j=0;j<dim;j++)max=Math.max(max,x.f[base+j*inner]);double sum=0;for(int j=0;j<dim;j++){double v=Math.exp(x.f[base+j*inner]-max);o[base+j*inner]=(float)v;sum+=v;}for(int j=0;j<dim;j++)o[base+j*inner]/=(float)sum;}put(n,e,V.f(x.shape,o));}
    private static void reduceMean(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);V av=opt(n,e,1);long[]axes=av!=null?av.l():n.ints("axes");if(axes.length==0)throw new UnsupportedOperationException("ReduceMean all-axes not implemented");boolean keep=n.i("keepdims",1)!=0;if(x.shape.length==4&&axes.length==2&&((axes[0]==2&&axes[1]==3)||(axes[0]==3&&axes[1]==2))){float[]o=KAIFaceCpuPrimitives.globalAveragePool(KAIFaceTensor.wrapTrusted(x.shape[1],x.shape[2],x.shape[3],x.f()));put(n,e,V.f(keep?new int[]{x.shape[0],x.shape[1],1,1}:new int[]{x.shape[0],x.shape[1]},o));return;}throw new UnsupportedOperationException("ReduceMean axes="+Arrays.toString(axes));}
    private static void instanceNorm(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0),scale=get(n,e,1),bias=get(n,e,2);if(x.shape.length<3)throw new IllegalArgumentException("InstanceNormalization rank");int N=x.shape[0],C=x.shape[1],inner=1;for(int d=2;d<x.shape.length;d++)inner*=x.shape[d];if(scale.f().length!=C||bias.f().length!=C)throw new IllegalArgumentException("InstanceNormalization channels");float eps=n.f("epsilon",1e-5f);float[]src=x.f(),out=new float[src.length];for(int b=0;b<N;b++)for(int c=0;c<C;c++){int base=(b*C+c)*inner;double mean=0;for(int i=0;i<inner;i++)mean+=src[base+i];mean/=inner;double var=0;for(int i=0;i<inner;i++){double d=src[base+i]-mean;var+=d*d;}var/=inner;float mul=(float)(scale.f()[c]/Math.sqrt(var+eps));float add=(float)(bias.f()[c]-mean*mul);for(int i=0;i<inner;i++)out[base+i]=src[base+i]*mul+add;}put(n,e,V.f(x.shape,out));}
    private static void cast(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);int to=(int)n.i("to",KAIOnnxLite.FLOAT);if(to==KAIOnnxLite.FLOAT||to==KAIOnnxLite.FLOAT16||to==KAIOnnxLite.DOUBLE){if(x.f!=null){put(n,e,x);return;}float[]o=new float[x.l.length];for(int i=0;i<o.length;i++)o[i]=x.l[i];put(n,e,V.f(x.shape,o));return;}if(to==KAIOnnxLite.INT32||to==KAIOnnxLite.INT64||to==KAIOnnxLite.BOOL){if(x.l!=null){put(n,e,x);return;}long[]o=new long[x.f.length];for(int i=0;i<o.length;i++)o[i]=(long)x.f[i];put(n,e,V.l(x.shape,o));return;}throw new UnsupportedOperationException("Cast to="+to);}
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

    private static final class V {
        final int[] shape; final float[] f; final long[] l;
        private V(int[]s,float[]f,long[]l){this.shape=s.clone();this.f=f;this.l=l;if(count(s)!=(f!=null?f.length:l.length))throw new IllegalArgumentException("shape/data");}
        static V f(int[]s,float[]f){return new V(s,f,null);} static V l(int[]s,long[]l){return new V(s,null,l);}
        static V of(KAIOnnxLite.Tensor t){int[]s=new int[t.dims.length];for(int i=0;i<s.length;i++)s[i]=(int)t.dims[i];return switch(t.dataType){case KAIOnnxLite.FLOAT,KAIOnnxLite.FLOAT16,KAIOnnxLite.DOUBLE->f(s,t.floats());case KAIOnnxLite.INT32,KAIOnnxLite.INT64,KAIOnnxLite.BOOL->l(s,t.longs());default->throw new UnsupportedOperationException("initializer type="+t.dataType);};}
        float[] f(){if(f==null)throw new IllegalStateException("not f32");return f;} long[] l(){if(l==null)throw new IllegalStateException("not int");return l;}
    }
}
