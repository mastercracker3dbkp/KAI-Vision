package cl.mc3d.kai.face;

import java.io.IOException;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.*;

/** Native KAI executor for SFace ONNX. ONNX is graph/weights only; no ONNX Runtime/OpenCV DNN. */
public final class KAISFaceOnnxModel implements KAIFaceEmbeddingModel {
    public static final String OFFICIAL_FILE="face_recognition_sface_2021dec.onnx";
    public static final String OFFICIAL_SHA256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79";
    public static final int EXPECTED_EMBEDDING_DIM=128;
    private final Path path; private final KAIOnnxLite.Model model; private final String input,output,sha; private final Map<String,V> init=new LinkedHashMap<>(); private final Map<String,Integer> ops=new LinkedHashMap<>();
    private final KAISFaceCudaExecutor cuda;
    private enum CudaState { UNTESTED, PROMOTED, REJECTED }
    private volatile CudaState cudaState = CudaState.UNTESTED;
    private final Object cudaGateLock = new Object();

    private KAISFaceOnnxModel(Path p,KAIOnnxLite.Model m,String sha){this.path=p;this.model=m;this.sha=sha;for(var e:m.graph.initializers.entrySet())init.put(e.getKey(),V.of(e.getValue()));this.input=chooseInput(m.graph);this.output=m.graph.outputs.isEmpty()?null:m.graph.outputs.get(0);for(var n:m.graph.nodes)ops.merge(n.opType,1,Integer::sum);if(input==null||output==null)throw new IllegalArgumentException("SFace ONNX I/O missing");for(String op:ops.keySet())if(!supported(op))throw new IllegalArgumentException("unsupported SFace ONNX op="+op+" all="+ops);this.cuda=KAISFaceCudaExecutor.tryOpen(m,input,output);}
    public static KAISFaceOnnxModel load(Path p) throws IOException {long t=System.nanoTime();KAIOnnxLite.Model m=KAIOnnxLite.load(p);String s=sha(p);KAISFaceOnnxModel r=new KAISFaceOnnxModel(p,m,s);System.out.printf(Locale.ROOT,"[KAI-SFACE-ONNX] READY path=%s load.ms=%.3f sha256=%s official=%s input=%s output=%s nodes=%d ops=%s backend=%s cpuThreads=%d parallelMinWork=%d%n",p.toAbsolutePath(),(System.nanoTime()-t)/1e6,s,OFFICIAL_SHA256.equalsIgnoreCase(s),r.input,r.output,m.graph.nodes.size(),r.ops,r.cuda==null?"KAI_NATIVE_CPU_OPT_V6.32.0":"KAI_NATIVE_CUDA_CANDIDATE_V6.32.0",KAIFaceCpuPrimitives.configuredThreads(),KAIFaceCpuPrimitives.parallelMinWork());return r;}
    public Path path(){return path;} public String summary(){return "nativeSFace sha256="+sha+" nodes="+model.graph.nodes.size()+" ops="+ops;}
    /** Current physical execution selected by the numerical/performance gate. */
    public String executionBackend(){
        if(cuda==null)return "CPU";
        return switch(cudaState){case PROMOTED->"CUDA";case REJECTED->"CPU";case UNTESTED->"CUDA_CANDIDATE_UNTESTED";};
    }

    @Override public float[] embed(KAIFaceTensor x){
        if(x==null||x.channels()!=3||x.height()!=112||x.width()!=112)throw new IllegalArgumentException("SFace input must be 1x3x112x112");
        if(cuda==null||cudaState==CudaState.REJECTED)return embedCpu(x,true).embedding;
        if(cudaState==CudaState.PROMOTED){
            try{KAISFaceCudaExecutor.Run r=cuda.run(x.dataInternal());validateEmbedding(r.embedding());System.out.printf(Locale.ROOT,"[KAI-SFACE] EMBED dim=128 ms=%.3f backend=KAI_NATIVE_ONNX_CUDA_RESIDENT_V6.32.0 route=ONE_H2D_ONE_D2H%n",r.ms());return r.embedding();}
            catch(Throwable z){cudaState=CudaState.REJECTED;System.out.println("[KAI-SFACE-CUDA] runtimeFail=true fallback=CPU reason="+oneLine(z));return embedCpu(x,true).embedding;}
        }
        synchronized(cudaGateLock){
            if(cudaState==CudaState.PROMOTED)return embed(x);if(cudaState==CudaState.REJECTED)return embedCpu(x,true).embedding;
            CpuRun cpu=embedCpu(x,false);
            try{
                KAISFaceCudaExecutor.Run warm=cuda.run(x.dataInternal());
                KAISFaceCudaExecutor.Run gpu=cuda.run(x.dataInternal());validateEmbedding(gpu.embedding());
                double maxAbs=0,dot=0,aa=0,bb=0;for(int i=0;i<128;i++){double a=cpu.embedding[i],b=gpu.embedding()[i];maxAbs=Math.max(maxAbs,Math.abs(a-b));dot+=a*b;aa+=a*a;bb+=b*b;}double cos=dot/(Math.sqrt(aa)*Math.sqrt(bb));double speedup=cpu.ms/gpu.ms();
                double minSpeedup=Double.parseDouble(System.getProperty("kai.face.cuda.minSpeedup","1.05"));double maxAbsLimit=Double.parseDouble(System.getProperty("kai.face.cuda.maxAbs","0.05"));double minCos=Double.parseDouble(System.getProperty("kai.face.cuda.minCosine","0.999"));
                boolean numerical=Double.isFinite(cos)&&cos>=minCos&&maxAbs<=maxAbsLimit;boolean performance=gpu.ms()*minSpeedup<=cpu.ms;cudaState=numerical&&performance?CudaState.PROMOTED:CudaState.REJECTED;
                System.out.printf(Locale.ROOT,"[KAI-SFACE-CUDA-GATE] cpu.ms=%.3f gpu.warm.ms=%.3f gpu.ms=%.3f speedup=%.3fx maxAbs=%.9g embeddingCosine=%.9f numerical=%s performance=%s minSpeedup=%.3f decision=%s%n",cpu.ms,warm.ms(),gpu.ms(),speedup,maxAbs,cos,numerical,performance,minSpeedup,cudaState);
                if(cudaState==CudaState.PROMOTED){System.out.printf(Locale.ROOT,"[KAI-SFACE] EMBED dim=128 ms=%.3f backend=KAI_NATIVE_ONNX_CUDA_RESIDENT_V6.32.0 route=ONE_H2D_ONE_D2H%n",gpu.ms());return gpu.embedding();}
            }catch(Throwable z){cudaState=CudaState.REJECTED;System.out.println("[KAI-SFACE-CUDA-GATE] decision=REJECTED fallback=CPU reason="+oneLine(z));}
            System.out.printf(Locale.ROOT,"[KAI-SFACE] EMBED dim=128 ms=%.3f backend=KAI_NATIVE_ONNX_CPU_OPT_V6.32.0 threads=%d cudaGate=%s%n",cpu.ms,KAIFaceCpuPrimitives.configuredThreads(),cudaState);return cpu.embedding;
        }
    }

    @Override public int preferredBatchSize(){
        return Math.max(1, Integer.getInteger("kai.face.sface.batch.max", 16));
    }

    @Override public String batchBackend(){
        return "KAI_SFACE_MICROBATCH_V6.32.0";
    }

    @Override public List<float[]> embedBatch(List<KAIFaceTensor> faces){
        if(faces==null)throw new IllegalArgumentException("faces required");
        if(faces.isEmpty())return List.of();
        int max=preferredBatchSize();
        List<float[]> out=new ArrayList<>(faces.size());
        long t=System.nanoTime();
        for(int base=0;base<faces.size();base+=max){
            int end=Math.min(faces.size(),base+max);
            for(int i=base;i<end;i++)out.add(embed(faces.get(i)));
        }
        System.out.printf(Locale.ROOT,"[KAI-SFACE-BATCH] faces=%d chunkMax=%d ms=%.3f backend=%s nativeTensorBatch=false route=BOUNDED_MICROBATCH%n",faces.size(),max,(System.nanoTime()-t)/1e6,batchBackend());
        return out;
    }

    private record CpuRun(float[] embedding,double ms){}
    private CpuRun embedCpu(KAIFaceTensor x,boolean log){long t=System.nanoTime();Map<String,V> e=new HashMap<>(init);e.put(input,V.f(new int[]{1,3,112,112},x.dataInternal()));int i=0;for(var n:model.graph.nodes){try{exec(n,e);}catch(Throwable z){throw new IllegalStateException("SFace node failed index="+i+" name="+n.name+" op="+n.opType+" in="+n.inputs+" inputShapes="+inputShapes(n,e)+" out="+n.outputs+" cause="+z,z);}i++;}V y=e.get(output);if(y==null)throw new IllegalStateException("SFace output missing "+output);float[] out=y.f().clone();validateEmbedding(out);double ms=(System.nanoTime()-t)/1e6;if(log)System.out.printf(Locale.ROOT,"[KAI-SFACE] EMBED dim=128 ms=%.3f backend=KAI_NATIVE_ONNX_CPU_OPT_V6.32.0 threads=%d%n",ms,KAIFaceCpuPrimitives.configuredThreads());return new CpuRun(out,ms);}
    private static void validateEmbedding(float[] out){if(out==null||out.length!=128)throw new IllegalStateException("SFace embedding expected 128 got "+(out==null?"null":out.length));for(float v:out)if(!Float.isFinite(v))throw new IllegalStateException("non-finite embedding");}
    private static String oneLine(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return (r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');}

    private static boolean supported(String o){return switch(o){case "Conv","BatchNormalization","PRelu","Relu","Add","Sub","Mul","Flatten","Gemm","MatMul","GlobalAveragePool","AveragePool","MaxPool","Reshape","Transpose","Identity","Dropout"->true;default->false;};}
    private static String chooseInput(KAIOnnxLite.Graph g){for(String s:g.inputs)if(!g.initializers.containsKey(s))return s;return null;}
    private static String inputShapes(KAIOnnxLite.Node n,Map<String,V>e){StringBuilder b=new StringBuilder("[");for(int i=0;i<n.inputs.size();i++){if(i>0)b.append(',');String k=n.inputs.get(i);V v=e.get(k);b.append(k).append('=').append(v==null?"<missing>":Arrays.toString(v.shape));}return b.append(']').toString();}
    private static V get(KAIOnnxLite.Node n,Map<String,V> e,int i){if(i>=n.inputs.size())throw new IllegalArgumentException("missing input "+i);V v=e.get(n.inputs.get(i));if(v==null)throw new IllegalArgumentException("unresolved "+n.inputs.get(i));return v;}
    private static V opt(KAIOnnxLite.Node n,Map<String,V> e,int i){if(i>=n.inputs.size()||n.inputs.get(i).isEmpty())return null;return e.get(n.inputs.get(i));}
    private static void put(KAIOnnxLite.Node n,Map<String,V>e,V v){if(n.outputs.isEmpty())throw new IllegalArgumentException("node no output");e.put(n.outputs.get(0),v);}
    private static void exec(KAIOnnxLite.Node n,Map<String,V>e){switch(n.opType){case"Conv"->conv(n,e);case"BatchNormalization"->bn(n,e);case"PRelu"->prelu(n,e);case"Relu"->unary(n,e,a->Math.max(0,a));case"Add"->binary(n,e,(a,b)->a+b);case"Sub"->binary(n,e,(a,b)->a-b);case"Mul"->binary(n,e,(a,b)->a*b);case"Flatten"->flatten(n,e);case"Gemm"->gemm(n,e);case"MatMul"->matmul(n,e);case"GlobalAveragePool"->gap(n,e);case"AveragePool"->pool(n,e,false);case"MaxPool"->pool(n,e,true);case"Reshape"->reshape(n,e);case"Transpose"->transpose(n,e);case"Identity","Dropout"->put(n,e,get(n,e,0));default->throw new UnsupportedOperationException(n.opType);}}

    private static void conv(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0),w=get(n,e,1),b=opt(n,e,2);rank(x,4);rank(w,4);if(x.shape[0]!=1)throw new UnsupportedOperationException("batch");int[] st=pair(n.ints("strides",1,1)),di=pair(n.ints("dilations",1,1));int g=(int)n.i("group",1);int kh=w.shape[2],kw=w.shape[3];int[] p=pads(n,x.shape[2],x.shape[3],kh,kw,st[0],st[1],di[0],di[1]);KAIFaceTensor y=KAIFaceCpuPrimitives.conv2d(KAIFaceTensor.wrapTrusted(x.shape[1],x.shape[2],x.shape[3],x.f()),w.f(),b==null?null:b.f(),w.shape[0],kh,kw,st[0],st[1],p[0],p[1],p[2],p[3],di[0],di[1],g);put(n,e,V.f(new int[]{1,y.channels(),y.height(),y.width()},y.dataInternal()));}
    private static int[] pads(KAIOnnxLite.Node n,int h,int w,int kh,int kw,int sh,int sw,int dh,int dw){long[] q=n.ints("pads");if(q.length==4)return new int[]{(int)q[0],(int)q[1],(int)q[2],(int)q[3]};String a=n.s("auto_pad","NOTSET");if(a.equals("NOTSET")||a.equals("VALID")||a.isEmpty())return new int[4];if(a.startsWith("SAME")){int oh=(int)Math.ceil(h/(double)sh),ow=(int)Math.ceil(w/(double)sw),nh=Math.max(0,(oh-1)*sh+dh*(kh-1)+1-h),nw=Math.max(0,(ow-1)*sw+dw*(kw-1)+1-w);int t=nh/2,l=nw/2;if(a.equals("SAME_LOWER")){t=nh-nh/2;l=nw-nw/2;}return new int[]{t,l,nh-t,nw-l};}throw new UnsupportedOperationException("auto_pad="+a);}
    /** ONNX BatchNormalization supports tensors with rank >= 2. Channel axis is 1 (N,C,*).
     * SFace uses ordinary rank-4 BN throughout the CNN and a final rank-2 BN
     * after Gemm: [1,128] -> [1,128].
     */
    private static void bn(KAIOnnxLite.Node n,Map<String,V>e){
        V x=get(n,e,0);
        if(x.shape.length<2)throw new IllegalArgumentException("BatchNormalization rank="+Arrays.toString(x.shape));
        int channels=x.shape[1];
        float[] scale=get(n,e,1).f(),bias=get(n,e,2).f(),mean=get(n,e,3).f(),variance=get(n,e,4).f();
        if(scale.length!=channels||bias.length!=channels||mean.length!=channels||variance.length!=channels)
            throw new IllegalArgumentException("BatchNormalization channels="+channels+
                    " scale="+scale.length+" bias="+bias.length+" mean="+mean.length+" var="+variance.length+
                    " inputShape="+Arrays.toString(x.shape));
        float eps=n.f("epsilon",1e-5f);
        if(!(eps>0.0f)||!Float.isFinite(eps))throw new IllegalArgumentException("BatchNormalization epsilon="+eps);
        int inner=1;for(int d=2;d<x.shape.length;d++)inner=Math.multiplyExact(inner,x.shape[d]);
        int outer=x.shape[0];
        float[] src=x.f(),out=new float[src.length];
        int sampleStride=Math.multiplyExact(channels,inner);
        for(int b=0;b<outer;b++)for(int ch=0;ch<channels;ch++){
            double vv=(double)variance[ch]+eps;
            if(!(vv>0.0)||!Double.isFinite(vv))throw new IllegalArgumentException("BatchNormalization variance ch="+ch+" value="+variance[ch]+" eps="+eps);
            float mul=(float)(scale[ch]/Math.sqrt(vv));
            float add=bias[ch]-mean[ch]*mul;
            int base=b*sampleStride+ch*inner;
            for(int i=0;i<inner;i++)out[base+i]=src[base+i]*mul+add;
        }
        put(n,e,V.f(x.shape,out));
    }
    private static void prelu(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0),s=get(n,e,1);rank(x,4);float[] sl=s.f();if(sl.length!=1&&sl.length!=x.shape[1])throw new IllegalArgumentException("PRelu slope="+Arrays.toString(s.shape));KAIFaceTensor y=KAIFaceCpuPrimitives.prelu(KAIFaceTensor.wrapTrusted(x.shape[1],x.shape[2],x.shape[3],x.f()),sl);put(n,e,V.f(x.shape,y.dataInternal()));}
    private interface U{float a(float x);} private interface B{float a(float x,float y);} private static void unary(KAIOnnxLite.Node n,Map<String,V>e,U f){V x=get(n,e,0);float[]o=new float[x.f().length];for(int i=0;i<o.length;i++)o[i]=f.a(x.f()[i]);put(n,e,V.f(x.shape,o));}
    private static void binary(KAIOnnxLite.Node n,Map<String,V>e,B f){
        V a=get(n,e,0),b=get(n,e,1);int[] os=bshape(a.shape,b.shape);float[] af=a.f(),bf=b.f(),o=new float[count(os)];
        // Fast paths cover SFace's input Sub/Mul broadcasts without allocating
        // coordinate arrays per element. Arithmetic order is unchanged.
        if(Arrays.equals(a.shape,b.shape)){
            for(int i=0;i<o.length;i++)o[i]=f.a(af[i],bf[i]);
        }else if(af.length==1){
            float av=af[0];for(int i=0;i<o.length;i++)o[i]=f.a(av,bf[i]);
        }else if(bf.length==1){
            float bv=bf[0];for(int i=0;i<o.length;i++)o[i]=f.a(af[i],bv);
        }else if(os.length==4 && a.shape.length==4 && b.shape.length==4
                && os[0]==1 && a.shape[0]==1 && b.shape[0]==1
                && a.shape[1]==os[1] && a.shape[2]==os[2] && a.shape[3]==os[3]
                && b.shape[1]==os[1] && b.shape[2]==1 && b.shape[3]==1){
            int plane=os[2]*os[3];
            for(int c=0;c<os[1];c++){float bv=bf[c];int base=c*plane;for(int i=0;i<plane;i++)o[base+i]=f.a(af[base+i],bv);}
        }else if(os.length==4 && a.shape.length==4 && b.shape.length==4
                && os[0]==1 && a.shape[0]==1 && b.shape[0]==1
                && b.shape[1]==os[1] && b.shape[2]==os[2] && b.shape[3]==os[3]
                && a.shape[1]==os[1] && a.shape[2]==1 && a.shape[3]==1){
            int plane=os[2]*os[3];
            for(int c=0;c<os[1];c++){float av=af[c];int base=c*plane;for(int i=0;i<plane;i++)o[base+i]=f.a(av,bf[base+i]);}
        }else{
            // Generic allocation-free right-aligned broadcast fallback.
            int r=os.length;int[] coord=new int[r],as=strides(a.shape),bs=strides(b.shape);int ao=r-a.shape.length,bo=r-b.shape.length;
            for(int idx=0;idx<o.length;idx++){
                int ai=0,bi=0;
                for(int d=0;d<r;d++){
                    int ca= d<ao?0:(a.shape[d-ao]==1?0:coord[d]);
                    int cb= d<bo?0:(b.shape[d-bo]==1?0:coord[d]);
                    if(d>=ao)ai+=ca*as[d-ao];if(d>=bo)bi+=cb*bs[d-bo];
                }
                o[idx]=f.a(af[ai],bf[bi]);
                for(int d=r-1;d>=0;d--){if(++coord[d]<os[d])break;coord[d]=0;}
            }
        }
        put(n,e,V.f(os,o));
    }
    private static void flatten(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);int ax=(int)n.i("axis",1);if(ax<0)ax+=x.shape.length;int a=1,b=1;for(int i=0;i<ax;i++)a*=x.shape[i];for(int i=ax;i<x.shape.length;i++)b*=x.shape[i];put(n,e,V.f(new int[]{a,b},x.f()));}
    private static void gemm(KAIOnnxLite.Node n,Map<String,V>e){V A=get(n,e,0),W=get(n,e,1),C=opt(n,e,2);rank(A,2);rank(W,2);boolean ta=n.i("transA",0)!=0,tb=n.i("transB",0)!=0;float alpha=n.f("alpha",1),beta=n.f("beta",1);int m=ta?A.shape[1]:A.shape[0],k=ta?A.shape[0]:A.shape[1],k2=tb?W.shape[1]:W.shape[0],nn=tb?W.shape[0]:W.shape[1];if(k!=k2)throw new IllegalArgumentException("Gemm K");float[]o=new float[m*nn],aa=A.f(),ww=W.f();for(int i=0;i<m;i++)for(int j=0;j<nn;j++){double s=0;for(int q=0;q<k;q++){float av=ta?aa[q*A.shape[1]+i]:aa[i*A.shape[1]+q];float bv=tb?ww[j*W.shape[1]+q]:ww[q*W.shape[1]+j];s+=(double)av*bv;}o[i*nn+j]=(float)(alpha*s);}if(C!=null){float[]cc=C.f();for(int i=0;i<m;i++)for(int j=0;j<nn;j++)o[i*nn+j]+=beta*cc[cc.length==1?0:j];}put(n,e,V.f(new int[]{m,nn},o));}
    private static void matmul(KAIOnnxLite.Node n,Map<String,V>e){V A=get(n,e,0),W=get(n,e,1);rank(A,2);rank(W,2);int m=A.shape[0],k=A.shape[1],nn=W.shape[1];if(W.shape[0]!=k)throw new IllegalArgumentException("MatMul K");float[]o=new float[m*nn],a=A.f(),w=W.f();for(int i=0;i<m;i++)for(int j=0;j<nn;j++){double s=0;for(int q=0;q<k;q++)s+=(double)a[i*k+q]*w[q*nn+j];o[i*nn+j]=(float)s;}put(n,e,V.f(new int[]{m,nn},o));}
    private static void gap(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);rank(x,4);float[]o=KAIFaceCpuPrimitives.globalAveragePool(KAIFaceTensor.wrapTrusted(x.shape[1],x.shape[2],x.shape[3],x.f()));put(n,e,V.f(new int[]{1,x.shape[1],1,1},o));}
    private static void pool(KAIOnnxLite.Node n,Map<String,V>e,boolean mx){V x=get(n,e,0);rank(x,4);int[]k=pair(n.ints("kernel_shape")),s=pair(n.ints("strides",1,1));long[]pp=n.ints("pads",0,0,0,0);KAIFaceTensor t=KAIFaceTensor.wrapTrusted(x.shape[1],x.shape[2],x.shape[3],x.f());KAIFaceTensor y=mx?KAIFaceCpuPrimitives.maxPool2d(t,k[0],k[1],s[0],s[1],(int)pp[0],(int)pp[1],(int)pp[2],(int)pp[3]):KAIFaceCpuPrimitives.avgPool2d(t,k[0],k[1],s[0],s[1],(int)pp[0],(int)pp[1],(int)pp[2],(int)pp[3],n.i("count_include_pad",0)!=0);put(n,e,V.f(new int[]{1,y.channels(),y.height(),y.width()},y.dataInternal()));}
    private static void reshape(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]d=get(n,e,1).l();int[]s=new int[d.length];long known=1;int inf=-1;for(int i=0;i<d.length;i++){if(d[i]==0)s[i]=x.shape[i];else if(d[i]==-1){inf=i;s[i]=1;}else s[i]=(int)d[i];known*=s[i];}if(inf>=0)s[inf]=count(x.shape)/(int)known;if(count(s)!=count(x.shape))throw new IllegalArgumentException("reshape");put(n,e,V.f(s,x.f()));}
    private static void transpose(KAIOnnxLite.Node n,Map<String,V>e){V x=get(n,e,0);long[]lp=n.ints("perm");int r=x.shape.length;int[]p=new int[r];if(lp.length==0)for(int i=0;i<r;i++)p[i]=r-1-i;else for(int i=0;i<r;i++)p[i]=(int)lp[i];int[]os=new int[r];for(int i=0;i<r;i++)os[i]=x.shape[p[i]];float[]o=new float[x.f().length];int[]oc=new int[r],ic=new int[r];for(int z=0;z<o.length;z++){unr(z,os,oc);for(int d=0;d<r;d++)ic[p[d]]=oc[d];o[z]=x.f()[rav(ic,x.shape)];}put(n,e,V.f(os,o));}

    private static int[] pair(long[]a){if(a.length==1)return new int[]{(int)a[0],(int)a[0]};if(a.length!=2)throw new IllegalArgumentException("pair "+Arrays.toString(a));return new int[]{(int)a[0],(int)a[1]};}private static void rank(V v,int r){if(v.shape.length!=r)throw new IllegalArgumentException("rank "+Arrays.toString(v.shape));}private static int count(int[]s){int n=1;for(int d:s)n=Math.multiplyExact(n,d);return n;}private static int[] bshape(int[]a,int[]b){int r=Math.max(a.length,b.length),ai=a.length-1,bi=b.length-1;int[]o=new int[r];for(int i=r-1;i>=0;i--){int x=ai>=0?a[ai--]:1,y=bi>=0?b[bi--]:1;if(x!=y&&x!=1&&y!=1)throw new IllegalArgumentException("broadcast");o[i]=Math.max(x,y);}return o;}private static int[] strides(int[]s){int[]r=new int[s.length];int v=1;for(int i=s.length-1;i>=0;i--){r[i]=v;v*=s[i];}return r;}private static int bindex(int idx,int[]os,int[]is){int[]c=new int[os.length];unr(idx,os,c);int off=os.length-is.length,v=0;for(int i=0;i<is.length;i++)v=v*is[i]+(is[i]==1?0:c[i+off]);return v;}private static void unr(int i,int[]s,int[]c){for(int d=s.length-1;d>=0;d--){c[d]=i%s[d];i/=s[d];}}private static int rav(int[]c,int[]s){int i=0;for(int d=0;d<s.length;d++)i=i*s[d]+c[d];return i;}
    private static String sha(Path p)throws IOException{try{MessageDigest m=MessageDigest.getInstance("SHA-256");try(var in=java.nio.file.Files.newInputStream(p)){byte[]b=new byte[1<<20];int n;while((n=in.read(b))>0)m.update(b,0,n);}StringBuilder s=new StringBuilder();for(byte b:m.digest())s.append(String.format(Locale.ROOT,"%02x",b&255));return s.toString();}catch(Exception e){if(e instanceof IOException io)throw io;throw new IllegalStateException(e);}}
    private static final class V {final int[]shape;final float[]f;final long[]l;private V(int[]s,float[]f,long[]l){this.shape=s.clone();this.f=f;this.l=l;if(count(s)!=(f!=null?f.length:l.length))throw new IllegalArgumentException("shape/data");}static V f(int[]s,float[]f){return new V(s,f,null);}static V l(int[]s,long[]l){return new V(s,null,l);}static V of(KAIOnnxLite.Tensor t){int[]s=new int[t.dims.length];for(int i=0;i<s.length;i++)s[i]=(int)t.dims[i];return switch(t.dataType){case KAIOnnxLite.FLOAT,KAIOnnxLite.FLOAT16,KAIOnnxLite.DOUBLE->f(s,t.floats());case KAIOnnxLite.INT32,KAIOnnxLite.INT64,KAIOnnxLite.BOOL->l(s,t.longs());default->throw new UnsupportedOperationException("initializer type="+t.dataType);};}float[]f(){if(f==null)throw new IllegalStateException("not f32");return f;}long[]l(){if(l==null)throw new IllegalStateException("not int");return l;}}
}
