package cl.mc3d.kai.face;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFaceOps;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.*;

/**
 * V6.32.0 resident CUDA execution plan for the official SFace ONNX graph.
 * Input crosses H2D once, activations stay in VRAM through Conv/BN/PReLU,
 * and only the final 128-float embedding crosses D2H.
 */
final class KAISFaceCudaExecutor implements AutoCloseable {
    record Run(float[] embedding, double ms) {}
    private enum Op { BINARY, CONV, BN, PRELU, FLATTEN, DROPOUT, GEMM }

    private static final class Step {
        Op op; String name; int[] inShape,outShape;
        PhoenixCudaBuffer a,b,c; int p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13,p14;
        float f0,f1;
    }

    private final PhoenixCudaF32MatVec cuda;
    private final PhoenixCudaFaceOps ops;
    private final List<Step> steps = new ArrayList<>();
    private final List<PhoenixCudaBuffer> owned = new ArrayList<>();
    private final Map<String,PhoenixCudaBuffer> initBuffers = new HashMap<>();
    private final KAIOnnxLite.Model model;
    private final String inputName, outputName;
    private final PhoenixCudaBuffer scratchA, scratchB;
    private final Arena hostArena = Arena.ofShared();
    private final MemorySegment hostInput;
    private final MemorySegment hostOutput;
    private final int maxElements;
    private boolean closed;

    static KAISFaceCudaExecutor tryOpen(KAIOnnxLite.Model model, String input, String output) {
        if (!Boolean.parseBoolean(System.getProperty("kai.face.cuda", "true"))) return null;
        try { return new KAISFaceCudaExecutor(model,input,output); }
        catch (Throwable t) {
            System.out.println("[KAI-SFACE-CUDA] unavailable=true fallback=CPU reason="+oneLine(t));
            return null;
        }
    }

    private KAISFaceCudaExecutor(KAIOnnxLite.Model model,String input,String output) {
        this.model=model;this.inputName=input;this.outputName=output;
        PhoenixCudaF32MatVec cv=null; PhoenixCudaFaceOps co=null;
        try {
            cv=PhoenixCudaF32MatVec.open(); co=PhoenixCudaFaceOps.open(cv); this.cuda=cv; this.ops=co;
            int max=buildPlan(); this.maxElements=max;
            this.scratchA=own(cuda.allocateFloats(max)); this.scratchB=own(cuda.allocateFloats(max));
            this.hostInput=hostArena.allocate((long)(3*112*112)*Float.BYTES, Float.BYTES);
            this.hostOutput=hostArena.allocate((long)128*Float.BYTES, Float.BYTES);
            System.out.printf(Locale.ROOT,"[KAI-SFACE-CUDA] READY device=%s driver=%d steps=%d maxActivation=%d residentWeights=%d route=ONE_H2D_RESIDENT_GRAPH_ONE_D2H_V6.32.0 hostStaging=PERSISTENT launchParams=PERSISTENT%n",
                    cuda.deviceName(),cuda.driverVersion(),steps.size(),maxElements,initBuffers.size());
        } catch(Throwable t) {
            if(co!=null)try{co.close();}catch(Throwable ignored){} if(cv!=null)try{cv.close();}catch(Throwable ignored){}
            throw t instanceof RuntimeException r?r:new IllegalStateException(t);
        }
    }

    private int buildPlan() {
        Map<String,int[]> shape=new HashMap<>(); shape.put(inputName,new int[]{1,3,112,112});
        for(var e:model.graph.initializers.entrySet()) shape.put(e.getKey(),dims(e.getValue()));
        String current=inputName; int max=count(shape.get(current));
        for(KAIOnnxLite.Node n:model.graph.nodes) {
            if(n.inputs.isEmpty() || !n.inputs.get(0).equals(current)) throw new IllegalArgumentException("non-linear SFace CUDA graph at "+n.name+" op="+n.opType+" current="+current+" inputs="+n.inputs);
            int[] in=shape.get(current); Step s=new Step();s.name=n.name;s.inShape=in.clone();
            switch(n.opType) {
                case "Sub","Mul","Add" -> {
                    if(n.inputs.size()<2)throw new IllegalArgumentException("binary rhs"); String rhs=n.inputs.get(1); int[] rs=reqShape(shape,rhs); float[] rv=reqFloat(rhs);
                    s.op=Op.BINARY;s.a=buffer(rhs);s.p0=broadcastMode(in,rs,rv.length);s.p1=n.opType.equals("Add")?0:n.opType.equals("Sub")?1:2;s.outShape=in.clone();
                }
                case "Conv" -> {
                    String wn=n.inputs.get(1);int[] ws=reqShape(shape,wn);if(ws.length!=4||in.length!=4||in[0]!=1)throw new IllegalArgumentException("conv shape");
                    int[] st=pair(n.ints("strides",1,1)),di=pair(n.ints("dilations",1,1));int g=(int)n.i("group",1),kh=ws[2],kw=ws[3];int[] p=pads(n,in[2],in[3],kh,kw,st[0],st[1],di[0],di[1]);
                    int oh=(in[2]+p[0]+p[2]-di[0]*(kh-1)-1)/st[0]+1,ow=(in[3]+p[1]+p[3]-di[1]*(kw-1)-1)/st[1]+1;
                    s.op=Op.CONV;s.a=buffer(wn);s.b=n.inputs.size()>2&&!n.inputs.get(2).isEmpty()?buffer(n.inputs.get(2)):null;s.outShape=new int[]{1,ws[0],oh,ow};
                    int[] q={in[1],in[2],in[3],ws[0],oh,ow,kh,kw,st[0],st[1],p[0],p[1],di[0],di[1],g}; assign15(s,q);
                }
                case "BatchNormalization" -> {
                    int ch=in[1];float[] scale=reqFloat(n.inputs.get(1)),bias=reqFloat(n.inputs.get(2)),mean=reqFloat(n.inputs.get(3)),var=reqFloat(n.inputs.get(4));float eps=n.f("epsilon",1e-5f);
                    float[] mul=new float[ch],add=new float[ch];for(int c=0;c<ch;c++){mul[c]=(float)(scale[c]/Math.sqrt((double)var[c]+eps));add[c]=bias[c]-mean[c]*mul[c];}
                    s.op=Op.BN;s.a=own(cuda.upload(mul));s.b=own(cuda.upload(add));s.p0=ch;s.p1=inner(in);s.outShape=in.clone();
                }
                case "PRelu" -> {String sn=n.inputs.get(1);float[] sl=reqFloat(sn);s.op=Op.PRELU;s.a=buffer(sn);s.p0=in[1];s.p1=inner(in);s.p2=sl.length;s.outShape=in.clone();}
                case "Dropout","Identity" -> {s.op=Op.DROPOUT;s.outShape=in.clone();}
                case "Flatten" -> {int ax=(int)n.i("axis",1);if(ax<0)ax+=in.length;int a=1,b=1;for(int i=0;i<ax;i++)a*=in[i];for(int i=ax;i<in.length;i++)b*=in[i];s.op=Op.FLATTEN;s.outShape=new int[]{a,b};}
                case "Gemm" -> {
                    if(in.length!=2||in[0]!=1||n.i("transA",0)!=0)throw new IllegalArgumentException("CUDA Gemm requires m=1 transA=0");String wn=n.inputs.get(1);int[] ws=reqShape(shape,wn);boolean tb=n.i("transB",0)!=0;int k=in[1],k2=tb?ws[1]:ws[0],nn=tb?ws[0]:ws[1];if(k!=k2)throw new IllegalArgumentException("gemm K");
                    s.op=Op.GEMM;s.a=buffer(wn);s.b=n.inputs.size()>2&&!n.inputs.get(2).isEmpty()?buffer(n.inputs.get(2)):null;s.p0=k;s.p1=nn;s.p2=ws[1];s.p3=tb?1:0;s.p4=s.b==null?0:reqFloat(n.inputs.get(2)).length;s.f0=n.f("alpha",1);s.f1=n.f("beta",1);s.outShape=new int[]{1,nn};
                }
                default -> throw new IllegalArgumentException("unsupported resident CUDA op="+n.opType);
            }
            if(n.outputs.isEmpty())throw new IllegalArgumentException("node output");current=n.outputs.get(0);shape.put(current,s.outShape);max=Math.max(max,count(s.outShape));steps.add(s);
        }
        if(!current.equals(outputName))throw new IllegalArgumentException("CUDA output mismatch current="+current+" expected="+outputName);
        if(count(shape.get(outputName))!=128)throw new IllegalArgumentException("CUDA SFace output !=128");
        return max;
    }

    synchronized Run run(float[] input) {
        if(closed)throw new IllegalStateException("CUDA SFace executor closed");if(input.length!=3*112*112)throw new IllegalArgumentException("SFace CUDA input");
        long t=System.nanoTime();cuda.copyFrom(input,scratchA,hostInput);PhoenixCudaBuffer cur=scratchA,alt=scratchB;int[] shape={1,3,112,112};
        for(Step s:steps) {
            switch(s.op) {
                case BINARY -> ops.binaryInPlace(cur,s.a,count(shape),channels(shape),inner(shape),s.p0,s.p1);
                case CONV -> {ops.conv(cur,s.a,s.b,alt,s.p0,s.p1,s.p2,s.p3,s.p4,s.p5,s.p6,s.p7,s.p8,s.p9,s.p10,s.p11,s.p12,s.p13,s.p14);PhoenixCudaBuffer z=cur;cur=alt;alt=z;}
                case BN -> ops.batchNormAffine(cur,s.a,s.b,count(shape),s.p0,s.p1);
                case PRELU -> ops.prelu(cur,s.a,count(shape),s.p0,s.p1,s.p2);
                case FLATTEN,DROPOUT -> { }
                case GEMM -> {ops.gemm1(cur,s.a,s.b,alt,s.p0,s.p1,s.p2,s.p3!=0,s.f0,s.f1,s.p4);PhoenixCudaBuffer z=cur;cur=alt;alt=z;}
            }
            shape=s.outShape;
        }
        float[] out=new float[128];cuda.downloadInto(cur,out,hostOutput);double ms=(System.nanoTime()-t)/1e6;return new Run(out,ms);
    }

    private PhoenixCudaBuffer buffer(String name){return initBuffers.computeIfAbsent(name,k->{float[] f=reqFloat(k);return own(cuda.upload(f));});}
    private PhoenixCudaBuffer own(PhoenixCudaBuffer b){owned.add(b);return b;}
    private float[] reqFloat(String n){KAIOnnxLite.Tensor t=model.graph.initializers.get(n);if(t==null)throw new IllegalArgumentException("initializer missing "+n);return t.floats();}
    private static int[] reqShape(Map<String,int[]> m,String n){int[]s=m.get(n);if(s==null)throw new IllegalArgumentException("shape missing "+n);return s;}
    private static int[] dims(KAIOnnxLite.Tensor t){int[]s=new int[t.dims.length];for(int i=0;i<s.length;i++)s[i]=Math.toIntExact(t.dims[i]);return s;}
    private static int count(int[]s){int n=1;for(int d:s)n=Math.multiplyExact(n,d);return n;} private static int channels(int[]s){return s.length>=2?s[1]:s[s.length-1];} private static int inner(int[]s){int n=1;for(int i=2;i<s.length;i++)n=Math.multiplyExact(n,s[i]);return n;}
    private static int broadcastMode(int[] x,int[] r,int len){if(len==1)return 1;if(Arrays.equals(x,r))return 0;if(x.length>=2&&len==x[1])return 2;int non1=0,val=-1;for(int d:r)if(d!=1){non1++;val=d;}if(non1==1&&val==x[1])return 2;throw new IllegalArgumentException("CUDA binary broadcast unsupported x="+Arrays.toString(x)+" rhs="+Arrays.toString(r));}
    private static int[] pair(long[]a){if(a.length==1)return new int[]{(int)a[0],(int)a[0]};if(a.length!=2)throw new IllegalArgumentException("pair");return new int[]{(int)a[0],(int)a[1]};}
    private static int[] pads(KAIOnnxLite.Node n,int h,int w,int kh,int kw,int sh,int sw,int dh,int dw){long[]q=n.ints("pads");if(q.length==4)return new int[]{(int)q[0],(int)q[1],(int)q[2],(int)q[3]};String a=n.s("auto_pad","NOTSET");if(a.equals("NOTSET")||a.equals("VALID")||a.isEmpty())return new int[4];if(a.startsWith("SAME")){int oh=(int)Math.ceil(h/(double)sh),ow=(int)Math.ceil(w/(double)sw),nh=Math.max(0,(oh-1)*sh+dh*(kh-1)+1-h),nw=Math.max(0,(ow-1)*sw+dw*(kw-1)+1-w);int t=nh/2,l=nw/2;if(a.equals("SAME_LOWER")){t=nh-nh/2;l=nw-nw/2;}return new int[]{t,l,nh-t,nw-l};}throw new IllegalArgumentException("auto_pad="+a);}
    private static void assign15(Step s,int[]q){s.p0=q[0];s.p1=q[1];s.p2=q[2];s.p3=q[3];s.p4=q[4];s.p5=q[5];s.p6=q[6];s.p7=q[7];s.p8=q[8];s.p9=q[9];s.p10=q[10];s.p11=q[11];s.p12=q[12];s.p13=q[13];s.p14=q[14];}
    private static String oneLine(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();String m=r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage());return m.replace('\n',' ').replace('\r',' ');}

    @Override public synchronized void close(){if(closed)return;closed=true;for(int i=owned.size()-1;i>=0;i--)try{owned.get(i).close();}catch(Throwable ignored){}try{ops.close();}catch(Throwable ignored){}try{cuda.close();}catch(Throwable ignored){}try{hostArena.close();}catch(Throwable ignored){}}
}
