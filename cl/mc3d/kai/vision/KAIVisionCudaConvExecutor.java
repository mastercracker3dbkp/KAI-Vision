package cl.mc3d.kai.vision;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFaceOps;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * V6.32.0 hybrid VISION accelerator.  The VISION graph remains CPU-authoritative,
 * while every Conv node can execute on Phoenix CUDA with resident weights.  Host
 * activations are transferred only at Conv boundaries, so this works with branched
 * VISION graphs without requiring a second ONNX runtime.  A model-level gate in KAIYoloOnnxModel promotes this route only when the complete graph remains numerically valid and faster.
 */
final class KAIVisionCudaConvExecutor implements AutoCloseable {
    record ConvResult(int[] shape, float[] data, double ms) { }

    /** V6.32.0 device-resident NCHW tensor used by the FastReID CUDA graph. */
    static final class DeviceTensor implements AutoCloseable {
        final int n,c,h,w;
        final PhoenixCudaBuffer buffer;
        private boolean closed;
        DeviceTensor(int n,int c,int h,int w,PhoenixCudaBuffer buffer){
            this.n=n;this.c=c;this.h=h;this.w=w;this.buffer=Objects.requireNonNull(buffer,"buffer");
            if(n<=0||c<=0||h<=0||w<=0)throw new IllegalArgumentException("invalid device tensor shape");
            long need=Math.multiplyExact((long)n*Math.multiplyExact((long)c,Math.multiplyExact((long)h,(long)w)),Float.BYTES);
            if(buffer.byteSize()<need)throw new IllegalArgumentException("device tensor buffer too small");
        }
        int elements(){return Math.multiplyExact(n,Math.multiplyExact(c,Math.multiplyExact(h,w)));}
        boolean sameShape(DeviceTensor q){return q!=null&&n==q.n&&c==q.c&&h==q.h&&w==q.w;}
        @Override public void close(){if(!closed){closed=true;buffer.close();}}
        @Override public String toString(){return "["+n+","+c+","+h+","+w+"]";}
    }

    private final PhoenixCudaF32MatVec cuda;
    private final PhoenixCudaFaceOps ops;
    private final Map<String,PhoenixCudaBuffer> resident = new HashMap<>();
    private final List<PhoenixCudaBuffer> owned = new ArrayList<>();
    private PhoenixCudaBuffer inputScratch;
    private PhoenixCudaBuffer outputScratch;
    private int inputCapacity;
    private int outputCapacity;
    private boolean closed;

    static KAIVisionCudaConvExecutor tryOpen() {
        return tryOpen("kai.vehicle.detector.cuda", "VISION");
    }

    static KAIVisionCudaConvExecutor tryOpen(String enabledProperty, String owner) {
        if (!Boolean.parseBoolean(System.getProperty(enabledProperty, "true"))) return null;
        try { return new KAIVisionCudaConvExecutor(owner); }
        catch (Throwable t) {
            System.out.println("[KAI-VISION-CUDA] owner=" + owner + " unavailable=true fallback=CPU reason=" + oneLine(t));
            return null;
        }
    }

    private KAIVisionCudaConvExecutor(String owner) {
        PhoenixCudaF32MatVec c = null;
        PhoenixCudaFaceOps o = null;
        try {
            c = PhoenixCudaF32MatVec.open();
            o = PhoenixCudaFaceOps.open(c);
            cuda = c;
            ops = o;
            String route="VEHICLE_REID_PTH".equals(owner)
                    ? "CUDA_RESIDENT_FASTREID_GRAPH_THEN_CPU_FALLBACK_V6.32.0"
                    : "CPU_GRAPH_PLUS_CUDA_CONV_RESIDENT_WEIGHTS_BATCH_V6.32.0";
            System.out.printf("[KAI-VISION-CUDA] READY owner=%s device=%s driver=%d route=%s%n",
                    owner, cuda.deviceName(), cuda.driverVersion(), route);
        } catch (Throwable t) {
            if (o != null) try { o.close(); } catch (Throwable ignored) { }
            if (c != null) try { c.close(); } catch (Throwable ignored) { }
            throw t instanceof RuntimeException r ? r : new IllegalStateException(t);
        }
    }

    String deviceName(){ return cuda.deviceName(); }
    int driverVersion(){ return cuda.driverVersion(); }

    synchronized ConvResult conv(String weightName,
                                 String biasName,
                                 int[] xShape,
                                 float[] x,
                                 int[] wShape,
                                 float[] w,
                                 float[] bias,
                                 int sh,int sw,int pt,int pl,int dh,int dw,int groups) {
        ensure();
        Objects.requireNonNull(weightName, "weightName");
        if (xShape.length != 4 || wShape.length != 4 || xShape[0] != 1)
            throw new IllegalArgumentException("VISION CUDA Conv requires NCHW batch=1");
        int inC=xShape[1], inH=xShape[2], inW=xShape[3];
        int outC=wShape[0], kh=wShape[2], kw=wShape[3];
        int outH=(inH + 2*pt - dh*(kh-1) - 1)/sh + 1;
        int outW=(inW + 2*pl - dw*(kw-1) - 1)/sw + 1;
        if (outH <= 0 || outW <= 0) throw new IllegalArgumentException("invalid CUDA Conv output");
        int outN=Math.multiplyExact(outC, Math.multiplyExact(outH,outW));
        ensureScratch(x.length, outN);
        PhoenixCudaBuffer wb = resident.computeIfAbsent("W:"+weightName, k -> own(cuda.upload(w)));
        PhoenixCudaBuffer bb = null;
        if (bias != null) {
            String key="B:"+(biasName==null?weightName:biasName);
            bb = resident.computeIfAbsent(key, k -> own(cuda.upload(bias)));
        }
        long t=System.nanoTime();
        cuda.copyFrom(x, inputScratch);
        ops.conv(inputScratch, wb, bb, outputScratch,
                inC,inH,inW,outC,outH,outW,kh,kw,sh,sw,pt,pl,dh,dw,groups);
        float[] out=new float[outN];
        cuda.downloadInto(outputScratch,out);
        return new ConvResult(new int[]{1,outC,outH,outW}, out, (System.nanoTime()-t)/1e6);
    }

    synchronized ConvResult convBatch(String weightName,
                                      String biasName,
                                      int[] xShape,
                                      float[] x,
                                      int[] wShape,
                                      float[] w,
                                      float[] bias,
                                      int sh,int sw,int pt,int pl,int dh,int dw,int groups) {
        ensure();
        Objects.requireNonNull(weightName, "weightName");
        if (xShape.length != 4 || wShape.length != 4 || xShape[0] <= 0)
            throw new IllegalArgumentException("VISION CUDA batched Conv requires NCHW batch>=1");
        int batch=xShape[0], inC=xShape[1], inH=xShape[2], inW=xShape[3];
        int outC=wShape[0], kh=wShape[2], kw=wShape[3];
        int outH=(inH + 2*pt - dh*(kh-1) - 1)/sh + 1;
        int outW=(inW + 2*pl - dw*(kw-1) - 1)/sw + 1;
        if (outH <= 0 || outW <= 0) throw new IllegalArgumentException("invalid CUDA batched Conv output");
        int outN=Math.multiplyExact(batch,Math.multiplyExact(outC, Math.multiplyExact(outH,outW)));
        ensureScratch(x.length, outN);
        PhoenixCudaBuffer wb = resident.computeIfAbsent("W:"+weightName, k -> own(cuda.upload(w)));
        PhoenixCudaBuffer bb = null;
        if (bias != null) {
            String key="B:"+(biasName==null?weightName:biasName);
            bb = resident.computeIfAbsent(key, k -> own(cuda.upload(bias)));
        }
        long t=System.nanoTime();
        cuda.copyFrom(x, inputScratch);
        ops.convBatch(inputScratch, wb, bb, outputScratch,
                batch,inC,inH,inW,outC,outH,outW,kh,kw,sh,sw,pt,pl,dh,dw,groups);
        float[] out=new float[outN];
        cuda.downloadInto(outputScratch,out);
        return new ConvResult(new int[]{batch,outC,outH,outW}, out, (System.nanoTime()-t)/1e6);
    }


    /** Upload once at the FastReID graph boundary. */
    synchronized DeviceTensor uploadTensor(int n,int c,int h,int w,float[] data){
        ensure();
        int elements=Math.multiplyExact(n,Math.multiplyExact(c,Math.multiplyExact(h,w)));
        if(data==null||data.length!=elements)throw new IllegalArgumentException("device tensor upload shape/data mismatch");
        PhoenixCudaBuffer b=cuda.allocateFloats(elements);
        try{cuda.copyFrom(data,b);return new DeviceTensor(n,c,h,w,b);}catch(Throwable t){try{b.close();}catch(Throwable ignored){}throw t;}
    }

    synchronized float[] downloadTensor(DeviceTensor x){
        ensure();Objects.requireNonNull(x,"x");float[] out=new float[x.elements()];cuda.downloadInto(x.buffer,out);return out;
    }

    synchronized DeviceTensor convResident(String weightName,String biasName,DeviceTensor x,
            int[] wShape,float[] w,float[] bias,int sh,int sw,int pt,int pl,int dh,int dw,int groups){
        ensure();Objects.requireNonNull(weightName,"weightName");Objects.requireNonNull(x,"x");
        if(x.n!=1||wShape==null||wShape.length!=4)throw new IllegalArgumentException("resident FastReID Conv requires N=1 and OIHW weights");
        int inC=x.c,inH=x.h,inW=x.w,outC=wShape[0],kh=wShape[2],kw=wShape[3];
        if(wShape[1]*groups!=inC)throw new IllegalArgumentException("resident Conv input channels mismatch");
        int outH=(inH+2*pt-dh*(kh-1)-1)/sh+1,outW=(inW+2*pl-dw*(kw-1)-1)/sw+1;
        if(outH<=0||outW<=0)throw new IllegalArgumentException("invalid resident Conv output");
        int outN=Math.multiplyExact(outC,Math.multiplyExact(outH,outW));
        PhoenixCudaBuffer wb=resident.computeIfAbsent("W:"+weightName,k->own(cuda.upload(w)));
        PhoenixCudaBuffer bb=null;
        if(bias!=null){String key="B:"+(biasName==null?weightName:biasName);bb=resident.computeIfAbsent(key,k->own(cuda.upload(bias)));}
        PhoenixCudaBuffer y=cuda.allocateFloats(outN);
        try{ops.conv(x.buffer,wb,bb,y,inC,inH,inW,outC,outH,outW,kh,kw,sh,sw,pt,pl,dh,dw,groups);return new DeviceTensor(1,outC,outH,outW,y);}
        catch(Throwable t){try{y.close();}catch(Throwable ignored){}throw t;}
    }

    synchronized void batchNormResident(String key,DeviceTensor x,float[] gamma,float[] beta,float[] mean,float[] var){
        ensure();Objects.requireNonNull(x,"x");if(gamma.length!=x.c||beta.length!=x.c||mean.length!=x.c||var.length!=x.c)throw new IllegalArgumentException("resident BN channel mismatch "+key);
        float[] mul=new float[x.c],add=new float[x.c];
        for(int i=0;i<x.c;i++){mul[i]=(float)(gamma[i]/Math.sqrt(var[i]+1e-5));add[i]=beta[i]-mean[i]*mul[i];}
        PhoenixCudaBuffer mb=resident.computeIfAbsent("BNM:"+key,k->own(cuda.upload(mul)));
        PhoenixCudaBuffer ab=resident.computeIfAbsent("BNA:"+key,k->own(cuda.upload(add)));
        ops.batchNormAffine(x.buffer,mb,ab,x.elements(),x.c,x.h*x.w);
    }

    synchronized void ibnResident(String key,DeviceTensor x,float[] inGamma,float[] inBeta,
            float[] bnGamma,float[] bnBeta,float[] bnMean,float[] bnVar){
        ensure();Objects.requireNonNull(x,"x");int half=x.c/2,rest=x.c-half;
        if(inGamma.length!=half||inBeta.length!=half||bnGamma.length!=rest||bnBeta.length!=rest||bnMean.length!=rest||bnVar.length!=rest)
            throw new IllegalArgumentException("resident IBN channel mismatch "+key);
        float[] mul=new float[rest],add=new float[rest];
        for(int i=0;i<rest;i++){mul[i]=(float)(bnGamma[i]/Math.sqrt(bnVar[i]+1e-5));add[i]=bnBeta[i]-bnMean[i]*mul[i];}
        PhoenixCudaBuffer ig=resident.computeIfAbsent("IBNIG:"+key,k->own(cuda.upload(inGamma)));
        PhoenixCudaBuffer ib=resident.computeIfAbsent("IBNIB:"+key,k->own(cuda.upload(inBeta)));
        PhoenixCudaBuffer bm=resident.computeIfAbsent("IBNBM:"+key,k->own(cuda.upload(mul)));
        PhoenixCudaBuffer ba=resident.computeIfAbsent("IBNBA:"+key,k->own(cuda.upload(add)));
        ops.vehicleIbn(x.buffer,ig,ib,bm,ba,x.c,x.h,x.w,half);
    }

    synchronized void reluResident(DeviceTensor x){
        ensure();PhoenixCudaBuffer zero=resident.computeIfAbsent("CONST:ZERO",k->own(cuda.upload(new float[]{0f})));
        ops.prelu(x.buffer,zero,x.elements(),x.c,x.h*x.w,1);
    }

    synchronized DeviceTensor maxPool3x3CeilResident(DeviceTensor x){
        ensure();if(x.n!=1)throw new IllegalArgumentException("resident maxpool requires N=1");
        int k=3,s=2,p=0;int oh=(int)Math.floor((x.h+2.0*p-k+s-1)/s+1),ow=(int)Math.floor((x.w+2.0*p-k+s-1)/s+1);
        if((oh-1)*s>=x.h+p)oh--;if((ow-1)*s>=x.w+p)ow--;
        PhoenixCudaBuffer y=cuda.allocateFloats(Math.multiplyExact(x.c,Math.multiplyExact(oh,ow)));
        try{ops.vehicleMaxPool3x3Ceil(x.buffer,y,x.c,x.h,x.w,oh,ow);return new DeviceTensor(1,x.c,oh,ow,y);}
        catch(Throwable t){try{y.close();}catch(Throwable ignored){}throw t;}
    }

    synchronized void addResident(DeviceTensor x,DeviceTensor rhs){
        ensure();if(!x.sameShape(rhs))throw new IllegalArgumentException("resident add shape mismatch "+x+" vs "+rhs);
        ops.binaryInPlace(x.buffer,rhs.buffer,x.elements(),x.c,x.h*x.w,0,0);
    }

    synchronized DeviceTensor nonLocalInter1Resident(DeviceTensor g,DeviceTensor theta,DeviceTensor phi){
        ensure();if(g.n!=1||g.c!=1||!g.sameShape(theta)||!g.sameShape(phi))throw new IllegalArgumentException("resident NonLocal inter=1 shape mismatch");
        int spatial=g.h*g.w;PhoenixCudaBuffer scale=cuda.allocateFloats(1),y=cuda.allocateFloats(spatial);
        try{ops.vehicleNonLocalInter1(g.buffer,theta.buffer,phi.buffer,scale,y,spatial);return new DeviceTensor(1,1,g.h,g.w,y);}
        catch(Throwable t){try{y.close();}catch(Throwable ignored){}throw t;}finally{try{scale.close();}catch(Throwable ignored){}}
    }

    synchronized DeviceTensor gemResident(DeviceTensor x,float p){
        ensure();if(x.n!=1)throw new IllegalArgumentException("resident GeM requires N=1");
        PhoenixCudaBuffer y=cuda.allocateFloats(x.c);
        try{ops.vehicleGem(x.buffer,y,x.c,x.h,x.w,p);return new DeviceTensor(1,x.c,1,1,y);}
        catch(Throwable t){try{y.close();}catch(Throwable ignored){}throw t;}
    }

    synchronized void l2NormalizeResident(DeviceTensor x){
        ensure();if(x.n!=1||x.h!=1||x.w!=1)throw new IllegalArgumentException("resident L2 expects [1,C,1,1]");ops.vehicleL2Normalize(x.buffer,x.c);
    }

    synchronized void synchronize(){ensure();ops.synchronize();}

    private void ensureScratch(int inN,int outN) {
        if (inN > inputCapacity) {
            if (inputScratch != null) { owned.remove(inputScratch); inputScratch.close(); }
            inputScratch=own(cuda.allocateFloats(inN)); inputCapacity=inN;
        }
        if (outN > outputCapacity) {
            if (outputScratch != null) { owned.remove(outputScratch); outputScratch.close(); }
            outputScratch=own(cuda.allocateFloats(outN)); outputCapacity=outN;
        }
    }

    private PhoenixCudaBuffer own(PhoenixCudaBuffer b){owned.add(b);return b;}
    private void ensure(){if(closed)throw new IllegalStateException("VISION CUDA executor closed");}
    private static String oneLine(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return (r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');}

    @Override public synchronized void close(){
        if(closed)return;closed=true;
        for(int i=owned.size()-1;i>=0;i--)try{owned.get(i).close();}catch(Throwable ignored){}
        try{ops.close();}catch(Throwable ignored){}
        try{cuda.close();}catch(Throwable ignored){}
    }
}
