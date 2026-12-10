package cl.mc3d.kai.face;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFaceOps;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * V6.32.0 hybrid SCRFD accelerator.  The SCRFD graph remains CPU-authoritative,
 * while every Conv node can execute on Phoenix CUDA with resident weights.  Host
 * activations are transferred only at Conv boundaries, so this works with branched
 * SCRFD graphs without requiring a second ONNX runtime.  A model-level gate in
 * KAIScrfdOnnxModel promotes this route only when it is numerically valid and faster.
 */
final class KAIScrfdCudaConvExecutor implements AutoCloseable {
    record ConvResult(int[] shape, float[] data, double ms) { }

    private final PhoenixCudaF32MatVec cuda;
    private final PhoenixCudaFaceOps ops;
    private final Map<String,PhoenixCudaBuffer> resident = new HashMap<>();
    private final List<PhoenixCudaBuffer> owned = new ArrayList<>();
    private PhoenixCudaBuffer inputScratch;
    private PhoenixCudaBuffer outputScratch;
    private int inputCapacity;
    private int outputCapacity;
    private boolean closed;

    static KAIScrfdCudaConvExecutor tryOpen() {
        if (!Boolean.parseBoolean(System.getProperty("kai.face.scrfd.cuda", "true"))) return null;
        try { return new KAIScrfdCudaConvExecutor(); }
        catch (Throwable t) {
            System.out.println("[KAI-SCRFD-CUDA] unavailable=true fallback=CPU reason=" + oneLine(t));
            return null;
        }
    }

    private KAIScrfdCudaConvExecutor() {
        PhoenixCudaF32MatVec c = null;
        PhoenixCudaFaceOps o = null;
        try {
            c = PhoenixCudaF32MatVec.open();
            o = PhoenixCudaFaceOps.open(c);
            cuda = c;
            ops = o;
            System.out.printf("[KAI-SCRFD-CUDA] READY device=%s driver=%d route=CPU_GRAPH_PLUS_CUDA_CONV_RESIDENT_WEIGHTS_V6.32.0%n",
                    cuda.deviceName(), cuda.driverVersion());
        } catch (Throwable t) {
            if (o != null) try { o.close(); } catch (Throwable ignored) { }
            if (c != null) try { c.close(); } catch (Throwable ignored) { }
            throw t instanceof RuntimeException r ? r : new IllegalStateException(t);
        }
    }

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
            throw new IllegalArgumentException("SCRFD CUDA Conv requires NCHW batch=1");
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
    private void ensure(){if(closed)throw new IllegalStateException("SCRFD CUDA executor closed");}
    private static String oneLine(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return (r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');}

    @Override public synchronized void close(){
        if(closed)return;closed=true;
        for(int i=owned.size()-1;i>=0;i--)try{owned.get(i).close();}catch(Throwable ignored){}
        try{ops.close();}catch(Throwable ignored){}
        try{cuda.close();}catch(Throwable ignored){}
    }
}
