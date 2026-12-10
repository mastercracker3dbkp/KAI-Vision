package cl.mc3d.kai.vision;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Unified Vehicle Re-ID model contract. Backends may be ONNX or direct PyTorch checkpoints. */
public interface KAIVehicleReIdModel extends AutoCloseable {
    record Embedding(float[] vector,double preprocessMs,double inferenceMs,String backend){
        public Embedding{
            vector=vector==null?new float[0]:vector.clone();
            if(vector.length==0) throw new IllegalArgumentException("empty Vehicle Re-ID embedding");
            backend=backend==null||backend.isBlank()?"UNKNOWN":backend;
        }
        @Override public float[] vector(){return vector.clone();}
    }
    Path path();
    String summary();
    Embedding embed(BufferedImage image);

    /**
     * Batch contract used by Vehicle Search. Backends that do not implement a
     * physical batch keep the exact historical behavior through this safe
     * sequential default.
     */
    default List<Embedding> embedBatch(List<BufferedImage> images){
        if(images==null) throw new IllegalArgumentException("images");
        ArrayList<Embedding> out=new ArrayList<>(images.size());
        for(BufferedImage image:images) out.add(embed(image));
        return List.copyOf(out);
    }

    /** Preferred physical batch size. A value of one means batch is logical only. */
    default int preferredBatchSize(){ return 1; }

    /**
     * V6.32.0 runtime counters used to certify CUDA-first / CPU-fallback
     * behaviour on real Vehicle Re-ID executions.  Backends that do not expose
     * physical-route counters keep an UNKNOWN zero snapshot.
     */
    record RuntimeDiagnostics(String route,
                              boolean cudaPresent,
                              boolean cudaUsable,
                              boolean residentGraph,
                              String gateDecision,
                              long cudaResidentExecutions,
                              long cpuFallbackExecutions,
                              long numericalControlExecutions,
                              long h2dCount,
                              long d2hCount,
                              double cudaResidentMs,
                              double cpuFallbackMs,
                              double numericalControlMs) {
        public RuntimeDiagnostics {
            route = route == null || route.isBlank() ? "UNKNOWN" : route;
            gateDecision = gateDecision == null || gateDecision.isBlank() ? "UNKNOWN" : gateDecision;
        }
        public static RuntimeDiagnostics unknown() {
            return new RuntimeDiagnostics("UNKNOWN", false, false, false, "UNKNOWN",
                    0,0,0,0,0,0,0,0);
        }
        public RuntimeDiagnostics delta(RuntimeDiagnostics before) {
            if (before == null) return this;
            return new RuntimeDiagnostics(route, cudaPresent, cudaUsable, residentGraph, gateDecision,
                    Math.max(0,cudaResidentExecutions-before.cudaResidentExecutions),
                    Math.max(0,cpuFallbackExecutions-before.cpuFallbackExecutions),
                    Math.max(0,numericalControlExecutions-before.numericalControlExecutions),
                    Math.max(0,h2dCount-before.h2dCount),
                    Math.max(0,d2hCount-before.d2hCount),
                    Math.max(0,cudaResidentMs-before.cudaResidentMs),
                    Math.max(0,cpuFallbackMs-before.cpuFallbackMs),
                    Math.max(0,numericalControlMs-before.numericalControlMs));
        }
    }

    default RuntimeDiagnostics runtimeDiagnostics(){ return RuntimeDiagnostics.unknown(); }

    @Override void close();

    static float cosine(float[]a,float[]b){
        if(a==null||b==null||a.length!=b.length||a.length==0) throw new IllegalArgumentException("Vehicle Re-ID embedding dimensions differ");
        double dot=0,aa=0,bb=0;
        for(int i=0;i<a.length;i++){dot+=(double)a[i]*b[i];aa+=(double)a[i]*a[i];bb+=(double)b[i]*b[i];}
        return (float)(dot/Math.max(1e-12,Math.sqrt(aa*bb)));
    }
    static void l2Normalize(float[]v){
        double ss=0;for(float x:v)ss+=(double)x*x;double n=Math.sqrt(ss);
        if(n<1e-12) throw new IllegalArgumentException("zero Vehicle Re-ID embedding");
        float inv=(float)(1.0/n);for(int i=0;i<v.length;i++)v[i]*=inv;
    }
}
