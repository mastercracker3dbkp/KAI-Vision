package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;

/**
 * Iteration 12: verify a separately exported ONNX against its source.
 * A structurally valid ONNX is NOT production approved. Runtime validation
 * requires the caller to supply the actual KAI ONNX inference implementation.
 */
public final class KAIYoloXProductiveOnnxValidation {
    private KAIYoloXProductiveOnnxValidation() {}
    public enum Status { STRUCTURE_ONLY_RUNTIME_REQUIRED, RUNTIME_SMOKE_PASSED_NOT_CERTIFIED }
    public record Proof(Status status,String originalSha256,String exportedSha256,
                        int nodes,int protectedInitializers,int changedInitializers,
                        int runtimeProbes,double maxAbsOutputChange,List<String> outputNames) {
        public Proof { outputNames=List.copyOf(outputNames); }
    }
    /** Single normalized NCHW image; owns defensive copies. */
    public record Probe(String id,int width,int height,float[] nchwBgr) {
        public Probe {
            if(id==null||id.isBlank()||width<16||height<16||width>1280||height>1280||
               nchwBgr==null||nchwBgr.length!=3L*width*height)
                throw new IllegalArgumentException("Invalid ONNX image probe");
            nchwBgr=nchwBgr.clone();
            for(float f:nchwBgr)if(!Float.isFinite(f))throw new IllegalArgumentException("Nonfinite image probe");
        }
        @Override public float[] nchwBgr(){return nchwBgr.clone();}
    }
    public record Output(int[] shape,float[] values) {
        public Output {
            if(shape==null||shape.length<1||shape.length>5||values==null||values.length==0||values.length>30_000_000)
                throw new IllegalArgumentException("Invalid output tensor");
            long n=1;for(int dim:shape){if(dim<1)n=-1;else n=Math.multiplyExact(n,dim);}
            if(n!=values.length)throw new IllegalArgumentException("Wrong output tensor dimensions");
            for(float f:values)if(!Float.isFinite(f))throw new IllegalArgumentException("Nonfinite detector result");
            shape=shape.clone();values=values.clone();
        }
        @Override public int[] shape(){return shape.clone();}
        @Override public float[] values(){return values.clone();}
    }
    /** The runner should be implemented with KAIYoloOnnxModel.run(), not a simulated model. */
    @FunctionalInterface public interface Runner {
        Map<String,Output> run(Path onnx,Probe image) throws Exception;
    }
    public static Proof verifyStructure(Path source,Path exported,KAIYoloXProductiveOnnxExporter.Receipt receipt) throws IOException {
        Objects.requireNonNull(receipt);
        byte[] src=checked(source),dst=checked(exported);
        String sha1=KAIYoloXProductionGraphAudit.digest(src),sha2=KAIYoloXProductionGraphAudit.digest(dst);
        if(!sha1.equals(receipt.sourceSha256())||!sha2.equals(receipt.exportedSha256())||sha1.equals(sha2))
            throw new IOException("Source/export SHA-256 mismatch or no trained weights exported");
        KAIOnnxLite.Model before=KAIOnnxLite.parse(src),after=KAIOnnxLite.parse(dst);
        if(before.irVersion!=after.irVersion||!before.opsets.equals(after.opsets)||
           !before.graph.inputs.equals(after.graph.inputs)||!before.graph.outputs.equals(after.graph.outputs)||
           !before.graph.name.equals(after.graph.name)||
           before.graph.nodes.size()!=after.graph.nodes.size()||
           !before.graph.initializers.keySet().equals(after.graph.initializers.keySet()))
            throw new IOException("Model graph topology is not identical");
        for(int i=0;i<before.graph.nodes.size();i++){
            KAIOnnxLite.Node a=before.graph.nodes.get(i),b=after.graph.nodes.get(i);
            if(!a.opType.equals(b.opType)||!a.name.equals(b.name)||!a.domain.equals(b.domain)||
               !a.inputs.equals(b.inputs)||!a.outputs.equals(b.outputs)||
               !a.attrs.keySet().equals(b.attrs.keySet()))throw new IOException("ONNX node changed: "+i);
            for(String attr:a.attrs.keySet())if(!attrValue(a.attrs.get(attr),b.attrs.get(attr)))
                throw new IOException("ONNX node attribute changed: "+i+":"+attr);
        }
        Set<String> expected=new HashSet<>(receipt.changedInitializers());
        if(expected.isEmpty()||expected.size()!=receipt.changedInitializers().size())
            throw new IOException("Duplicate or missing recorded changed initializers");
        Set<String> actual=new HashSet<>();int retained=0;
        for(String name:before.graph.initializers.keySet()){
            KAIOnnxLite.Tensor a=before.graph.initializers.get(name),b=after.graph.initializers.get(name);
            if(a.dataType!=b.dataType||!Arrays.equals(a.dims,b.dims))throw new IOException("Tensor changed shape/type: "+name);
            boolean differ=!Arrays.equals(a.raw,b.raw)||!Arrays.equals(a.fdata,b.fdata)||
                !Arrays.equals(a.i64,b.i64)||!Arrays.equals(a.i32,b.i32);
            if(differ){if(!expected.contains(name))throw new IOException("Unapproved initializer changed: "+name);actual.add(name);}
            else retained++;
        }
        // A bias could be intentionally unchanged: the receipt lists permitted replacements,
        // which may be byte-encoded differently even when numeric values are equal.
        if(!expected.containsAll(actual))throw new IOException("Unexpected modified initializer");
        Set<String> selectedConvInputs=new HashSet<>();
        for(var n:before.graph.nodes)if(n.opType.equals("Conv")){
            if(n.inputs.size()>1&&expected.contains(n.inputs.get(1)))selectedConvInputs.add(n.inputs.get(1));
            if(n.inputs.size()>2&&expected.contains(n.inputs.get(2)))selectedConvInputs.add(n.inputs.get(2));
        }
        if(!selectedConvInputs.equals(expected))throw new IOException("Weights not tied to Conv nodes");
        return new Proof(Status.STRUCTURE_ONLY_RUNTIME_REQUIRED,sha1,sha2,before.graph.nodes.size(),retained,
             actual.size(),0,0,List.copyOf(before.graph.outputs));
    }
    /** A successful run proves only that both graphs execute and differ, NOT detection accuracy. */
    public static Proof verifyWithRuntime(Path source,Path exported,
           KAIYoloXProductiveOnnxExporter.Receipt receipt,List<Probe> independentImages,Runner runner) throws Exception {
        Proof structural=verifyStructure(source,exported,receipt);
        if(independentImages==null||independentImages.isEmpty()||independentImages.size()>64||runner==null)
            throw new IllegalArgumentException("Actual held-out input and runtime runner required");
        Set<String> unique=new HashSet<>();double biggest=0;boolean differed=false;
        for(Probe p:independentImages){
            if(!unique.add(p.id()))throw new IllegalArgumentException("Duplicate runtime probe");
            Map<String,Output> a=runner.run(source,p),b=runner.run(exported,p);
            if(a==null||b==null||!a.keySet().equals(b.keySet())||!a.keySet().equals(new HashSet<>(structural.outputNames())))
                throw new IOException("Incompatible original/exported ONNX output names");
            for(String name:a.keySet()){
                Output aa=a.get(name),bb=b.get(name);
                if(aa==null||bb==null||!Arrays.equals(aa.shape(),bb.shape()))
                    throw new IOException("Incompatible original/exported ONNX output shapes");
                float[] x=aa.values(),y=bb.values();
                for(int i=0;i<x.length;i++){
                    double delta=Math.abs((double)x[i]-y[i]);
                    if(delta>biggest)biggest=delta;
                    if(delta>1e-7)differed=true;
                }
            }
        }
        if(!differed)throw new IOException("Export did not change observed detection outputs on held-out inputs");
        return new Proof(Status.RUNTIME_SMOKE_PASSED_NOT_CERTIFIED,
                structural.originalSha256(),structural.exportedSha256(),structural.nodes(),
                structural.protectedInitializers(),structural.changedInitializers(),independentImages.size(),
                biggest,structural.outputNames());
    }
    private static byte[] checked(Path p) throws IOException {
        if(p==null||Files.isSymbolicLink(p)||!Files.isRegularFile(p,LinkOption.NOFOLLOW_LINKS)||
           Files.size(p)>350L*1024*1024||Files.size(p)<1)throw new IOException("Unsafe ONNX file");
        return Files.readAllBytes(p);
    }
    private static boolean attrValue(KAIOnnxLite.Attr a,KAIOnnxLite.Attr b){
        return Objects.equals(a.name,b.name)&&Objects.equals(a.f,b.f)&&Objects.equals(a.i,b.i)&&
          Arrays.equals(a.s,b.s)&&Arrays.equals(a.floats,b.floats)&&Arrays.equals(a.ints,b.ints)&&
          ((a.t==null&&b.t==null)||(a.t!=null&&b.t!=null&&a.t.dataType==b.t.dataType&&
            Arrays.equals(a.t.dims,b.t.dims)&&Arrays.equals(a.t.raw,b.t.raw)&&Arrays.equals(a.t.fdata,b.t.fdata)));
    }
}
