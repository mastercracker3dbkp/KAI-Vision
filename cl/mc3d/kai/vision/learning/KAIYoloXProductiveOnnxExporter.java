package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;

/**
 * Iteration 11: surgical ONNX TensorProto FLOAT32 weight replacement.
 * No reconstruction of the graph, nodes, value_info, or unknown protobuf fields.
 * Publication writes a NEW file, never the original; this is NOT certification.
 */
public final class KAIYoloXProductiveOnnxExporter {
    private KAIYoloXProductiveOnnxExporter() {}
    private static final int LIMIT=350*1024*1024;
    public record Receipt(String sourceSha256,String exportedSha256,String classMapSha256,
                          String approvedStateSha256,long revision,List<String> changedInitializers,Path output){
        public Receipt { changedInitializers=List.copyOf(changedInitializers); }
    }
    public static Receipt exportApproved(Path original,
          KAIYoloXProductiveGraphOptimizer.State baseline,
          KAIYoloXProductiveGraphOptimizer.Candidate candidate,
          KAIYoloXProductiveRetentionGate.Verdict verdict,Path target) throws IOException {
        Objects.requireNonNull(baseline);Objects.requireNonNull(candidate);Objects.requireNonNull(verdict);
        if(!verdict.accepted() || !verdict.oldDigest().equals(baseline.digest()) ||
           !verdict.newDigest().equals(candidate.state().digest()) ||
           !candidate.baseDigest().equals(baseline.digest()) ||
           candidate.baseRevision()!=baseline.revision() ||
           candidate.state().revision()!=baseline.revision()+1 ||
           !candidate.state().classMapSha256().equals(baseline.classMapSha256()) ||
           !candidate.state().onnxSha256().equals(baseline.onnxSha256()) ||
           !baseline.layers().keySet().equals(candidate.state().layers().keySet()))
            throw new IllegalArgumentException("Unapproved/incompatible ONNX export candidate");
        if(original==null||target==null||!Files.isRegularFile(original,LinkOption.NOFOLLOW_LINKS)||
           Files.isSymbolicLink(original)||Files.size(original)<1||Files.size(original)>LIMIT||
           Files.exists(target,LinkOption.NOFOLLOW_LINKS)||
           original.toAbsolutePath().normalize().equals(target.toAbsolutePath().normalize()))
            throw new IOException("Source missing, target exists or source equals destination");
        byte[] source=Files.readAllBytes(original);
        String sha=KAIYoloXProductionGraphAudit.digest(source);
        if(!sha.equals(baseline.onnxSha256()))throw new IOException("Source ONNX changed after optimizer binding");
        KAIOnnxLite.Model graph=KAIOnnxLite.parse(source);
        Map<String,float[]> replacements=new TreeMap<>();
        Set<String> identifiers=new HashSet<>();
        for(var node:graph.graph.nodes){
            if(!node.opType.equals("Conv")||node.outputs.size()!=1)continue;
            String key=node.outputs.get(0);
            if(!baseline.layers().containsKey(key))continue;
            var old=baseline.layers().get(key);var now=candidate.state().layers().get(key);
            if(now==null||!old.spec().equals(now.spec())||node.inputs.size()<2||node.inputs.size()>3)
                throw new IllegalArgumentException("Conv structure differs: "+key);
            String weights=node.inputs.get(1);
            if(weights.isBlank()||!identifiers.add(weights))throw new IllegalArgumentException("Shared/empty Conv weight name");
            requireSame(graph,weights,old.weight());
            replacements.put(weights,now.weight());
            if(node.inputs.size()==3&&!node.inputs.get(2).isBlank()){
                String bias=node.inputs.get(2);
                if(!identifiers.add(bias))throw new IllegalArgumentException("Shared Conv bias");
                requireSame(graph,bias,old.bias());
                replacements.put(bias,now.bias());
            }else {
                for(float v:now.bias())if(v!=0f)throw new IllegalArgumentException("Nonzero trained bias for Conv without ONNX bias");
            }
        }
        if(replacements.isEmpty()||replacements.size()>1024||
           baseline.layers().size()!=graph.graph.nodes.stream().filter(n->n.opType.equals("Conv")&&
               n.outputs.size()==1&&baseline.layers().containsKey(n.outputs.get(0))).count())
            throw new IllegalArgumentException("Missing trained Conv mapping");
        for(var n:graph.graph.nodes){
            if(n.opType.equals("Conv")&&n.outputs.size()==1&&baseline.layers().containsKey(n.outputs.get(0)))continue;
            for(String input:n.inputs)if(replacements.containsKey(input))
                throw new IllegalArgumentException("Shared initializer used outside selected Conv: "+input);
        }
        byte[] exported=replace(source,replacements);
        if(exported.length>LIMIT)throw new IOException("Export size limit");
        // Re-parse both documents and prove every tensor outside the selection is identical.
        KAIOnnxLite.Model after=KAIOnnxLite.parse(exported);
        if(!graph.opsets.equals(after.opsets)||graph.graph.nodes.size()!=after.graph.nodes.size()||
             !graph.graph.initializers.keySet().equals(after.graph.initializers.keySet()) ||
             !graph.graph.inputs.equals(after.graph.inputs)||!graph.graph.outputs.equals(after.graph.outputs))
            throw new IOException("Export modified graph structure");
        for(var e:graph.graph.initializers.entrySet()){
            var b=after.graph.initializers.get(e.getKey());
            if(!Arrays.equals(e.getValue().dims,b.dims)||e.getValue().dataType!=b.dataType)
                throw new IOException("Initializer dimensions/type changed");
            if(replacements.containsKey(e.getKey())){
                if(!Arrays.equals(replacements.get(e.getKey()),b.floats()))throw new IOException("Export weights mismatch");
            } else if(!Arrays.equals(e.getValue().raw,b.raw)||
                      !Arrays.equals(e.getValue().fdata,b.fdata)||
                      !Arrays.equals(e.getValue().i64,b.i64)||!Arrays.equals(e.getValue().i32,b.i32))
                throw new IOException("Unselected ONNX initializer changed");
        }
        // Fail closed on existing destination and disallow non-atomic destination publication.
        Path parent=target.toAbsolutePath().normalize().getParent();
        if(parent==null||!Files.isDirectory(parent)||Files.isSymbolicLink(parent))throw new IOException("Unsafe export directory");
        Path tmp=Files.createTempFile(parent,".kai-yolox-export-",".partial");
        try {
            Files.write(tmp,exported,StandardOpenOption.TRUNCATE_EXISTING);
            if(!KAIYoloXProductionGraphAudit.digest(Files.readAllBytes(tmp)).equals(KAIYoloXProductionGraphAudit.digest(exported)))
                throw new IOException("Staged ONNX failed digest check");
            try {Files.move(tmp,target,StandardCopyOption.ATOMIC_MOVE);}
            catch(AtomicMoveNotSupportedException e){throw new IOException("Atomic publication unavailable",e);}
        } finally {Files.deleteIfExists(tmp);}
        return new Receipt(sha,KAIYoloXProductionGraphAudit.digest(exported),baseline.classMapSha256(),
                           candidate.state().digest(),candidate.state().revision(),List.copyOf(replacements.keySet()),target);
    }
    private static void requireSame(KAIOnnxLite.Model m,String name,float[] baseline){
        KAIOnnxLite.Tensor t=m.graph.initializers.get(name);
        if(t==null||t.dataType!=KAIOnnxLite.FLOAT||t.count()!=baseline.length)
            throw new IllegalArgumentException("Unsupported ONNX FLOAT32 initializer: "+name);
        float[] prior=t.floats();
        for(int i=0;i<prior.length;i++)if(Float.floatToRawIntBits(prior[i])!=Float.floatToRawIntBits(baseline[i]))
            throw new IllegalArgumentException("Training baseline differs from original ONNX initializer: "+name);
    }
    private static byte[] replace(byte[] original,Map<String,float[]> weights) throws IOException {
        List<Field> fields=fields(original);int graphs=0;
        ByteArrayOutputStream out=new ByteArrayOutputStream(original.length+1024);
        for(Field f:fields){
            if(f.number==7&&f.wire==2){graphs++;
                putBytes(out,7,rewriteGraph(f.bytes(original),weights));
            } else out.write(original,f.start,f.end-f.start);
        }
        if(graphs!=1)throw new IOException("Ambiguous ONNX graph count");
        return out.toByteArray();
    }
    private static byte[] rewriteGraph(byte[] original,Map<String,float[]> weights) throws IOException {
        ByteArrayOutputStream out=new ByteArrayOutputStream(original.length+1024);
        Set<String> updated=new HashSet<>();
        for(Field f:fields(original)){
            if(f.number==5&&f.wire==2){
                byte[] tensor=f.bytes(original);String name=tensorName(tensor);
                if(weights.containsKey(name)){
                    if(!updated.add(name))throw new IOException("Duplicate initializer name "+name);
                    putBytes(out,5,rewriteTensor(tensor,weights.get(name)));
                    continue;
                }
            }
            out.write(original,f.start,f.end-f.start);
        }
        if(!updated.equals(weights.keySet()))throw new IOException("Missing initializer replacement: "+weights.keySet());
        return out.toByteArray();
    }
    private static String tensorName(byte[] bytes) throws IOException {
        String name=null;
        for(Field f:fields(bytes))if(f.number==8&&f.wire==2){
            if(name!=null)throw new IOException("Duplicate ONNX tensor name");
            name=new String(f.bytes(bytes),java.nio.charset.StandardCharsets.UTF_8);
        }
        return name;
    }
    private static byte[] rewriteTensor(byte[] bytes,float[] values) throws IOException {
        ByteArrayOutputStream out=new ByteArrayOutputStream(bytes.length+128);
        boolean typeSeen=false;int dataFields=0;
        for(Field f:fields(bytes)){
            if(f.number==13||f.number==14)throw new IOException("External tensor data unsupported");
            if(f.number==2){typeSeen=true;if(f.wire!=0||readVarint(bytes,f.valueStart,f.end).value!=1)
                throw new IOException("Unsupported ONNX tensor data type");}
            if(f.number==4||f.number==9){dataFields++;continue;}
            out.write(bytes,f.start,f.end-f.start);
        }
        if(!typeSeen||dataFields==0||dataFields>1)throw new IOException("Unsupported/duplicate tensor storage");
        ByteBuffer buffer=ByteBuffer.allocate(Math.multiplyExact(values.length,4)).order(ByteOrder.LITTLE_ENDIAN);
        for(float v:values){if(!Float.isFinite(v))throw new IOException("Nonfinite trained ONNX value");buffer.putFloat(v);}
        putBytes(out,9,buffer.array());return out.toByteArray();
    }
    private record Var(long value,int end) {}
    private record Field(int number,int wire,int start,int valueStart,int end){
        byte[] bytes(byte[] all){return Arrays.copyOfRange(all,valueStart,end);}
    }
    private static List<Field> fields(byte[] b) throws IOException {
        List<Field> out=new ArrayList<>();int off=0;
        while(off<b.length){
            int start=off;Var tag=readVarint(b,off,b.length);off=tag.end;
            int no=(int)(tag.value>>>3),w=(int)(tag.value&7);
            if(no<1)throw new IOException("Bad protobuf field number");
            int valueStart=off;
            if(w==0)off=readVarint(b,off,b.length).end;
            else if(w==1)off=Math.addExact(off,8);
            else if(w==5)off=Math.addExact(off,4);
            else if(w==2){Var len=readVarint(b,off,b.length);if(len.value<0||len.value>Integer.MAX_VALUE)throw new IOException("Invalid protobuf length");
               off=len.end;valueStart=off;off=Math.addExact(off,(int)len.value);
            }else throw new IOException("Unknown protobuf wire type "+w);
            if(off>b.length)throw new IOException("Truncated protobuf field");
            out.add(new Field(no,w,start,valueStart,off));
        }
        return out;
    }
    private static Var readVarint(byte[] b,int p,int end) throws IOException {
        long result=0;
        for(int i=0;i<10&&p<end;i++){
            int c=b[p++]&255;
            if(i==9&&c>1)throw new IOException("Overflow protobuf varint");
            result|=(long)(c&127)<<(i*7);
            if((c&128)==0)return new Var(result,p);
        }
        throw new IOException("Truncated protobuf varint");
    }
    private static void putBytes(ByteArrayOutputStream out,int field,byte[] data){
        putVar(out,((long)field<<3)|2);putVar(out,data.length);out.writeBytes(data);
    }
    private static void putVar(ByteArrayOutputStream out,long value){
        while((value&~127L)!=0){out.write(((int)value&127)|128);value>>>=7;}out.write((int)value);
    }
}
