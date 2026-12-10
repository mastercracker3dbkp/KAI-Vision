package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Productive YOLOX training, iteration 1: read-only structural inventory of an ONNX graph.
 * No changes to inference, GPU certification, model files, or weights.
 * A graph audit is NOT a declaration that its backbone/neck/head is trainable.
 */
public final class KAIYoloXProductionGraphAudit {
    private static final long MAX_ONNX_BYTES = 350L * 1024L * 1024L;
    private static final Set<String> DIFFERENTIABLE_NOW = Set.of("Conv");
    private KAIYoloXProductionGraphAudit() {}

    public enum Status { GRAPH_INVALID, CONV_TRAINING_FOUND_FULL_GRAPH_PENDING, NO_TRAINABLE_CONV }
    public record Convolution(int nodeIndex, String nodeName, String inputTensor,
            String weightName, String biasName, String outputTensor,
            int outputChannels, int inputChannelsPerGroup, int kernelHeight, int kernelWidth,
            int groups, long parameterCount, boolean trainable) {}
    public record Report(String modelSha256, String graphName, List<String> inputs,
            List<String> outputs, int totalNodes, Map<String,Integer> operationCounts,
            List<Convolution> convolutions, List<String> backwardMissing,
            List<String> problems, Status status) {
        public Report {
            inputs=List.copyOf(inputs); outputs=List.copyOf(outputs);
            operationCounts=Collections.unmodifiableMap(new LinkedHashMap<>(operationCounts));
            convolutions=List.copyOf(convolutions); backwardMissing=List.copyOf(backwardMissing);
            problems=List.copyOf(problems);
        }
        public int trainableConvolutions(){return (int)convolutions.stream().filter(Convolution::trainable).count();}
        public long trainableParameters(){return convolutions.stream().filter(Convolution::trainable)
                .mapToLong(Convolution::parameterCount).sum();}
        public boolean canStartFullGraphTraining(){return false;} // fail closed until all graph op gradients + SimOTA are certified
        public String manifest(){
            StringBuilder sb=new StringBuilder("KAI-YOLOX-PRODUCTIVE-TRAINING-GRAPH-AUDIT-1\n")
                .append("MODEL_SHA256\t").append(modelSha256).append('\n')
                .append("GRAPH\t").append(graphName.replace('\t',' ')).append('\n')
                .append("STATUS\t").append(status).append('\n')
                .append("FULL_GRAPH_TRAINING\tBLOCKED\n")
                .append("NODES\t").append(totalNodes).append('\n');
            for(var e:operationCounts.entrySet())sb.append("OP\t").append(e.getKey()).append('\t').append(e.getValue()).append('\n');
            for(Convolution c:convolutions)sb.append("CONV\t").append(c.nodeIndex).append('\t')
                .append(c.weightName).append('\t').append(c.outputChannels).append('\t')
                .append(c.inputChannelsPerGroup).append('\t').append(c.kernelHeight).append('\t')
                .append(c.kernelWidth).append('\t').append(c.groups).append('\t')
                .append(c.trainable).append('\n');
            for(String s:backwardMissing)sb.append("BACKWARD_MISSING\t").append(s).append('\n');
            for(String s:problems)sb.append("ISSUE\t").append(s.replace('\n',' ')).append('\n');
            return sb.toString();
        }
    }
    public static Report inspect(Path path) throws IOException {
        Objects.requireNonNull(path,"path");
        if(Files.isSymbolicLink(path)||!Files.isRegularFile(path,LinkOption.NOFOLLOW_LINKS)
                || Files.size(path)<1 || Files.size(path)>MAX_ONNX_BYTES)
            throw new IOException("ONNX missing, symlinked or exceeds bound");
        byte[] bytes=Files.readAllBytes(path);
        return inspect(KAIOnnxLite.parse(bytes), digest(bytes));
    }
    /** Package public for isolated synthetic-graph tests. */
    public static Report inspect(KAIOnnxLite.Model model,String modelSha256) {
        Objects.requireNonNull(model);
        if(model.graph==null||modelSha256==null||!modelSha256.matches("[a-f0-9]{64}"))
            throw new IllegalArgumentException("Invalid model or fingerprint");
        var graph=model.graph;
        Map<String,Integer> ops=new LinkedHashMap<>();
        LinkedHashSet<String> missing=new LinkedHashSet<>();
        List<String> issues=new ArrayList<>();
        List<Convolution> convs=new ArrayList<>();
        Map<String,String> producers=new HashMap<>();
        for(String s:graph.inputs)if(producers.putIfAbsent(s,"INPUT")!=null)issues.add("Duplicate graph input: "+s);
        // ONNX permits an initializer also to appear in graph.inputs (legacy exporters).
        for(String s:graph.initializers.keySet())producers.putIfAbsent(s,"WEIGHT");
        for(int idx=0;idx<graph.nodes.size();idx++) {
            KAIOnnxLite.Node node=graph.nodes.get(idx);
            String name=node.name==null||node.name.isBlank()?"node#"+idx:node.name;
            ops.merge(node.opType,1,Integer::sum);
            if(!DIFFERENTIABLE_NOW.contains(node.opType))missing.add(node.opType);
            for(String in:node.inputs)if(in!=null&&!in.isBlank()&&!producers.containsKey(in))
                issues.add("Node "+idx+" unresolved input: "+in);
            if(node.outputs.isEmpty())issues.add("Node "+idx+" has no outputs");
            for(String out:node.outputs)if(out!=null&&!out.isBlank()) {
                if(producers.putIfAbsent(out,name)!=null)issues.add("Duplicate tensor producer: "+out);
            }
            if(!"Conv".equals(node.opType))continue;
            boolean valid=true;
            if(node.inputs.size()<2||node.outputs.size()!=1){issues.add("Conv "+idx+" missing I/O");continue;}
            String wn=node.inputs.get(1);
            String bn=node.inputs.size()>2?node.inputs.get(2):"";
            KAIOnnxLite.Tensor wt=graph.initializers.get(wn);
            if(wt==null||wt.dims.length!=4){issues.add("Conv "+idx+" has no rank-4 constant weights");continue;}
            long[] d=wt.dims;
            for(long value:d)if(value<1||value>65536)valid=false;
            long group=node.i("group",1);
            if(group<1||group>65536||d[0]%group!=0)valid=false;
            long[] stride=node.ints("strides",1,1),dilation=node.ints("dilations",1,1),pad=node.ints("pads");
            if(stride.length!=2||dilation.length!=2||(pad.length!=0&&pad.length!=4))valid=false;
            for(long v:stride)if(v<1||v>16)valid=false;
            for(long v:dilation)if(v<1||v>16)valid=false;
            for(long v:pad)if(v<0||v>65536)valid=false;
            if(!bn.isBlank()) {
                KAIOnnxLite.Tensor bias=graph.initializers.get(bn);
                if(bias==null||bias.dims.length!=1||bias.dims[0]!=d[0])valid=false;
            }
            long param=0;
            try{param=Math.multiplyExact(Math.multiplyExact(Math.multiplyExact(d[0],d[1]),d[2]),d[3]);}
            catch(ArithmeticException e){valid=false;}
            if(param>100_000_000)valid=false;
            if(!valid)issues.add("Unsupported Conv parameters at node "+idx);
            convs.add(new Convolution(idx,name,node.inputs.get(0),wn,bn,node.outputs.get(0),
                (int)d[0],(int)d[1],(int)d[2],(int)d[3],(int)Math.min(group,Integer.MAX_VALUE),param,valid));
        }
        for(String o:graph.outputs)if(!producers.containsKey(o))issues.add("Missing graph output: "+o);
        if(graph.inputs.isEmpty()||graph.outputs.isEmpty())issues.add("Graph I/O incomplete");
        Status status=!issues.isEmpty()?Status.GRAPH_INVALID:
                convs.stream().anyMatch(Convolution::trainable)?Status.CONV_TRAINING_FOUND_FULL_GRAPH_PENDING:Status.NO_TRAINABLE_CONV;
        return new Report(modelSha256,graph.name==null?"":graph.name,graph.inputs,graph.outputs,
                graph.nodes.size(),ops,convs,List.copyOf(missing),issues,status);
    }
    public static String digest(byte[] bytes){
        try{return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));}
        catch(NoSuchAlgorithmException e){throw new IllegalStateException(e);}
    }
}
