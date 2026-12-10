package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;

/**
 * Iterations 1+2: bind ONE ONNX Conv's trainable Java parameter copies to a
 * read-only model fingerprint. Does not alter, serialize or promote ONNX weights.
 * The productive backbone/neck/head is NOT trainable end-to-end until graph
 * autodiff and YOLOX detection losses are implemented and certified.
 */
public final class KAIYoloXProductiveConvBinding {
    private KAIYoloXProductiveConvBinding() {}
    public record BoundLayer(String originalModelSha256,int nodeIndex,String weightName,
            KAIYoloXTrainableConvolution.Spec spec,
            KAIYoloXTrainableConvolution.Trainable trainable) {}

    public static BoundLayer load(Path onnx,int nodeIndex) throws IOException {
        Objects.requireNonNull(onnx);
        if(!Files.isRegularFile(onnx,LinkOption.NOFOLLOW_LINKS)||Files.isSymbolicLink(onnx)||
                Files.size(onnx)>350L*1024*1024||Files.size(onnx)<1)
            throw new IOException("Untrusted/missing ONNX file");
        byte[] bytes=Files.readAllBytes(onnx);
        KAIOnnxLite.Model model=KAIOnnxLite.parse(bytes);
        return bind(model,KAIYoloXProductionGraphAudit.digest(bytes),nodeIndex);
    }
    public static BoundLayer bind(KAIOnnxLite.Model model,String sha256,int nodeIndex) {
        KAIYoloXProductionGraphAudit.Report report=KAIYoloXProductionGraphAudit.inspect(model,sha256);
        if(report.status()!=KAIYoloXProductionGraphAudit.Status.CONV_TRAINING_FOUND_FULL_GRAPH_PENDING)
            throw new IllegalArgumentException("Graph structurally invalid or lacks Conv weights");
        KAIYoloXProductionGraphAudit.Convolution conv=report.convolutions().stream()
            .filter(v->v.nodeIndex()==nodeIndex&&v.trainable()).findFirst()
            .orElseThrow(()->new IllegalArgumentException("Node is not a supported ONNX Conv"));
        KAIOnnxLite.Node node=model.graph.nodes.get(nodeIndex);
        KAIOnnxLite.Tensor weights=model.graph.initializers.get(conv.weightName());
        String bn=conv.biasName();
        float[] bias=bn.isBlank()?new float[conv.outputChannels()]:
                model.graph.initializers.get(bn).floats().clone();
        long[] st=node.ints("strides",1,1),dil=node.ints("dilations",1,1),pad=node.ints("pads");
        // auto_pad SAME depends on runtime input geometry, so keep it out of this
        // subgraph-level training foundation until full shape propagation exists.
        String autoPad=node.s("auto_pad","NOTSET");
        if(!autoPad.isBlank()&&!autoPad.equals("NOTSET")&&!autoPad.equals("VALID"))
            throw new IllegalArgumentException("Dynamic Conv auto_pad requires graph shape propagation");
        int[] p=pad.length==4?new int[]{(int)pad[0],(int)pad[1],(int)pad[2],(int)pad[3]}:new int[4];
        int inputChannels=conv.inputChannelsPerGroup()*conv.groups();
        var spec=new KAIYoloXTrainableConvolution.Spec(inputChannels,conv.outputChannels(),
            conv.kernelHeight(),conv.kernelWidth(),(int)st[0],(int)st[1],
            p[0],p[1],p[2],p[3],(int)dil[0],(int)dil[1],conv.groups());
        // Explicit clones: never hold the ONNX initializer's mutable arrays.
        var trainable=new KAIYoloXTrainableConvolution.Trainable(spec,weights.floats().clone(),bias);
        return new BoundLayer(sha256,nodeIndex,conv.weightName(),spec,trainable);
    }
}
