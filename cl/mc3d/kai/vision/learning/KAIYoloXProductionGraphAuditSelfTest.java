package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.util.List;

public final class KAIYoloXProductionGraphAuditSelfTest {
    private static int checks;
    private static void yes(boolean b){checks++;if(!b)throw new AssertionError("Graph audit check "+checks);}
    private static KAIOnnxLite.Model graph(boolean bad, boolean activation){
        var m=new KAIOnnxLite.Model(); m.graph=new KAIOnnxLite.Graph();
        m.graph.name="synthetic_yolox";m.graph.inputs.add("image");
        KAIOnnxLite.Tensor w=new KAIOnnxLite.Tensor();w.name="weight";w.dataType=KAIOnnxLite.FLOAT;
        w.dims=new long[]{2,3,3,3};w.fdata=new float[54];m.graph.initializers.put(w.name,w);
        KAIOnnxLite.Node n=new KAIOnnxLite.Node();n.name="stem_conv";n.opType="Conv";
        n.inputs.addAll(List.of(bad?"absent":"image","weight"));n.outputs.add("stem");m.graph.nodes.add(n);
        if(activation){KAIOnnxLite.Node a=new KAIOnnxLite.Node();a.opType="Sigmoid";a.inputs.add("stem");a.outputs.add("output");m.graph.nodes.add(a);}
        m.graph.outputs.add(activation?"output":"stem");return m;
    }
    public static void main(String[] args){
        String hash="f".repeat(64);
        var good=KAIYoloXProductionGraphAudit.inspect(graph(false,true),hash);
        yes(good.status()==KAIYoloXProductionGraphAudit.Status.CONV_TRAINING_FOUND_FULL_GRAPH_PENDING);
        yes(good.trainableConvolutions()==1);yes(good.trainableParameters()==54);
        yes(good.backwardMissing().equals(List.of("Sigmoid")));yes(!good.canStartFullGraphTraining());
        yes(good.manifest().contains("FULL_GRAPH_TRAINING\tBLOCKED"));
        yes(good.manifest().contains("MODEL_SHA256\t"+hash));
        var broken=KAIYoloXProductionGraphAudit.inspect(graph(true,false),hash);
        yes(broken.status()==KAIYoloXProductionGraphAudit.Status.GRAPH_INVALID);
        yes(broken.problems().stream().anyMatch(x->x.contains("unresolved")));
        var duplicate=graph(false,false);KAIOnnxLite.Node second=new KAIOnnxLite.Node();
        second.opType="Identity";second.inputs.add("stem");second.outputs.add("stem");duplicate.graph.nodes.add(second);
        yes(KAIYoloXProductionGraphAudit.inspect(duplicate,hash).status()==KAIYoloXProductionGraphAudit.Status.GRAPH_INVALID);
        var noConv=graph(false,false);noConv.graph.nodes.clear();noConv.graph.outputs.clear();
        KAIOnnxLite.Node id=new KAIOnnxLite.Node();id.opType="Identity";id.inputs.add("image");id.outputs.add("copy");
        noConv.graph.nodes.add(id);noConv.graph.outputs.add("copy");
        yes(KAIYoloXProductionGraphAudit.inspect(noConv,hash).status()==KAIYoloXProductionGraphAudit.Status.NO_TRAINABLE_CONV);
        if(args.length>0){
            try {
                var inspected=KAIYoloXProductionGraphAudit.inspect(java.nio.file.Path.of(args[0]));
                yes(inspected.trainableConvolutions()==1);
                yes(inspected.status()==KAIYoloXProductionGraphAudit.Status.CONV_TRAINING_FOUND_FULL_GRAPH_PENDING);
                yes(inspected.totalNodes()==1);
                yes(!inspected.canStartFullGraphTraining());
            }catch(java.io.IOException ex){throw new AssertionError(ex);}
        }
        System.out.println("GRAPH_AUDIT_PASS checks="+checks);
    }
}
