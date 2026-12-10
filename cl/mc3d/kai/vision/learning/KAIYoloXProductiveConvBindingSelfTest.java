package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.util.Arrays;
import java.util.List;
import static cl.mc3d.kai.vision.learning.KAIYoloXTrainableConvolution.*;
public final class KAIYoloXProductiveConvBindingSelfTest {
    private static int checks;
    private static void yes(boolean b){checks++;if(!b)throw new AssertionError("Conv binding check "+checks);}
    public static void main(String[] args){
        KAIOnnxLite.Model m=new KAIOnnxLite.Model();m.graph=new KAIOnnxLite.Graph();
        m.graph.inputs.add("input");m.graph.outputs.add("detector_output");
        KAIOnnxLite.Tensor w=new KAIOnnxLite.Tensor();w.name="weights";w.dataType=KAIOnnxLite.FLOAT;
        w.dims=new long[]{1,1,2,2};w.fdata=new float[]{1,2,3,4};m.graph.initializers.put(w.name,w);
        KAIOnnxLite.Node c=new KAIOnnxLite.Node();c.opType="Conv";
        c.inputs.addAll(List.of("input","weights"));c.outputs.add("detector_output");m.graph.nodes.add(c);
        var bind=KAIYoloXProductiveConvBinding.bind(m,"c".repeat(64),0);
        yes(bind.originalModelSha256().equals("c".repeat(64)));
        yes(bind.spec().weightCount()==4);yes(bind.trainable().steps()==0);
        var input=new Tensor(1,1,2,2,new float[]{1,1,1,1});
        var pass=bind.trainable().forward(input);
        yes(Arrays.equals(pass.output().data(),new float[]{10}));
        bind.trainable().update(pass.backward(new Tensor(1,1,1,1,new float[]{1})),Hyper.safeDefaults());
        yes(bind.trainable().steps()==1);
        yes(Arrays.equals(w.fdata,new float[]{1,2,3,4}));
        try{KAIYoloXProductiveConvBinding.bind(m,"c".repeat(64),1);throw new AssertionError("missing reject");}
        catch(IllegalArgumentException ex){yes(true);}
        if(args.length>0){
            try {
                var path=java.nio.file.Path.of(args[0]);
                byte[] before=java.nio.file.Files.readAllBytes(path);
                var bound=KAIYoloXProductiveConvBinding.load(path,0);
                yes(bound.spec().weightCount()==4);
                bound.trainable().update(bound.trainable().forward(input)
                        .backward(new Tensor(1,1,1,1,new float[]{1})),Hyper.safeDefaults());
                yes(bound.trainable().steps()==1);
                yes(java.util.Arrays.equals(before,java.nio.file.Files.readAllBytes(path)));
            }catch(java.io.IOException ex){throw new AssertionError(ex);}
        }
        System.out.println("ONNX_CONV_BINDING_PASS checks="+checks);
    }
}
