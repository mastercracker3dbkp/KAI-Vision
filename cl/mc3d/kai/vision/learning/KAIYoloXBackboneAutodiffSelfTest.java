package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.util.List;
import java.util.Arrays;

/** Iteration 4: residual branch and neck pooling/upsampling reverse-mode checks. */
public final class KAIYoloXBackboneAutodiffSelfTest {
    private static int checks;
    private static void yes(boolean ok){checks++;if(!ok)throw new AssertionError("Backbone autodiff check "+checks);}
    private static void close(double actual,double expected,double tol){yes(Math.abs(actual-expected)<=tol);}
    private static void reject(Runnable r){boolean rejected=false;try{r.run();}catch(IllegalArgumentException ex){rejected=true;}yes(rejected);}
    private static KAIYoloXTrainableConvolution.Tensor x(float...v){return new KAIYoloXTrainableConvolution.Tensor(1,1,2,2,v);}
    private static KAIYoloXTrainableConvolution.Spec spec(){return new KAIYoloXTrainableConvolution.Spec(1,1,1,1,1,1,0,0,0,0,1,1,1);}
    private static KAIYoloXBackboneAutodiff.Tape tape(float w1,float w2,float[] pixels){
        var graph=new KAIYoloXBackboneAutodiff.Tape("input",x(pixels));
        graph.conv("conv1","input",spec(),new float[]{w1},new float[]{0});
        graph.sigmoid("gate","conv1");graph.mul("silu","conv1","gate");
        graph.conv("conv2","silu",spec(),new float[]{w2},new float[]{0});
        graph.add("residual","conv2","silu");
        graph.maxPool("pool","residual",2,2,2,2,0,0,0,0);
        graph.resize("upsampled","pool",2,2);
        graph.concat("neck",List.of("residual","upsampled"));
        graph.slice("headBranch","neck",0,1);
        return graph;
    }
    private static double scalar(float w1,float w2,float[] v){
        float[] result=tape(w1,w2,v).value("neck").data();double sum=0;
        for(float a:result)sum+=a;return sum;
    }
    private static KAIYoloXTrainableConvolution.Tensor ones(int c){float[] x=new float[4*c];Arrays.fill(x,1);return new KAIYoloXTrainableConvolution.Tensor(1,c,2,2,x);}
    private static KAIOnnxLite.Tensor init(String name,float weight){
        var t=new KAIOnnxLite.Tensor();t.name=name;t.dataType=KAIOnnxLite.FLOAT;t.dims=new long[]{1,1,1,1};t.fdata=new float[]{weight};return t;
    }
    private static KAIOnnxLite.Node node(String type,String output,String... inputs){
        var n=new KAIOnnxLite.Node();n.name=output;n.opType=type;n.inputs.addAll(List.of(inputs));n.outputs.add(output);return n;
    }
    private static KAIOnnxLite.Model model(){
        var model=new KAIOnnxLite.Model();model.graph=new KAIOnnxLite.Graph();
        var graph=model.graph;graph.name="csp_pan_synthetic";graph.inputs.add("input");
        graph.initializers.put("w1",init("w1",.7f));graph.initializers.put("w2",init("w2",.3f));
        graph.nodes.add(node("Conv","conv1","input","w1"));
        graph.nodes.add(node("Sigmoid","gate","conv1"));
        graph.nodes.add(node("Mul","silu","conv1","gate"));
        graph.nodes.add(node("Conv","conv2","silu","w2"));
        graph.nodes.add(node("Add","residual","conv2","silu"));
        var pool=node("MaxPool","pool","residual");var k=new KAIOnnxLite.Attr();k.ints=new long[]{2,2};pool.attrs.put("kernel_shape",k);
        var st=new KAIOnnxLite.Attr();st.ints=new long[]{2,2};pool.attrs.put("strides",st);graph.nodes.add(pool);
        // Graph stops at residual/pool for typed graph adapter tests; Resize needs explicit mode semantics.
        graph.outputs.add("pool");return model;
    }
    public static void main(String[] args){
        float[] p={.15f,1.1f,-.2f,.7f};
        var tape=tape(.7f,.3f,p);
        yes(tape.value("neck").c()==2);
        yes(tape.value("headBranch").c()==1);
        yes(tape.tensors().contains("upsampled"));
        var result=tape.backward("neck",ones(2));
        yes(result.convolutionGradients().size()==2);
        yes(result.tensorGradients().containsKey("input"));
        yes(result.tensorGradients().containsKey("silu"));
        float[] dw1=result.convolutionGradients().get("conv1").weight();
        float[] dw2=result.convolutionGradients().get("conv2").weight();
        double eps=1e-3;
        close(dw1[0],(scalar(.7f+(float)eps,.3f,p)-scalar(.7f-(float)eps,.3f,p))/(2*eps),1e-3);
        close(dw2[0],(scalar(.7f,.3f+(float)eps,p)-scalar(.7f,.3f-(float)eps,p))/(2*eps),1e-3);
        float[] dx=result.tensorGradients().get("input").data();
        for(int j=0;j<4;j++){
            float[] plus=p.clone(),minus=p.clone();plus[j]+=eps;minus[j]-=eps;
            close(dx[j],(scalar(.7f,.3f,plus)-scalar(.7f,.3f,minus))/(2*eps),1e-3);
        }
        var branch=tape.backward("headBranch",x(1,1,1,1));
        yes(branch.convolutionGradients().size()==2);
        yes(branch.tensorGradients().get("pool")!=null && branch.tensorGradients().get("pool").data()[0]==0f);
        reject(()->tape.backward("neck",x(1,1,1,1)));
        reject(()->tape.sigmoid("conv1","input"));
        reject(()->tape.add("bad","unknown","input"));
        reject(()->tape.maxPool("bad","input",8,8,1,1,0,0,0,0));
        var typed=KAIYoloXBackboneAutodiff.fromModel(model(),"a".repeat(64),"input",x(p),"pool");
        var manual=tape(.7f,.3f,p);
        close(typed.value("pool").data()[0],manual.value("pool").data()[0],1e-5);
        var typedBack=typed.backward("pool",new KAIYoloXTrainableConvolution.Tensor(1,1,1,1,new float[]{1}));
        yes(typedBack.convolutionGradients().size()==2);
        yes(typedBack.tensorGradients().containsKey("input"));
        var invalid=model();invalid.graph.nodes.add(node("UnsupportedCustom","bad","pool"));invalid.graph.outputs.clear();invalid.graph.outputs.add("bad");
        reject(()->KAIYoloXBackboneAutodiff.fromModel(invalid,"a".repeat(64),"input",x(p),"bad"));
        // Non-reachable unsupported head must not block a safe backbone prefix.
        var prefix=KAIYoloXBackboneAutodiff.fromModel(invalid,"a".repeat(64),"input",x(p),"pool");
        yes(prefix.value("pool").data()[0]==typed.value("pool").data()[0]);
        var changed=model();changed.graph.initializers.get("w1").fdata[0]=.2f;
        close(tape(.7f,.3f,p).value("pool").data()[0],typed.value("pool").data()[0],1e-5);
        yes(Math.abs(KAIYoloXBackboneAutodiff.fromModel(changed,"b".repeat(64),"input",x(p),"pool").value("pool").data()[0]-typed.value("pool").data()[0])>1e-4);
        if(args.length>0){
            try {
                var serialized=KAIYoloXBackboneAutodiff.fromOnnx(java.nio.file.Path.of(args[0]),"input",
                    x(1,2,3,4),"detector_output");
                yes(serialized.value("detector_output").h()==1);
                yes(serialized.value("detector_output").w()==1);
                var grad=serialized.backward("detector_output",new KAIYoloXTrainableConvolution.Tensor(1,1,1,1,new float[]{1}));
                yes(grad.convolutionGradients().size()==1);
                yes(grad.tensorGradients().get("input")!=null);
            } catch(java.io.IOException ex){throw new AssertionError(ex);}
        }
        System.out.println("BACKBONE_AUTODIFF_PASS checks="+checks);
    }
}
