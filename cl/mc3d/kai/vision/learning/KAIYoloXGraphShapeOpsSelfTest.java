package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.util.Arrays;
import java.util.List;

public final class KAIYoloXGraphShapeOpsSelfTest {
    private static int checks;
    private static void yes(boolean ok){checks++;if(!ok)throw new AssertionError("Shape ops test #"+checks);}
    private static void close(double a,double b){yes(Math.abs(a-b)<0.002);}
    private static void reject(Runnable r){boolean bad=false;try{r.run();}catch(IllegalArgumentException e){bad=true;}yes(bad);}
    private static KAIYoloXTrainableConvolution.Tensor tensor(float...v){return new KAIYoloXTrainableConvolution.Tensor(1,2,2,2,v);}
    private static double loss(float[] input){var t=new KAIYoloXBackboneAutodiff.Tape("in",tensor(input));t.transpose("perm","in",new long[]{0,2,3,1});t.reshape("flat","perm",new long[]{1,1,2,4});
        float[] y=t.value("flat").data();double ans=0;for(int i=0;i<y.length;i++)ans+=y[i]*(i+1);return ans;}
    private static KAIOnnxLite.Tensor init(){var x=new KAIOnnxLite.Tensor();x.name="shape";x.dataType=KAIOnnxLite.INT64;x.dims=new long[]{4};x.i64=new long[]{1,1,2,4};return x;}
    private static KAIOnnxLite.Node node(String op,String out,String...in){var x=new KAIOnnxLite.Node();x.opType=op;x.inputs.addAll(List.of(in));x.outputs.add(out);return x;}
    public static void main(String[] args){
        float[] data={.1f,.2f,.3f,.4f,.5f,.6f,.7f,.8f};var t=new KAIYoloXBackboneAutodiff.Tape("in",tensor(data));
        t.transpose("perm","in",new long[]{0,2,3,1});t.reshape("flat","perm",new long[]{1,1,2,4});
        yes(Arrays.equals(t.value("flat").data(),new float[]{.1f,.5f,.2f,.6f,.3f,.7f,.4f,.8f}));
        yes(t.value("perm").c()==2&&t.value("perm").h()==2&&t.value("perm").w()==2);
        float[] d=new float[8];for(int i=0;i<8;i++)d[i]=i+1;
        var result=t.backward("flat",new KAIYoloXTrainableConvolution.Tensor(1,1,2,4,d));
        float[] dx=result.tensorGradients().get("in").data();
        for(int i=0;i<8;i++){float[] plus=data.clone(),minus=data.clone();plus[i]+=1e-3;minus[i]-=1e-3;close(dx[i],(loss(plus)-loss(minus))/2e-3);}
        var transpose=KAIYoloXGraphShapeOps.transpose(tensor(data),new long[]{0,3,2,1});
        yes(transpose.backward(transpose.output()).size()==1);
        reject(()->KAIYoloXGraphShapeOps.transpose(tensor(data),new long[]{0,0,2,3}));
        reject(()->KAIYoloXGraphShapeOps.reshape(tensor(data),new long[]{1,2,3,4}));
        reject(()->KAIYoloXGraphShapeOps.reshape(tensor(data),new long[]{1,1,-1,-1}));
        reject(()->KAIYoloXGraphShapeOps.reshape(tensor(data),new long[]{1,2,8}));
        var valid=KAIYoloXGraphShapeOps.reshape(tensor(data),new long[]{0,1,-1,4});yes(valid.output().h()==2);
        var model=new KAIOnnxLite.Model();model.graph=new KAIOnnxLite.Graph();model.graph.inputs.add("in");model.graph.initializers.put("shape",init());
        var node=node("Transpose","perm","in");var attr=new KAIOnnxLite.Attr();attr.ints=new long[]{0,2,3,1};node.attrs.put("perm",attr);model.graph.nodes.add(node);
        model.graph.nodes.add(node("Reshape","flat","perm","shape"));model.graph.outputs.add("flat");
        var parsed=KAIYoloXBackboneAutodiff.fromModel(model,"a".repeat(64),"in",tensor(data),"flat");
        yes(Arrays.equals(parsed.value("flat").data(),t.value("flat").data()));
        yes(parsed.backward("flat",new KAIYoloXTrainableConvolution.Tensor(1,1,2,4,d)).tensorGradients().containsKey("in"));
        var incompatible=KAIYoloXGraphShapeOps.reshape(tensor(data),new long[]{1,1,4,2});
        reject(()->incompatible.backward(new KAIYoloXTrainableConvolution.Tensor(1,1,2,4,d)));
        System.out.println("YOLOX_SHAPE_OPS_PASS checks="+checks);
    }
}
