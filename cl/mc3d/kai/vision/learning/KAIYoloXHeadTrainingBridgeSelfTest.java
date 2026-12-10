package cl.mc3d.kai.vision.learning;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public final class KAIYoloXHeadTrainingBridgeSelfTest {
    private static int checks;
    private static void ok(boolean good){if(!good)throw new AssertionError("HEAD BRIDGE "+(checks+1));checks++;}
    private static void close(double a,double b,double delta){ok(Double.isFinite(a)&&Double.isFinite(b)&&Math.abs(a-b)<=delta);}
    private static void reject(Runnable r){try{r.run();throw new AssertionError("Unsafe accepted");}catch(IllegalArgumentException ex){checks++;}}
    private static KAIYoloXTrainableConvolution.Tensor raw(double tx,double ty,double tw,double obj,double cls){
        float[] x={(float)tx,(float)ty,(float)tw,0,(float)obj,(float)cls,-1f};
        return new KAIYoloXTrainableConvolution.Tensor(1,7,1,1,x);
    }
    private static KAIYoloXDetectionObjective.Truth gt(double x,double y){
        return new KAIYoloXDetectionObjective.Truth(0,new KAIYoloXDetectionObjective.Box(x,y,6,7));
    }
    private static KAIYoloXHeadTrainingBridge.TrainingPass evaluate(double tx,double ty,double tw,double obj,double cls){
        var t=new KAIYoloXBackboneAutodiff.Tape("h",raw(tx,ty,tw,obj,cls));
        return KAIYoloXHeadTrainingBridge.evaluate(t,List.of(new KAIYoloXHeadTrainingBridge.Level("h",8)),
            List.of(gt(4.5,4)),KAIYoloXDetectionObjective.Policy.defaults());
    }
    public static void main(String[] args){
        var pass=evaluate(.5,.45,-.12,.5,1);
        ok(pass.loss().positives()==1);ok(pass.assignment().matches().size()==1);
        ok(pass.headGradients().get("h").c()==7);
        ok(pass.backward().tensorGradients().containsKey("h"));
        float[] grad=pass.headGradients().get("h").data();
        double eps=1e-3;
        close(grad[0],(evaluate(.5+eps,.45,-.12,.5,1).loss().boxLoss()-
                       evaluate(.5-eps,.45,-.12,.5,1).loss().boxLoss())/(2*eps),.003);
        close(grad[1],(evaluate(.5,.45+eps,-.12,.5,1).loss().boxLoss()-
                       evaluate(.5,.45-eps,-.12,.5,1).loss().boxLoss())/(2*eps),.003);
        close(grad[2],(evaluate(.5,.45,-.12+eps,.5,1).loss().boxLoss()-
                       evaluate(.5,.45,-.12-eps,.5,1).loss().boxLoss())/(2*eps),.003);
        // Height exponent uses h * dh/dheight; same detached-IoU rule.
        var altered=new KAIYoloXBackboneAutodiff.Tape("h",
            new KAIYoloXTrainableConvolution.Tensor(1,7,1,1,new float[]{.5f,.45f,-.12f,.1f,.5f,1f,-1f}));
        var heightPass=KAIYoloXHeadTrainingBridge.evaluate(altered,
            List.of(new KAIYoloXHeadTrainingBridge.Level("h",8)),List.of(gt(4.5,4)),
            KAIYoloXDetectionObjective.Policy.defaults());
        ok(Double.isFinite(heightPass.headGradients().get("h").data()[3]));
        close(grad[4],(evaluate(.5,.45,-.12,.5+eps,1).loss().totalLoss()-
                       evaluate(.5,.45,-.12,.5-eps,1).loss().totalLoss())/(2*eps),.003);
        close(grad[5],(evaluate(.5,.45,-.12,.5,1+eps).loss().totalLoss()-
                       evaluate(.5,.45,-.12,.5,1-eps).loss().totalLoss())/(2*eps),.003);
        // A live trainable Conv connects objective gradients to dw/db/dinput.
        var x=new KAIYoloXTrainableConvolution.Tensor(1,1,1,1,new float[]{1});
        var spec=new KAIYoloXTrainableConvolution.Spec(1,7,1,1,1,1,0,0,0,0,1,1,1);
        float[] weights={.5f,.45f,-.12f,0f,.5f,1f,-1f};
        float[] biases=new float[7];
        var tape=new KAIYoloXBackboneAutodiff.Tape("input",x);
        tape.conv("head", "input",spec,weights,biases);
        var trained=KAIYoloXHeadTrainingBridge.evaluate(tape,
            List.of(new KAIYoloXHeadTrainingBridge.Level("head",8)),List.of(gt(4.5,4)),
            KAIYoloXDetectionObjective.Policy.defaults());
        ok(trained.backward().convolutionGradients().containsKey("head"));
        var d=trained.backward().convolutionGradients().get("head");
        ok(d.weight().length==7);ok(d.input().length==1);ok(d.bias().length==7);
        for(int i=0;i<7;i++)close(d.weight()[i],trained.headGradients().get("head").data()[i],1e-6);
        // Multi-scale gradients accumulate in one reverse pass without double counting.
        var bigger=new KAIYoloXTrainableConvolution.Tensor(1,1,2,2,new float[]{1,1,1,1});
        var multi=new KAIYoloXBackboneAutodiff.Tape("in",bigger);
        multi.conv("h8","in",spec,weights,biases);
        var spec2=new KAIYoloXTrainableConvolution.Spec(1,7,2,2,2,2,0,0,0,0,1,1,1);
        var w2=new float[28];for(int i=0;i<7;i++)w2[i*4]=weights[i];
        multi.conv("h16","in",spec2,w2,biases);
        var levels=List.of(new KAIYoloXHeadTrainingBridge.Level("h8",8),new KAIYoloXHeadTrainingBridge.Level("h16",16));
        var result=KAIYoloXHeadTrainingBridge.evaluate(multi,levels,List.of(gt(4.5,4)),
            KAIYoloXDetectionObjective.Policy.defaults());
        ok(result.headGradients().size()==2);ok(result.loss().gradients().size()==5);
        ok(result.backward().convolutionGradients().size()==2);
        ok(result.backward().tensorGradients().containsKey("in"));
        var single1=multi.backward("h8",result.headGradients().get("h8"));
        var single2=multi.backward("h16",result.headGradients().get("h16"));
        float[] accum=result.backward().tensorGradients().get("in").data(),
                one=single1.tensorGradients().get("in").data(),two=single2.tensorGradients().get("in").data();
        for(int i=0;i<4;i++)close(accum[i],one[i]+two[i],1e-5);
        // Empty images train objectness only; object boxes/cls gradients are zero.
        var none=KAIYoloXHeadTrainingBridge.evaluate(tape,
            List.of(new KAIYoloXHeadTrainingBridge.Level("head",8)),List.of(),
            KAIYoloXDetectionObjective.Policy.defaults());
        ok(none.loss().positives()==0);ok(none.loss().boxLoss()==0);
        ok(none.headGradients().get("head").data()[4]>0);
        ok(none.headGradients().get("head").data()[5]==0);
        reject(()->KAIYoloXHeadTrainingBridge.evaluate(tape,
            List.of(new KAIYoloXHeadTrainingBridge.Level("head",8),new KAIYoloXHeadTrainingBridge.Level("head",8)),
            List.of(),KAIYoloXDetectionObjective.Policy.defaults()));
        reject(()->KAIYoloXHeadTrainingBridge.evaluate(tape,List.of(new KAIYoloXHeadTrainingBridge.Level("head",8)),
            List.of(gt(200,200)),KAIYoloXDetectionObjective.Policy.defaults()));
        reject(()->KAIYoloXHeadTrainingBridge.evaluate(multi,
            List.of(new KAIYoloXHeadTrainingBridge.Level("h8",8),new KAIYoloXHeadTrainingBridge.Level("h16",8)),
            List.of(),KAIYoloXDetectionObjective.Policy.defaults()));
        reject(()->KAIYoloXHeadTrainingBridge.evaluate(new KAIYoloXBackboneAutodiff.Tape("h",raw(.5,0,13,1,1)),
            List.of(new KAIYoloXHeadTrainingBridge.Level("h",8)),List.of(),
            KAIYoloXDetectionObjective.Policy.defaults()));
        // 8400 anchors, typical YOLOX 640x640 P5 total; no old 4096 cap.
        // The single synthetic level is 80x105 solely to exercise the bound.
        var large=new KAIYoloXBackboneAutodiff.Tape("wide",
            new KAIYoloXTrainableConvolution.Tensor(1,6,80,105,new float[6*80*105]));
        var largeResult=KAIYoloXHeadTrainingBridge.evaluate(large,
            List.of(new KAIYoloXHeadTrainingBridge.Level("wide",8)),List.of(),
            KAIYoloXDetectionObjective.Policy.defaults());
        ok(largeResult.loss().gradients().size()==8400);
        ok(largeResult.headGradients().get("wide").data().length==50400);
        reject(()->KAIYoloXDetectionObjective.computeWithMatches(
            List.of(new KAIYoloXDetectionObjective.Prediction(
                new KAIYoloXDetectionObjective.Anchor(4,4,8),
                new KAIYoloXDetectionObjective.Box(4,4,8,8),0,new double[]{0})),
            List.of(new KAIYoloXDetectionObjective.Truth(0,
                new KAIYoloXDetectionObjective.Box(4,4,8,8))),
            KAIYoloXDetectionObjective.Policy.defaults(),
            List.of(new KAIYoloXDetectionObjective.Match(0,0,.1,1))));
        System.out.println("YOLOX_HEAD_TRAINING_BRIDGE_PASS checks="+checks);
    }
}
