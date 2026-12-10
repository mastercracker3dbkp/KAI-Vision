package cl.mc3d.kai.vision.learning;

import java.util.List;

public final class KAIYoloXDetectionObjectiveSelfTest {
    private static int checks;
    private static void ok(boolean b){checks++;if(!b)throw new AssertionError("YOLOX loss check " + checks);}
    private static void close(double a,double b,double tol){ok(Math.abs(a-b)<=tol);}
    private static void reject(Runnable r){boolean bad=false;try{r.run();}catch(IllegalArgumentException e){bad=true;}ok(bad);}
    private static KAIYoloXDetectionObjective.Prediction p(double cx,double cy,double w,double h,double obj,double c0,double c1){
        return new KAIYoloXDetectionObjective.Prediction(new KAIYoloXDetectionObjective.Anchor(cx,cy,8),
                new KAIYoloXDetectionObjective.Box(cx,cy,w,h),obj,new double[]{c0,c1});
    }
    private static KAIYoloXDetectionObjective.Truth gt(int cat,double cx,double cy,double w,double h){
        return new KAIYoloXDetectionObjective.Truth(cat,new KAIYoloXDetectionObjective.Box(cx,cy,w,h));
    }
    private static KAIYoloXDetectionObjective.Result test(KAIYoloXDetectionObjective.Prediction head){
        return KAIYoloXDetectionObjective.compute(List.of(head,p(70,60,16,16,-1,0,-2)),List.of(gt(1,24,24,18,24)),KAIYoloXDetectionObjective.Policy.defaults());
    }
    public static void main(String[] args){
        var base=p(24,24,20,20,0.3,-.5,1.2);
        var result=test(base);
        ok(result.positives()==1);ok(result.matches().get(0).prediction()==0);
        ok(result.matches().get(0).truth()==0);ok(result.matches().get(0).iou()>.5);
        ok(result.gradients().get(1).classLogits()[0]==0);ok(result.gradients().get(1).objectLogit()>0);
        ok(result.gradients().get(0).objectLogit()<0);ok(Double.isFinite(result.gradients().get(0).classLogits()[1]));
        ok(result.boxLoss()>0&&result.objectLoss()>0&&result.classLoss()>0);
        var eps=1e-4;
        close(result.gradients().get(0).objectLogit(),
            (test(p(24,24,20,20,.3+eps,-.5,1.2)).totalLoss()-test(p(24,24,20,20,.3-eps,-.5,1.2)).totalLoss())/(2*eps),1e-6);
        close(result.gradients().get(0).classLogits()[1],
            (test(p(24,24,20,20,.3,-.5,1.2+eps)).totalLoss()-test(p(24,24,20,20,.3,-.5,1.2-eps)).totalLoss())/(2*eps),1e-6);
        close(result.gradients().get(0).cx(),
            (test(p(24+eps,24,20,20,.3,-.5,1.2)).boxLoss()-test(p(24-eps,24,20,20,.3,-.5,1.2)).boxLoss())/(2*eps),1e-5);
        close(result.gradients().get(0).cy(),
            (test(p(24,24+eps,20,20,.3,-.5,1.2)).boxLoss()-test(p(24,24-eps,20,20,.3,-.5,1.2)).boxLoss())/(2*eps),1e-5);
        close(result.gradients().get(0).width(),
            (test(p(24,24,20+eps,20,.3,-.5,1.2)).boxLoss()-test(p(24,24,20-eps,20,.3,-.5,1.2)).boxLoss())/(2*eps),1e-5);
        close(result.gradients().get(0).height(),
            (test(p(24,24,20,20+eps,.3,-.5,1.2)).boxLoss()-test(p(24,24,20,20-eps,.3,-.5,1.2)).boxLoss())/(2*eps),1e-5);
        var negative=KAIYoloXDetectionObjective.compute(List.of(base),List.of(),KAIYoloXDetectionObjective.Policy.defaults());
        ok(negative.positives()==0&&negative.boxLoss()==0&&negative.classLoss()==0);
        ok(negative.gradients().get(0).objectLogit()>0);
        var two=KAIYoloXDetectionObjective.compute(List.of(p(24,24,20,20,1,-1,2),p(100,100,20,20,1,2,-1)),
            List.of(gt(1,24,24,18,24),gt(0,100,100,18,24)),KAIYoloXDetectionObjective.Policy.defaults());
        ok(two.positives()==2);ok(two.matches().get(0).truth()!=two.matches().get(1).truth());
        reject(()->test(p(24,24,0,20,0,-1,1)));
        reject(()->KAIYoloXDetectionObjective.compute(List.of(base),List.of(gt(2,24,24,18,24)),KAIYoloXDetectionObjective.Policy.defaults()));
        reject(()->KAIYoloXDetectionObjective.compute(List.of(base),List.of(gt(0,700,700,20,20)),KAIYoloXDetectionObjective.Policy.defaults()));
        reject(()->new KAIYoloXDetectionObjective.Policy(0,10,100,1,1,1));
        reject(()->new KAIYoloXDetectionObjective.Prediction(base.anchor(),base.box(),0,new double[]{Double.NaN}));
        var safe=base.classLogits();safe[0]=999;ok(base.classLogits()[0]==-.5);
        var grads=result.gradients().get(0).classLogits();grads[0]=999;ok(result.gradients().get(0).classLogits()[0]!=999);
        ok(KAIYoloXDetectionObjective.iou(base.box(),base.box())>.999);
        ok(KAIYoloXDetectionObjective.iou(base.box(),new KAIYoloXDetectionObjective.Box(500,500,20,20))==0);
        System.out.println("YOLOX_DETECTION_OBJECTIVE_PASS checks="+checks);
    }
}
