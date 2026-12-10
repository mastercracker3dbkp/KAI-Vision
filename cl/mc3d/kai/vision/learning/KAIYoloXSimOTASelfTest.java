package cl.mc3d.kai.vision.learning;
import java.util.ArrayList;
import java.util.List;
public final class KAIYoloXSimOTASelfTest {
    private static int checks;
    private static void ok(boolean b){if(!b)throw new AssertionError("SimOTA check "+(checks+1));checks++;}
    private static void reject(Runnable r){try{r.run();throw new AssertionError("Unsafe matching accepted");}catch(IllegalArgumentException ex){checks++;}}
    private static KAIYoloXDetectionObjective.Prediction pred(double x,double y,double size,int type){
        return new KAIYoloXDetectionObjective.Prediction(
            new KAIYoloXDetectionObjective.Anchor(x,y,8),
            new KAIYoloXDetectionObjective.Box(x,y,size,size),1,
            new double[]{type==0?3:-2,type==1?3:-2});
    }
    private static KAIYoloXDetectionObjective.Truth truth(int type,double x,double y){
        return new KAIYoloXDetectionObjective.Truth(type,new KAIYoloXDetectionObjective.Box(x,y,16,16));
    }
    public static void main(String[] args){
        var policy=KAIYoloXDetectionObjective.Policy.defaults();
        var a=pred(20,20,16,0);var b=pred(80,80,16,1);var far=pred(300,300,16,0);
        var truths=List.of(truth(0,20,20),truth(1,80,80));
        var predictions=List.of(a,b,far);
        var matches=KAIYoloXSimOTA.assign(predictions,truths,policy);
        ok(matches.matches().size()==2);ok(matches.matches().get(0).prediction()==0);
        ok(matches.matches().get(1).truth()==1);ok(matches.candidates()==2);
        ok(matches.dynamicK().length==2);ok(matches.dynamicK()[0]==1);
        var loss=KAIYoloXDetectionObjective.computeWithMatches(predictions,truths,policy,matches.matches());
        ok(loss.positives()==2);ok(loss.totalLoss()>0);
        ok(loss.gradients().get(2).objectLogit()>0);
        ok(loss.gradients().get(2).classLogits()[0]==0);
        var empty=KAIYoloXSimOTA.assign(predictions,List.of(),policy);
        ok(empty.matches().isEmpty());
        ok(KAIYoloXDetectionObjective.computeWithMatches(predictions,List.of(),policy,empty.matches()).positives()==0);
        // Deterministic conflict: two truths compete for a shared candidate.
        var overlapping=List.of(truth(0,20,20),truth(1,24,20));
        var opts=List.of(pred(20,20,16,0),pred(24,20,16,1),pred(40,20,16,1));
        var resolved=KAIYoloXSimOTA.assign(opts,overlapping,policy);
        ok(resolved.matches().size()>=2);
        ok(resolved.matches().stream().map(m->m.prediction()).distinct().count()==resolved.matches().size());
        ok(resolved.matches().stream().map(m->m.truth()).distinct().count()==2);
        var stable=KAIYoloXSimOTA.assign(opts,overlapping,policy);
        ok(stable.matches().equals(resolved.matches()));
        reject(()->KAIYoloXSimOTA.assign(List.of(a),truths,policy));
        reject(()->KAIYoloXSimOTA.assign(List.of(far),List.of(truth(0,20,20)),policy));
        reject(()->KAIYoloXDetectionObjective.computeWithMatches(predictions,truths,policy,
            List.of(new KAIYoloXDetectionObjective.Match(0,0,.7,1),new KAIYoloXDetectionObjective.Match(0,1,.7,1))));
        reject(()->KAIYoloXDetectionObjective.computeWithMatches(predictions,truths,policy,List.of()));
        reject(()->KAIYoloXDetectionObjective.computeWithMatches(predictions,List.of(),policy,matches.matches()));
        // Mismatch in prediction class-channel shapes is always rejected.
        reject(()->KAIYoloXSimOTA.assign(List.of(a,new KAIYoloXDetectionObjective.Prediction(
            a.anchor(),a.box(),1,new double[]{1})),List.of(truth(0,20,20)),policy));
        var bounded=new KAIYoloXDetectionObjective.Policy(2.5,10,2,5,1,1);
        reject(()->KAIYoloXSimOTA.assign(predictions,truths,bounded));
        // Probe increased dynamic K using identical high-IoU objects at distinct anchors.
        List<KAIYoloXDetectionObjective.Prediction> many=new ArrayList<>();
        for(int i=0;i<5;i++)many.add(pred(20+(i-2)*.3,20,16,0));
        var k=KAIYoloXSimOTA.assign(many,List.of(truth(0,20,20)),policy);
        ok(k.dynamicK()[0]>=3);ok(k.matches().size()==k.dynamicK()[0]);
        int[] cloned=k.dynamicK();cloned[0]=-5;ok(k.dynamicK()[0]>0);
        System.out.println("YOLOX_SIMOTA_PASS checks="+checks);
    }
}
