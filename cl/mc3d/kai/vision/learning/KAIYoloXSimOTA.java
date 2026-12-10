package cl.mc3d.kai.vision.learning;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;

/**
 * YOLOX SimOTA assignment on DETACHED decoded predictions: center/box priors,
 * pairwise classification and IoU costs, dynamic K by top IoU, conflict resolution.
 * Does not itself make any layer of the product ONNX trainable.
 */
public final class KAIYoloXSimOTA {
    private KAIYoloXSimOTA() {}
    private static final double EPS=1e-9;
    private record Candidate(int prediction,int truth,double iou,double cost) {}
    public record Outcome(List<KAIYoloXDetectionObjective.Match> matches,int[] dynamicK,
                          int candidates,int conflicts,int repairs) {
        public Outcome {matches=List.copyOf(matches);dynamicK=dynamicK.clone();}
        @Override public int[] dynamicK(){return dynamicK.clone();}
    }
    public static Outcome assign(List<KAIYoloXDetectionObjective.Prediction> predictions,
                                 List<KAIYoloXDetectionObjective.Truth> truths,
                                 KAIYoloXDetectionObjective.Policy policy) {
        Objects.requireNonNull(predictions);Objects.requireNonNull(truths);Objects.requireNonNull(policy);
        int n=predictions.size(),m=truths.size();
        if(n<1||n>16384||m>128||(long)n*Math.max(1,m)>policy.maxPairs())
            throw new IllegalArgumentException("SimOTA unsafe dimensions");
        if(predictions.get(0)==null)throw new IllegalArgumentException("Null prediction");
        int classes=predictions.get(0).classLogits().length;
        for(var p:predictions)if(p==null||p.classLogits().length!=classes)
            throw new IllegalArgumentException("Class channel mismatch");
        for(var t:truths)if(t==null||t.category()>=classes)
            throw new IllegalArgumentException("Truth class mismatch");
        if(m==0)return new Outcome(List.of(),new int[0],0,0,0);
        if(n<m)throw new IllegalArgumentException("Fewer predictions than objects");
        @SuppressWarnings("unchecked") List<Candidate>[] options=new List[m];
        int[] dynamicK=new int[m];int totalCandidates=0;
        for(int j=0;j<m;j++){
            var gt=truths.get(j);List<Candidate> candidates=new ArrayList<>();
            for(int i=0;i<n;i++){
                var p=predictions.get(i);var a=p.anchor();
                boolean box=a.cx()>=gt.box().left()&&a.cx()<=gt.box().right()&&
                        a.cy()>=gt.box().top()&&a.cy()<=gt.box().bottom();
                double radius=policy.centerRadius()*a.stride();
                boolean center=Math.abs(a.cx()-gt.box().cx())<=radius &&
                        Math.abs(a.cy()-gt.box().cy())<=radius;
                if(!box&&!center)continue;
                double iou=KAIYoloXDetectionObjective.iou(p.box(),gt.box());
                double[] logits=p.classLogits();
                // YOLOX cost: BCE(onehot, sqrt(Pclass * Pobject)) + 3 * -log(IoU).
                double cost=3*(-Math.log(Math.max(EPS,iou)));
                double obj=sigmoid(p.objectLogit());
                for(int cls=0;cls<classes;cls++){
                    double probability=Math.sqrt(Math.max(EPS,obj*sigmoid(logits[cls])));
                    probability=Math.max(EPS,Math.min(1-EPS,probability));
                    cost+=(cls==gt.category()?-Math.log(probability):-Math.log1p(-probability));
                }
                if(!(box&&center))cost+=100000;
                if(!Double.isFinite(cost))throw new IllegalArgumentException("Nonfinite SimOTA cost");
                candidates.add(new Candidate(i,j,iou,cost));
            }
            if(candidates.isEmpty())throw new IllegalArgumentException("No candidates for object "+j);
            totalCandidates+=candidates.size();
            candidates.sort(Comparator.comparingDouble(Candidate::iou).reversed()
                    .thenComparingInt(Candidate::prediction));
            double iouSum=0;
            for(int k=0;k<Math.min(policy.topIou(),candidates.size());k++)iouSum+=candidates.get(k).iou();
            int k=Math.max(1,Math.min(candidates.size(),(int)iouSum));
            dynamicK[j]=k;
            candidates.sort(Comparator.comparingDouble(Candidate::cost)
                    .thenComparingInt(Candidate::prediction));
            options[j]=candidates;
        }
        Candidate[] chosen=new Candidate[n];int conflicts=0;
        for(int j=0;j<m;j++)for(int k=0;k<dynamicK[j];k++){
            Candidate c=options[j].get(k), prior=chosen[c.prediction()];
            if(prior!=null)conflicts++;
            if(prior==null||c.cost()<prior.cost() ||
                    (c.cost()==prior.cost() && c.truth()<prior.truth()))chosen[c.prediction()]=c;
        }
        int[] hits=new int[m];for(Candidate c:chosen)if(c!=null)hits[c.truth()]++;
        // Standard SimOTA can leave a GT with zero matches after collision. For
        // fail-safe training, repair by a FREE candidate first, or steal only
        // from a GT that retains at least one match. Otherwise refuse training.
        int repairs=0;
        for(int j=0;j<m;j++)if(hits[j]==0){
            Candidate selected=null;
            for(Candidate c:options[j])if(chosen[c.prediction()]==null){selected=c;break;}
            if(selected==null)for(Candidate c:options[j]){
                Candidate previous=chosen[c.prediction()];
                if(previous!=null&&hits[previous.truth()]>1){selected=c;break;}
            }
            if(selected==null)throw new IllegalArgumentException("Object "+j+" has no unique SimOTA match");
            Candidate prev=chosen[selected.prediction()];
            if(prev!=null)hits[prev.truth()]--;
            chosen[selected.prediction()]=selected;hits[j]++;repairs++;
        }
        List<KAIYoloXDetectionObjective.Match> matches=new ArrayList<>();
        for(Candidate c:chosen)if(c!=null)matches.add(new KAIYoloXDetectionObjective.Match(
                c.prediction(),c.truth(),c.iou(),c.cost()));
        return new Outcome(matches,dynamicK,totalCandidates,conflicts,repairs);
    }
    private static double sigmoid(double x){return x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));}
}
