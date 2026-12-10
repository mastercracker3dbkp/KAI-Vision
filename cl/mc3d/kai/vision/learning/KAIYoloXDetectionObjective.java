package cl.mc3d.kai.vision.learning;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;

/**
 * Productive YOLOX foundation, iteration 6: deterministic dynamic-k *candidate*
 * assignment and differentiable IoU/BCE detection objective for decoded boxes.
 *
 * The predictions here are DECODED xywh pixels and RAW objectness/class logits.
 * Caller must separately implement the YOLOX head decode chain-rule and training
 * graph integration. This is not a production YOLOX-S model trainer or exporter.
 */
public final class KAIYoloXDetectionObjective {
    private KAIYoloXDetectionObjective() {}
    private static final double EPS=1e-9;
    public record Box(double cx,double cy,double width,double height){
        public Box {
            for(double v:new double[]{cx,cy,width,height})if(!Double.isFinite(v)||Math.abs(v)>1e7)
                throw new IllegalArgumentException("Box coordinates must be finite and bounded");
            if(width<=0||height<=0)throw new IllegalArgumentException("Box width/height must be positive");
        }
        public double left(){return cx-width/2;}
        public double right(){return cx+width/2;}
        public double top(){return cy-height/2;}
        public double bottom(){return cy+height/2;}
        public double area(){return width*height;}
    }
    public record Truth(int category,Box box){public Truth {Objects.requireNonNull(box);if(category<0)throw new IllegalArgumentException("Negative class index");}}
    public record Anchor(double cx,double cy,double stride){
        public Anchor {
            if(!Double.isFinite(cx)||!Double.isFinite(cy)||Math.abs(cx)>1e7||Math.abs(cy)>1e7||!Double.isFinite(stride)||stride<=0||stride>2048)
                throw new IllegalArgumentException("Invalid grid anchor");
        }
    }
    public record Prediction(Anchor anchor,Box box,double objectLogit,double[] classLogits){
        public Prediction {
            Objects.requireNonNull(anchor);Objects.requireNonNull(box);
            if(!Double.isFinite(objectLogit)||classLogits==null||classLogits.length<1||classLogits.length>1024)
                throw new IllegalArgumentException("Invalid prediction logits");
            classLogits=classLogits.clone();for(double x:classLogits)if(!Double.isFinite(x))throw new IllegalArgumentException("Nonfinite logit");
        }
        @Override public double[] classLogits(){return classLogits.clone();}
    }
    public record Policy(double centerRadius,int topIou,int maxPairs,double boxWeight,double classWeight,double objectWeight){
        public Policy {
            if(!Double.isFinite(centerRadius)||centerRadius<=0||centerRadius>10||topIou<1||topIou>20||maxPairs<1||maxPairs>1_000_000)
                throw new IllegalArgumentException("Unsafe matching limits");
            for(double weight:new double[]{boxWeight,classWeight,objectWeight})if(!Double.isFinite(weight)||weight<=0||weight>100)
                throw new IllegalArgumentException("Unsafe loss weights");
        }
        public static Policy defaults(){return new Policy(2.5,10,200_000,5,1,1);}
    }
    public record Match(int prediction,int truth,double iou,double cost){}
    public record Gradient(double cx,double cy,double width,double height,double objectLogit,double[] classLogits){
        public Gradient {classLogits=classLogits.clone();}
        @Override public double[] classLogits(){return classLogits.clone();}
    }
    public record Result(double boxLoss,double classLoss,double objectLoss,double totalLoss,
                         List<Match> matches,List<Gradient> gradients){
        public Result {matches=List.copyOf(matches);gradients=List.copyOf(gradients);}
        public int positives(){return matches.size();}
    }
    // IoU-quality classification labels are detached (as in the YOLOX training
    // target). Their dependence on the decoded box is NOT differentiated;
    // only the IoU regression term contributes to xywh gradients.
    private record Candidate(int prediction,int truth,double iou,double cost){}
    public static Result compute(List<Prediction> predictions,List<Truth> truths,Policy policy){
        Objects.requireNonNull(predictions);Objects.requireNonNull(truths);Objects.requireNonNull(policy);
        if(predictions.isEmpty()||predictions.size()>16384||truths.size()>128||(long)predictions.size()*Math.max(1,truths.size())>policy.maxPairs())
            throw new IllegalArgumentException("Unbounded/empty detection batch");
        int classes=predictions.get(0).classLogits.length;
        for(Prediction p:predictions)if(p==null||p.classLogits.length!=classes)throw new IllegalArgumentException("Class-channel mismatch");
        for(Truth gt:truths)if(gt==null||gt.category>=classes)throw new IllegalArgumentException("Truth class not in model class map");
        return computeWithMatches(predictions,truths,policy,assign(predictions,truths,policy));
    }
    /** Loss with externally supplied detached matching, e.g. true SimOTA.
     * Every truth must retain at least one unique prediction. */
    public static Result computeWithMatches(List<Prediction> predictions,List<Truth> truths,
                                             Policy policy,List<Match> matches){
        Objects.requireNonNull(predictions);Objects.requireNonNull(truths);
        Objects.requireNonNull(policy);Objects.requireNonNull(matches);
        if(predictions.isEmpty()||predictions.size()>16384||truths.size()>128||
                (long)predictions.size()*Math.max(1,truths.size())>policy.maxPairs())
            throw new IllegalArgumentException("Unbounded/empty detection batch");
        int classes=predictions.get(0).classLogits.length;
        for(Prediction p:predictions)if(p==null||p.classLogits.length!=classes)
            throw new IllegalArgumentException("Class-channel mismatch");
        for(Truth gt:truths)if(gt==null||gt.category>=classes)
            throw new IllegalArgumentException("Invalid truth class");
        boolean[] assigned=new boolean[predictions.size()];
        int[] truthHits=new int[truths.size()];
        for(Match match:matches){
            if(match==null||match.prediction()<0||match.prediction()>=predictions.size()||
                    match.truth()<0||match.truth()>=truths.size()||
                    assigned[match.prediction()]||!Double.isFinite(match.iou())||
                    match.iou()<0||match.iou()>1||!Double.isFinite(match.cost()))
                throw new IllegalArgumentException("Invalid/conflicting external matching");
            if(Math.abs(match.iou()-iou(predictions.get(match.prediction()).box(),
                    truths.get(match.truth()).box()))>1e-6)
                throw new IllegalArgumentException("Match quality inconsistent with decoded boxes");
            assigned[match.prediction()]=true;truthHits[match.truth()]++;
        }
        for(int hits:truthHits)if(hits==0)throw new IllegalArgumentException("Unmatched truth");
        if(truths.isEmpty()&&!matches.isEmpty())throw new IllegalArgumentException("Matches without truths");
        int n=Math.max(1,matches.size());
        int[] truthFor=new int[predictions.size()];Arrays.fill(truthFor,-1);
        for(Match match:matches)truthFor[match.prediction]=match.truth;
        double[] quality=new double[predictions.size()];for(Match m:matches)quality[m.prediction]=m.iou;
        List<Gradient> grads=new ArrayList<>(predictions.size());
        double boxLoss=0,clsLoss=0,objLoss=0;
        for(int i=0;i<predictions.size();i++){
            Prediction p=predictions.get(i);int gtidx=truthFor[i];boolean positive=gtidx>=0;
            double target=positive?1:0;
            objLoss+=policy.objectWeight()*bce(p.objectLogit,target)/n;
            double objectGrad=policy.objectWeight()*(sigmoid(p.objectLogit)-target)/n;
            double[] classesGrad=new double[classes];double dx=0,dy=0,dw=0,dh=0;
            if(positive){
                Truth gt=truths.get(gtidx);
                for(int c=0;c<classes;c++){
                    double y=c==gt.category?quality[i]:0;
                    clsLoss+=policy.classWeight()*bce(p.classLogits[c],y)/n;
                    classesGrad[c]=policy.classWeight()*(sigmoid(p.classLogits[c])-y)/n;
                }
                IoUWithGradient g=iouGradient(p.box,gt.box);
                boxLoss+=policy.boxWeight()*(1-g.iou)/n;
                dx=policy.boxWeight()*g.cx/n;dy=policy.boxWeight()*g.cy/n;
                dw=policy.boxWeight()*g.w/n;dh=policy.boxWeight()*g.h/n;
            }
            grads.add(new Gradient(dx,dy,dw,dh,objectGrad,classesGrad));
        }
        double total=boxLoss+clsLoss+objLoss;
        if(!Double.isFinite(total))throw new IllegalArgumentException("Nonfinite YOLOX objective");
        return new Result(boxLoss,clsLoss,objLoss,total,matches,grads);
    }
    /** Center-prior restricted dynamic-K matching; conflicts resolved by minimal cost. */
    public static List<Match> assign(List<Prediction> predictions,List<Truth> truths,Policy policy){
        Objects.requireNonNull(predictions);Objects.requireNonNull(truths);Objects.requireNonNull(policy);
        if(truths.isEmpty())return List.of();
        int n=predictions.size(),m=truths.size();
        if(n<1||n>16384||m>128||(long)n*m>policy.maxPairs())throw new IllegalArgumentException("Unsafe candidate dimensions");
        List<List<Candidate>> byTruth=new ArrayList<>();
        for(int j=0;j<m;j++){
            Truth gt=truths.get(j);if(gt.category<0)throw new IllegalArgumentException("Negative category");
            List<Candidate> candidates=new ArrayList<>();
            for(int i=0;i<n;i++){
                Prediction p=predictions.get(i);
                if(p.classLogits.length<=gt.category)throw new IllegalArgumentException("Class-channel mismatch");
                boolean inBox=p.anchor.cx>=gt.box.left()&&p.anchor.cx<=gt.box.right()&&
                        p.anchor.cy>=gt.box.top()&&p.anchor.cy<=gt.box.bottom();
                double reach=policy.centerRadius()*p.anchor.stride;
                boolean inCenter=Math.abs(p.anchor.cx-gt.box.cx)<=reach&&Math.abs(p.anchor.cy-gt.box.cy)<=reach;
                if(!inBox&&!inCenter)continue;
                double iou=iou(p.box,gt.box);
                double probability=Math.sqrt(sigmoid(p.objectLogit)*sigmoid(p.classLogits[gt.category]));
                double cost=-Math.log(Math.max(EPS,probability))+3*(-Math.log(Math.max(EPS,iou)))+
                        (inBox&&inCenter?0:1000);
                candidates.add(new Candidate(i,j,iou,cost));
            }
            if(candidates.isEmpty())throw new IllegalArgumentException("No center-prior candidates for GT index "+j);
            List<Candidate> ranked=new ArrayList<>(candidates);
            ranked.sort(Comparator.comparingDouble(Candidate::iou).reversed().thenComparingInt(Candidate::prediction));
            double sum=0;for(int k=0;k<Math.min(policy.topIou(),ranked.size());k++)sum+=ranked.get(k).iou;
            int dynamic=Math.max(1,Math.min(candidates.size(),(int)sum));
            candidates.sort(Comparator.comparingDouble(Candidate::cost).thenComparingInt(Candidate::prediction));
            byTruth.add(List.copyOf(candidates.subList(0,dynamic)));
        }
        Candidate[] selected=new Candidate[n];
        for(List<Candidate> group:byTruth)for(Candidate candidate:group){
            Candidate old=selected[candidate.prediction];
            if(old==null||candidate.cost<old.cost||(candidate.cost==old.cost&&candidate.truth<old.truth))
                selected[candidate.prediction]=candidate;
        }
        int[] supported=new int[m];List<Match> result=new ArrayList<>();
        for(int i=0;i<n;i++)if(selected[i]!=null){Candidate c=selected[i];result.add(new Match(c.prediction,c.truth,c.iou,c.cost));supported[c.truth]++;}
        for(int j=0;j<m;j++)if(supported[j]==0)throw new IllegalArgumentException("GT "+j+" lost all matches; cannot train safely");
        return List.copyOf(result);
    }
    private static double sigmoid(double z){return z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));}
    private static double bce(double z,double y){return Math.max(z,0)-z*y+Math.log1p(Math.exp(-Math.abs(z)));}
    public static double iou(Box p,Box t){double w=Math.max(0,Math.min(p.right(),t.right())-Math.max(p.left(),t.left()));
        double h=Math.max(0,Math.min(p.bottom(),t.bottom())-Math.max(p.top(),t.top()));
        double intersection=w*h;return intersection/(p.area()+t.area()-intersection+EPS);}
    private record IoUWithGradient(double iou,double cx,double cy,double w,double h){}
    private static IoUWithGradient iouGradient(Box p,Box t){
        double iw=Math.min(p.right(),t.right())-Math.max(p.left(),t.left());
        double ih=Math.min(p.bottom(),t.bottom())-Math.max(p.top(),t.top());
        if(iw<=0||ih<=0)return new IoUWithGradient(0,0,0,0,0);
        double I=iw*ih,A=p.area(),U=A+t.area()-I+EPS;
        double dIl=(p.left()>t.left()?-ih:0),dIr=(p.right()<t.right()?ih:0);
        double dIt=(p.top()>t.top()?-iw:0),dIb=(p.bottom()<t.bottom()?iw:0);
        double dl=-(dIl*(A+t.area())-I*(-p.height()))/(U*U);
        double dr=-(dIr*(A+t.area())-I*(p.height()))/(U*U);
        double dt=-(dIt*(A+t.area())-I*(-p.width()))/(U*U);
        double db=-(dIb*(A+t.area())-I*(p.width()))/(U*U);
        return new IoUWithGradient(I/U,dl+dr,dt+db,(dr-dl)*.5,(db-dt)*.5);
    }
}
