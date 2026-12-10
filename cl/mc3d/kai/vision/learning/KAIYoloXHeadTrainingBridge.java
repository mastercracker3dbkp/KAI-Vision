package cl.mc3d.kai.vision.learning;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Iteration 8: YOLOX decoded box/object/class objective -> raw NCHW head logits
 * -> an existing trainable Java ONNX subgraph tape. Multi-scale gradients are
 * accumulated in one reverse pass. Only heads explicitly supplied in RAW
 * (tx,ty,tw,th,obj,classes...) layout are accepted. Does not patch ONNX models.
 */
public final class KAIYoloXHeadTrainingBridge {
    private KAIYoloXHeadTrainingBridge() {}
    public record Level(String tensorName,int stride){
        public Level {
            if(tensorName==null||tensorName.isBlank()||stride<1||stride>128)
                throw new IllegalArgumentException("Invalid head level");
        }
    }
    public record TrainingPass(KAIYoloXDetectionObjective.Result loss,
                               KAIYoloXSimOTA.Outcome assignment,
                               Map<String,KAIYoloXTrainableConvolution.Tensor> headGradients,
                               KAIYoloXBackboneAutodiff.Backward backward){
        public TrainingPass {headGradients=Map.copyOf(headGradients);}
    }
    private record Layout(Level level,KAIYoloXTrainableConvolution.Tensor tensor,int first,int count){}
    public static TrainingPass evaluate(KAIYoloXBackboneAutodiff.Tape tape,List<Level> levels,
                        List<KAIYoloXDetectionObjective.Truth> truths,
                        KAIYoloXDetectionObjective.Policy policy){
        Objects.requireNonNull(tape);Objects.requireNonNull(levels);
        Objects.requireNonNull(truths);Objects.requireNonNull(policy);
        if(levels.isEmpty()||levels.size()>4)throw new IllegalArgumentException("Expected 1-4 head feature scales");
        List<KAIYoloXDetectionObjective.Prediction> decoded=new ArrayList<>();
        List<Layout> layout=new ArrayList<>();
        int classes=-1;int inputWidth=-1,inputHeight=-1;
        java.util.HashSet<String> names=new java.util.HashSet<>();
        for(Level level:levels){
            if(!names.add(level.tensorName()))throw new IllegalArgumentException("Repeated head output name");
            var tensor=tape.value(level.tensorName());
            if(tensor.n()!=1||tensor.c()<6||tensor.c()>1029||tensor.h()>1024||tensor.w()>1024)
                throw new IllegalArgumentException("Only single-image RAW YOLOX NCHW heads supported");
            if(classes<0)classes=tensor.c()-5;
            else if(tensor.c()-5!=classes)throw new IllegalArgumentException("Mismatch of head class channels");
            int ih=tensor.h()*level.stride(),iw=tensor.w()*level.stride();
            if(inputHeight<0){inputHeight=ih;inputWidth=iw;}
            else if(inputHeight!=ih||inputWidth!=iw)
                throw new IllegalArgumentException("Head feature scales disagree on input geometry");
            int count=Math.multiplyExact(tensor.h(),tensor.w());
            if(decoded.size()+count>16384)throw new IllegalArgumentException("Too many raw head predictions");
            layout.add(new Layout(level,tensor,decoded.size(),count));
            float[] raw=tensor.data();
            for(int y=0;y<tensor.h();y++)for(int x=0;x<tensor.w();x++){
                int pos=y*tensor.w()+x;
                double tx=raw[pos],ty=raw[count+pos],tw=raw[2*count+pos],th=raw[3*count+pos];
                if(Math.abs(tx)>2048||Math.abs(ty)>2048||Math.abs(tw)>12||Math.abs(th)>12)
                    throw new IllegalArgumentException("Unsafe YOLOX raw box logits");
                double cx=(x+tx)*level.stride(),cy=(y+ty)*level.stride();
                double width=Math.exp(tw)*level.stride(),height=Math.exp(th)*level.stride();
                double[] logits=new double[classes];
                for(int c=0;c<classes;c++)logits[c]=raw[(5+c)*count+pos];
                decoded.add(new KAIYoloXDetectionObjective.Prediction(
                    new KAIYoloXDetectionObjective.Anchor((x+.5)*level.stride(),
                                                        (y+.5)*level.stride(),level.stride()),
                    new KAIYoloXDetectionObjective.Box(cx,cy,width,height),raw[4*count+pos],logits));
            }
        }
        // Detached matching (not differentiable); labels must be valid for the
        // available image geometry and class map. No fabricated unseen labels.
        for(var gt:truths){
            if(gt==null||gt.category()>=classes||gt.box().left()<0||gt.box().top()<0||
               gt.box().right()>inputWidth||gt.box().bottom()>inputHeight)
                throw new IllegalArgumentException("Object outside head image / class map");
        }
        var assignment=KAIYoloXSimOTA.assign(decoded,truths,policy);
        var objective=KAIYoloXDetectionObjective.computeWithMatches(decoded,truths,policy,assignment.matches());
        Map<String,KAIYoloXTrainableConvolution.Tensor> seeds=new LinkedHashMap<>();
        for(Layout l:layout){
            var tensor=l.tensor();int count=l.count();float[] dy=new float[tensor.data().length];
            for(int i=0;i<count;i++){
                var gradient=objective.gradients().get(l.first()+i);
                var prediction=decoded.get(l.first()+i);
                double[] g={gradient.cx()*l.level().stride(),gradient.cy()*l.level().stride(),
                    gradient.width()*prediction.box().width(),gradient.height()*prediction.box().height(),
                    gradient.objectLogit()};
                for(int c=0;c<5;c++)dy[c*count+i]=checkedFloat(g[c]);
                for(int c=0;c<classes;c++)dy[(5+c)*count+i]=checkedFloat(gradient.classLogits()[c]);
            }
            seeds.put(l.level().tensorName(),new KAIYoloXTrainableConvolution.Tensor(
                    tensor.n(),tensor.c(),tensor.h(),tensor.w(),dy));
        }
        return new TrainingPass(objective,assignment,seeds,tape.backward(seeds));
    }
    private static float checkedFloat(double v){
        if(!Double.isFinite(v)||Math.abs(v)>Float.MAX_VALUE)
            throw new IllegalArgumentException("Nonfinite head gradient");
        return (float)v;
    }
}
