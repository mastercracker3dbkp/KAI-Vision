package cl.mc3d.kai.vision.learning;

import java.awt.image.BufferedImage;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

/** Approved Marqo fixture, deliberately synthetic predictions: NEVER certification. */
public final class KAIYoloXRealImageEvaluationSelfTest {
    private static int checks;
    private static void ok(boolean b){checks++;if(!b)throw new AssertionError("real-image audit check "+checks);}
    private static long fingerprint(BufferedImage image){
        long v=0xcbf29ce484222325L;
        for(int y=0;y<image.getHeight();y++)for(int x=0;x<image.getWidth();x++){
            v^=image.getRGB(x,y);v*=0x100000001b3L;
        }return v;
    }
    public static void main(String[]args)throws Exception {
        Path bundle=Path.of(args[0]),baseline=Path.of(args[1]),candidate=Path.of(args[2]);
        var frozen=KAIYoloXFrozenDatasetReader.open(bundle.resolve("yolox"));
        Map<Long,List<KAIYoloXRealImageEvaluation.Detection>> answer=new HashMap<>();
        for(var s:frozen.forSplit(KAIYoloXFrozenDatasetReader.Split.VALIDATION)){
            BufferedImage img=ImageIO.read(s.image().toFile());List<KAIYoloXRealImageEvaluation.Detection> objects=new ArrayList<>();
            for(var l:s.labels())objects.add(new KAIYoloXRealImageEvaluation.Detection(l.classId(),0.95,
                (l.cx()-l.width()/2)*s.imageWidth(),(l.cy()-l.height()/2)*s.imageHeight(),
                l.width()*s.imageWidth(),l.height()*s.imageHeight()));
            answer.put(fingerprint(img),List.copyOf(objects));
        }
        ok(answer.size()==3);
        var factory=(KAIYoloXRealImageEvaluation.Factory)(file,classes)->{
            boolean improved=file.equals(candidate);
            return new KAIYoloXRealImageEvaluation.Session(){
                public KAIYoloXRealImageEvaluation.Inference detect(BufferedImage image){
                    List<KAIYoloXRealImageEvaluation.Detection> objects=answer.get(fingerprint(image));
                    if(objects==null)throw new IllegalArgumentException("Unexpected holdout image");
                    return new KAIYoloXRealImageEvaluation.Inference(improved?objects:List.of(),improved?4:3);
                }
                public void close(){}
            };
        };
        var report=KAIYoloXRealImageEvaluation.evaluate(bundle,baseline,candidate,factory,
                KAIYoloXRealImageEvaluation.Origin.SYNTHETIC_TEST_ONLY);
        ok(report.baselineValidation().images()==3);
        ok(report.candidateValidation().images()==3);
        ok(report.baselineValidation().map50()==0);
        ok(Math.abs(report.candidateValidation().map50()-1)<1e-6);
        ok(report.candidateValidation().p95Ms()==4);
        ok(report.baselineValidation().p50Ms()==3);
        ok(report.candidateTest().images()==0);
        ok(!report.hasIndependentTest());
        ok(report.blockers().contains("MISSING_INDEPENDENT_REAL_TEST_SET"));
        ok(report.blockers().contains("MOCK_INFERENCE_NOT_ELIGIBLE_FOR_CERTIFICATION"));
        ok(report.blockers().contains("EXACT_ORIGINAL_AND_CANDIDATE_CLASS_CHANNEL_MAPPING_NOT_CERTIFIED"));
        for(var metric:report.candidateValidation().perClass().values()){
            ok(metric.truePositive()==metric.groundTruth());
            ok(metric.falseNegative()==0);ok(metric.falsePositive()==0);
        }
        var all=new HashSet<>(report.candidateValidation().perClass().keySet());
        ok(all.size()==frozen.classes().classes().size());
        boolean reject=false;
        try{KAIYoloXRealImageEvaluation.evaluate(bundle,baseline,baseline,factory,
            KAIYoloXRealImageEvaluation.Origin.SYNTHETIC_TEST_ONLY);}catch(java.io.IOException ex){reject=true;}
        ok(reject);
        var gate=KAIYoloXProductionReleaseGate.review(report,Set.of(0),Set.of(1),
            KAIYoloXProductionReleaseGate.Limits.conservative());
        ok(!gate.deploymentAuthorized());ok(gate.state()==KAIYoloXProductionReleaseGate.State.BLOCKED);
        System.out.println("KAI-YOLOX-REAL-HOLDOUT-EVALUATOR RESULT=PASS checks="+checks);
    }
}
