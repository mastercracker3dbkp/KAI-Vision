package cl.mc3d.kai.vision.learning;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class KAIYoloXProductiveGraphOptimizerSelfTest {
    private static int checks;
    private static void ok(boolean v){checks++;if(!v)throw new AssertionError("test #"+checks);}
    private static void rejects(Runnable r){boolean fail=false;try{r.run();}catch(IllegalArgumentException|IllegalStateException e){fail=true;}ok(fail);}
    static String sha(String v){return shaBytes(v.getBytes(StandardCharsets.UTF_8));}
    static String shaBytes(byte[] b){try{return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b));}catch(Exception e){throw new AssertionError(e);}}
    static KAIYoloXTrainableConvolution.Spec spec(int out){return new KAIYoloXTrainableConvolution.Spec(1,out,1,1,1,1,0,0,0,0,1,1,1);}
    static KAIYoloXProductiveGraphOptimizer.Session session(){return new KAIYoloXProductiveGraphOptimizer.Session(
        sha("onnx-baseline"),KAIYoloXProductiveRetentionGate.classMapDigest(Map.of(0,"vehicle",1,"bottle")),
        Map.of("p",new KAIYoloXProductiveGraphOptimizer.LayerSpec(spec(1),new float[]{0},new float[]{0})));}
    static KAIYoloXBackboneAutodiff.Backward backward(KAIYoloXProductiveGraphOptimizer.Session session,float grad){
        var tape=new KAIYoloXBackboneAutodiff.Tape("x",new KAIYoloXTrainableConvolution.Tensor(1,1,1,1,new float[]{1}));
        session.attach(tape,"p","x");
        return tape.backward("p",new KAIYoloXTrainableConvolution.Tensor(1,1,1,1,new float[]{grad}));
    }
    static KAIYoloXProductiveGraphOptimizer.Candidate improve(KAIYoloXProductiveGraphOptimizer.Session session){
        return session.propose(backward(session,-1),new KAIYoloXTrainableConvolution.Hyper(0.02,0.9,0.999,1e-8,0,1));
    }
    static KAIYoloXProductiveRetentionGate.Evaluation squared(){return (s,e)->{
        double w=s.layers().get("p").weight()[0];
        return (w-(e.classIndex()==0?0:1))*(w-(e.classIndex()==0?0:1));
    };}
    static java.util.List<KAIYoloXProductiveRetentionGate.Example> examples(
                      KAIYoloXProductiveRetentionGate.Partition split){
        return List.of(new KAIYoloXProductiveRetentionGate.Example("car-a",sha("im1"),"session-a",0,split,true),
          new KAIYoloXProductiveRetentionGate.Example("car-b",sha("im2"),"session-b",0,split,true),
          new KAIYoloXProductiveRetentionGate.Example("bottle-a",sha("im3"),"session-c",1,split,true),
          new KAIYoloXProductiveRetentionGate.Example("bottle-b",sha("im4"),"session-d",1,split,true));
    }
    static java.util.List<KAIYoloXProductiveRetentionGate.Example> training(){return List.of(
        new KAIYoloXProductiveRetentionGate.Example("traincar",sha("tr1"),"train-session1",0,KAIYoloXProductiveRetentionGate.Partition.TRAIN,true),
        new KAIYoloXProductiveRetentionGate.Example("trainbottle",sha("tr2"),"train-session2",1,KAIYoloXProductiveRetentionGate.Partition.TRAIN,true));
    }
    public static void main(String[] args){
        var s=session();var old=s.snapshot();ok(old.revision()==0);ok(old.layers().size()==1);
        var t=new KAIYoloXBackboneAutodiff.Tape("x",new KAIYoloXTrainableConvolution.Tensor(1,1,1,1,new float[]{1}));
        s.attach(t,"p","x");ok(t.value("p").data()[0]==0);
        var grad=t.backward("p",new KAIYoloXTrainableConvolution.Tensor(1,1,1,1,new float[]{-1}));
        ok(grad.convolutionGradients().containsKey("p"));
        var candidate=s.propose(grad,new KAIYoloXTrainableConvolution.Hyper(0.02,0.9,0.999,1e-8,0,1));
        ok(s.snapshot().digest().equals(old.digest()));ok(candidate.baseDigest().equals(old.digest()));
        ok(candidate.state().revision()==1);ok(candidate.state().layers().get("p").weight()[0]>0);
        ok(candidate.gradientNorm()>1);ok(candidate.appliedClip()<1);
        float[] hacked=candidate.state().layers().get("p").weight();hacked[0]=999;
        ok(candidate.state().layers().get("p").weight()[0]<1);
        rejects(()->s.attach(t,"unknown","x"));
        rejects(()->s.propose(new KAIYoloXBackboneAutodiff.Backward(Map.of(),Map.of()),KAIYoloXTrainableConvolution.Hyper.safeDefaults()));
        rejects(()->new KAIYoloXProductiveGraphOptimizer.Session("garbage",sha("map"),Map.of("p",new KAIYoloXProductiveGraphOptimizer.LayerSpec(spec(1),new float[]{0},new float[]{0}))));
        // Full staged optimizer for two chained convolutional layers, using actual head loss.
        var inner=new KAIYoloXProductiveGraphOptimizer.Session(sha("onnx-two"),
          KAIYoloXProductiveRetentionGate.classMapDigest(Map.of(0,"vehicle",1,"bottle")),
          Map.of("feat",new KAIYoloXProductiveGraphOptimizer.LayerSpec(spec(1),new float[]{1},new float[]{0}),
            "head",new KAIYoloXProductiveGraphOptimizer.LayerSpec(spec(7),new float[]{0,0,0,0,0,0,0},
              new float[]{.5f,.5f,-.693147f,-.693147f,2,2,-2})));
        var tape=new KAIYoloXBackboneAutodiff.Tape("image",new KAIYoloXTrainableConvolution.Tensor(1,1,1,1,new float[]{1}));
        inner.attach(tape,"feat","image");inner.attach(tape,"head","feat");
        var h=KAIYoloXHeadTrainingBridge.evaluate(tape,List.of(new KAIYoloXHeadTrainingBridge.Level("head",8)),
          List.of(new KAIYoloXDetectionObjective.Truth(0,new KAIYoloXDetectionObjective.Box(4,4,4,4))),
          KAIYoloXDetectionObjective.Policy.defaults());
        ok(Double.isFinite(h.loss().totalLoss()));ok(h.backward().convolutionGradients().size()==2);
        var c=inner.propose(h.backward(),KAIYoloXTrainableConvolution.Hyper.safeDefaults());
        ok(c.state().layers().get("head").bias().length==7);
        ok(c.state().layers().get("feat").weight()[0]!=1);
        ok(inner.snapshot().revision()==0);
        if(args.length>0){
            try{
                var onnx=java.nio.file.Path.of(args[0]);byte[] initial=java.nio.file.Files.readAllBytes(onnx);
                var bound=KAIYoloXProductiveGraphOptimizer.Session.fromOnnx(onnx,
                  KAIYoloXProductiveRetentionGate.classMapDigest(Map.of(0,"vehicle",1,"bottle")),List.of(0));
                ok(bound.snapshot().onnxSha256().equals(shaBytes(initial)));
                var small=new KAIYoloXTrainableConvolution.Tensor(1,1,2,2,new float[]{1,1,1,1});
                var tape2=bound.tapeFromOnnx(onnx,"input",small,"detector_output");
                ok(tape2.value("detector_output").data()[0]==10);
                var bg=tape2.backward("detector_output",new KAIYoloXTrainableConvolution.Tensor(1,1,1,1,new float[]{-1}));
                var p2=bound.propose(bg,KAIYoloXTrainableConvolution.Hyper.safeDefaults());
                ok(p2.state().layers().get("detector_output").weight()[0]!=1);
                ok(java.util.Arrays.equals(initial,java.nio.file.Files.readAllBytes(onnx)));
                java.nio.file.Files.write(onnx,new byte[]{0,1,2});
                boolean caught=false;
                try{bound.tapeFromOnnx(onnx,"input",small,"detector_output");}
                catch(java.io.IOException e){caught=true;}
                ok(caught);
                java.nio.file.Files.write(onnx,initial);
            }catch(java.io.IOException e){throw new AssertionError(e);}
        }
        System.out.println("KAIYoloXProductiveGraphOptimizer PASS checks="+checks);
    }
}
