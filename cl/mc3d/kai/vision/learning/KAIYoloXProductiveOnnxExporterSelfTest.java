package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.face.KAIOnnxLite;
import java.nio.file.*;
import java.util.*;
import java.security.MessageDigest;
import java.nio.charset.StandardCharsets;

/** Small binary ONNX fixture supplied by the test harness. */
public final class KAIYoloXProductiveOnnxExporterSelfTest {
    private static int checks;
    static void ok(boolean v){checks++;if(!v)throw new AssertionError("export test #"+checks);}
    static void fail(Throwing r){boolean caught=false;try{r.run();}catch(Exception e){caught=true;}ok(caught);}
    @FunctionalInterface interface Throwing {void run() throws Exception;}
    static String sha(String s){try{return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(s.getBytes(StandardCharsets.UTF_8)));}catch(Exception e){throw new AssertionError(e);}}
    public static void main(String[] args) throws Exception {
        if(args.length!=2)throw new IllegalArgumentException("input ONNX and output directory");
        Path original=Path.of(args[0]),folder=Path.of(args[1]);Files.createDirectories(folder);
        byte[] initial=Files.readAllBytes(original);
        Map<Integer,String> cats=Map.of(0,"vehicle",1,"bottle");
        var session=KAIYoloXProductiveGraphOptimizer.Session.fromOnnx(original,
            KAIYoloXProductiveRetentionGate.classMapDigest(cats),List.of(0));
        var before=session.snapshot();
        ok(before.layers().size()==1);ok(before.layers().containsKey("detector_output"));
        var x=new KAIYoloXTrainableConvolution.Tensor(1,3,2,2,new float[]{1,2,3,4,4,3,2,1,1,1,1,1});
        var tape=session.tapeFromOnnx(original,"input",x,"detector_output");
        var back=tape.backward("detector_output",new KAIYoloXTrainableConvolution.Tensor(1,1,2,2,new float[]{1,1,1,1}));
        var candidate=session.propose(back,new KAIYoloXTrainableConvolution.Hyper(0.1,0.9,0.999,1e-8,0,10));
        ok(candidate.state().revision()==1);ok(!before.digest().equals(candidate.state().digest()));
        var train=List.of(new KAIYoloXProductiveRetentionGate.Example("t1",sha("t1"),"t1g",0,KAIYoloXProductiveRetentionGate.Partition.TRAIN,true),
            new KAIYoloXProductiveRetentionGate.Example("t2",sha("t2"),"t2g",1,KAIYoloXProductiveRetentionGate.Partition.TRAIN,true));
        var validation=new ArrayList<KAIYoloXProductiveRetentionGate.Example>();
        for(int cl=0;cl<2;cl++)for(int i=0;i<2;i++){
            String id="val-"+cl+"-"+i;
            validation.add(new KAIYoloXProductiveRetentionGate.Example(id,sha(id),id,cl,KAIYoloXProductiveRetentionGate.Partition.VALIDATION,true));
        }
        var verdict=KAIYoloXProductiveRetentionGate.evaluate(before,candidate,Map.of(0,"vehicle"),cats,train,validation,
          KAIYoloXProductiveRetentionGate.Limits.conservative(),(s,e)->
               e.classIndex()==0?0.1:(s.revision()==0?1.0:0.2));
        ok(verdict.accepted());
        Path output=folder.resolve("trained-candidate.onnx");
        var receipt=KAIYoloXProductiveOnnxExporter.exportApproved(original,before,candidate,verdict,output);
        ok(Files.isRegularFile(output));ok(!receipt.exportedSha256().equals(receipt.sourceSha256()));
        ok(receipt.changedInitializers().contains("weights"));ok(receipt.changedInitializers().contains("bias"));
        ok(Arrays.equals(initial,Files.readAllBytes(original)));
        var after=KAIOnnxLite.load(output);
        ok(after.graph.nodes.size()==1);ok(after.graph.outputs.equals(List.of("detector_output")));
        ok(!Arrays.equals(after.graph.initializers.get("weights").floats(),KAIOnnxLite.load(original).graph.initializers.get("weights").floats()));
        var structure=KAIYoloXProductiveOnnxValidation.verifyStructure(original,output,receipt);
        ok(structure.status()==KAIYoloXProductiveOnnxValidation.Status.STRUCTURE_ONLY_RUNTIME_REQUIRED);
        ok(structure.nodes()==1);ok(structure.changedInitializers()>0);
        fail(()->KAIYoloXProductiveOnnxExporter.exportApproved(original,before,candidate,verdict,output));
        fail(()->KAIYoloXProductiveOnnxExporter.exportApproved(original,before,candidate,verdict,original));
        var bad=new KAIYoloXProductiveGraphOptimizer.Session(sha("other-onxx"),before.classMapSha256(),
            Map.of("detector_output",new KAIYoloXProductiveGraphOptimizer.LayerSpec(before.layers().get("detector_output").spec(),
                 before.layers().get("detector_output").weight(),before.layers().get("detector_output").bias())));
        fail(()->KAIYoloXProductiveOnnxExporter.exportApproved(original,bad.snapshot(),candidate,verdict,folder.resolve("bad.onnx")));
        byte[] corrupted=Files.readAllBytes(output);corrupted[corrupted.length-1]^=1;
        Path tampered=folder.resolve("tampered.onnx");Files.write(tampered,corrupted);
        fail(()->KAIYoloXProductiveOnnxValidation.verifyStructure(original,tampered,receipt));
        ok(Arrays.equals(initial,Files.readAllBytes(original)));
        // Runtime will be supplied by the real CPU KAI ONNX executor in the QA test.
        System.out.println("KAIYoloXProductiveOnnxExporter PASS checks="+checks+" output="+output);
    }
}
