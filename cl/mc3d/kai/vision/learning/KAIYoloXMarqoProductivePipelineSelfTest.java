package cl.mc3d.kai.vision.learning;

import java.nio.file.*;
import java.util.*;

/** File-level preflight through an approved Marqo->YOLOX publication. */
public final class KAIYoloXMarqoProductivePipelineSelfTest {
    private static int checks;
    private static void ok(boolean b) {checks++;if(!b)throw new AssertionError("pipeline check "+checks);}
    private static void fails(Throwing r) throws Exception {boolean refused=false;
        try{r.run();}catch(IllegalArgumentException|java.io.IOException|IllegalStateException e){refused=true;}
        ok(refused);
    }
    @FunctionalInterface private interface Throwing{void run() throws Exception;}
    public static void main(String[] argv) throws Exception {
        Path bundle=Path.of(argv[0]),onnx=Path.of(argv[1]);
        byte[] original=Files.readAllBytes(onnx);
        var p=KAIYoloXMarqoProductivePipeline.inspect(bundle,onnx);
        ok(p.trainImages()==6);ok(p.validationImages()==3);ok(p.testImages()==0);
        ok(p.trainBoxes()>=6);ok(p.validationBoxes()>=3);
        ok(p.classes()==2);ok(p.sourceRevision()>0);
        ok(p.classMapSha256().matches("[a-f0-9]{64}"));
        ok(p.bundleSha256().matches("[a-f0-9]{64}"));
        ok(p.retentionClassMapSha256().matches("[a-f0-9]{64}"));
        ok(!p.retentionClassMapSha256().equals(p.classMapSha256()));
        ok(p.onnxSha256().equals(KAIYoloXProductionGraphAudit.digest(original)));
        ok(p.trainableConvolutions()>0);
        ok(p.stage()==KAIYoloXMarqoProductivePipeline.Stage.DATA_READY_GRAPH_TRAINING_BLOCKED);
        ok(!p.canTrainFullGraph());ok(!p.canPublishProduction());
        ok(p.blockers().contains("FULL_BACKBONE_NECK_HEAD_BACKPROPAGATION_NOT_CERTIFIED"));
        ok(p.equals(KAIYoloXMarqoProductivePipeline.inspect(bundle,onnx)));
        fails(()->KAIYoloXMarqoProductivePipeline.inspect(bundle.resolve("absent"),onnx));
        fails(()->KAIYoloXMarqoProductivePipeline.inspect(bundle,onnx.resolveSibling("no-such.onnx")));
        // All export paths are fail-closed for an unapproved/no-training proposal.
        fails(()->KAIYoloXMarqoProductivePipeline.exportApprovedCandidate(p,bundle,onnx,null,null,null,
                onnx.resolveSibling("must-not-create.onnx")));
        ok(Arrays.equals(original,Files.readAllBytes(onnx)));
        System.out.println("KAI-YOLOX-MARQO-PRODUCTIVE-ITER13 RESULT=PASS checks="+checks);
    }
}
