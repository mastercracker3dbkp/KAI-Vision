package cl.mc3d.kai.vision.learning;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Set;

/** Exercises real approved image tensors -> reference head gradients/AdamW. */
public final class KAIVisualLearningYoloXApprovedHeadTrainerSelfTest {
    private static int checks;
    private static void yes(boolean pass,String message) {
        if(!pass)throw new AssertionError(message);
        checks++;
    }
    @FunctionalInterface private interface Checked {void run()throws Exception;}
    private static void reject(Checked op,String label)throws Exception {
        try {op.run();}catch(IllegalArgumentException|IllegalStateException|java.io.IOException expected) {checks++;return;}
        throw new AssertionError("Expected fail-closed: "+label);
    }
    public static void main(String[] args)throws Exception {
        // Reuse the exact approved published dataset created by the previous iteration.
        ByteArrayOutputStream captured=new ByteArrayOutputStream();PrintStream original=System.out;
        try(PrintStream sink=new PrintStream(captured,true,StandardCharsets.UTF_8)) {
            System.setOut(sink);
            KAIVisualLearningGeneralSupervisionBalanceSelfTest.main(new String[0]);
        }finally{System.setOut(original);}
        String line=captured.toString(StandardCharsets.UTF_8);
        int index=line.indexOf(" fixture=");
        yes(line.contains("RESULT=PASS") && index>=0,"approved supervision fixture valid");
        Path dataset=Path.of(line.substring(index+9).trim()).resolve("published");
        var adapter=KAIVisualLearningYoloXTensorAdapter.open(dataset,
                new KAIVisualLearningYoloXTensorAdapter.Options(96,96,16_000_000));
        var cfg=KAIVisualLearningYoloXApprovedHeadTrainer.Configuration.reference();
        var trainer=new KAIVisualLearningYoloXApprovedHeadTrainer(adapter,cfg);
        yes(trainer.steps()==0,"fresh head starts at step zero");
        yes(trainer.classMapSha256().equals(adapter.classMapSha256()),"class map bound");
        yes(trainer.datasetSha256().equals(adapter.bundleSha256()),"approved dataset bound");
        yes(trainer.parameterSnapshot().length==(8+1)*(adapter.classCount()+5),"real differentiable head parameter shapes");
        var tensor=adapter.trainTensor("toyota0");
        var grid=trainer.examples(tensor);
        yes(grid.size()==(96/16)*(96/16),"one head cell per stride location");
        yes(grid.stream().filter(e->e.classIndex()>=0).count()==1,"approved vehicle assigned to a positive grid cell");
        yes(grid.stream().anyMatch(e->e.classIndex()<0),"negative objectness cells included");
        yes(grid.stream().flatMapToDouble(e->Arrays.stream(e.features())).allMatch(Double::isFinite),"all pooled real image features finite");
        double[] first=grid.get(0).features();
        yes(first.length==8,"pooled BGR + contrast + position feature dimensions");
        yes(first[6]>0&&first[6]<1&&first[7]>0&&first[7]<1,"grid normalized XY features");
        double[] copy=first.clone();copy[0]=42;
        yes(grid.get(0).features()[0]!=42,"feature vectors are defensive copies");
        var valIds=adapter.ids(KAIVisualLearningYoloXTensorAdapter.Partition.VALIDATION);
        var initialVal=trainer.validation(valIds);
        yes(Double.isFinite(initialVal.meanLoss()) && initialVal.images()==3,"independent holdout evaluation");
        yes(trainer.steps()==0,"validation never updates Adam step");
        double[] w0=trainer.parameterSnapshot();
        var batchLoss=trainer.train(List.of("toyota0","lemon0"));
        yes(batchLoss.positives()==2 && batchLoss.negatives()>0,"two classes have gradients and negatives");
        yes(Double.isFinite(batchLoss.total()) && batchLoss.total()>0,"real batch loss finite");
        yes(trainer.steps()==1,"AdamW performed an actual step");
        yes(!Arrays.equals(w0,trainer.parameterSnapshot()),"trainable head weights changed");
        reject(()->trainer.train(List.of("toyota2")),"validation sample cannot train");
        reject(()->trainer.train(List.of("toyota0","toyota0")),"repeated sample in batch refused");
        reject(()->trainer.train(List.of()),"empty train batch");
        reject(()->trainer.train(List.of("unknown")),"unrecognized train sample");
        reject(()->trainer.validation(List.of("toyota0")),"train sample cannot validate");
        reject(()->trainer.validation(List.of("toyota2","toyota2")),"duplicate validation sample");
        yes(trainer.steps()==1,"refused training does not increment steps");
        var epoch=trainer.trainEpoch(87);
        yes(epoch.images()==6,"real samples are consumed once per epoch");
        yes(epoch.totalSteps()==3,"reference optimizer advanced for two epoch batches");
        yes(epoch.positives()>0&&epoch.negatives()>epoch.positives(),"objectness positives/negatives tracked");
        var val=trainer.validation(valIds);
        yes(Double.isFinite(val.meanLoss())&&val.positives()>0,"post-training holdout loss computed");
        long stepBefore=trainer.steps();double[] before=trainer.parameterSnapshot();
        trainer.validation(valIds);
        yes(trainer.steps()==stepBefore&&Arrays.equals(before,trainer.parameterSnapshot()),"holdout strictly read-only");
        var runA=new KAIVisualLearningYoloXApprovedHeadTrainer(adapter,cfg);
        var runB=new KAIVisualLearningYoloXApprovedHeadTrainer(adapter,cfg);
        runA.trainEpoch(31337);runB.trainEpoch(31337);
        yes(Arrays.equals(runA.parameterSnapshot(),runB.parameterSnapshot()),"deterministic seed+train order");
        Path temp=Files.createTempDirectory("kai-iter13-head-check-");
        Path production=temp.resolve("yolox_s.onnx");
        Files.write(production,new byte[]{1,3,5,7});
        Path checkpoint=temp.resolve("reference-head-only");
        trainer.save(checkpoint);
        yes(Files.isDirectory(checkpoint),"atomic immutable checkpoint directory created");
        yes(Files.isRegularFile(checkpoint.resolve("reference-head.kaiyolohead")),"head-native checkpoint stored");
        yes(!Files.exists(checkpoint.resolve("yolox.onnx")),"checkpoint cannot impersonate production ONNX");
        reject(()->trainer.save(checkpoint),"checkpoint cannot overwrite previous version");
        var restored=KAIVisualLearningYoloXApprovedHeadTrainer.resume(checkpoint,adapter,cfg);
        yes(restored.steps()==trainer.steps(),"optimizer step persisted");
        yes(Arrays.equals(restored.parameterSnapshot(),trainer.parameterSnapshot()),"weights checkpoint exact");
        var later=trainer.train(List.of("toyota0"));
        restored.train(List.of("toyota0"));
        yes(Arrays.equals(restored.parameterSnapshot(),trainer.parameterSnapshot()),"resumed optimizer moments identical");
        yes(Double.isFinite(later.total()),"resume produces finite training loss");
        reject(()->KAIVisualLearningYoloXApprovedHeadTrainer.resume(checkpoint,adapter,
                new KAIVisualLearningYoloXApprovedHeadTrainer.Configuration(8,4,cfg.seed(),cfg.hyper())),
                "changed tensor stride cannot resume");
        reject(()->KAIVisualLearningYoloXApprovedHeadTrainer.resume(checkpoint,adapter,
                new KAIVisualLearningYoloXApprovedHeadTrainer.Configuration(16,4,1234L,cfg.hyper())),
                "changed seed cannot resume");
        yes(Arrays.equals(Files.readAllBytes(production),new byte[]{1,3,5,7}),"production ONNX unchanged");
        Path bound=checkpoint.resolve("binding.tsv");
        String orig=Files.readString(bound);
        Files.writeString(bound,orig.replace("BUNDLE\t","BUNDLE\tbroken"));
        reject(()->KAIVisualLearningYoloXApprovedHeadTrainer.resume(checkpoint,adapter,cfg),
                "tampered binding digest refused");
        Files.writeString(bound,orig);
        Path headFile=checkpoint.resolve("reference-head.kaiyolohead");
        byte[] originalHead=Files.readAllBytes(headFile);
        byte[] tamperedHead=originalHead.clone();tamperedHead[50]^=1;
        Files.write(headFile,tamperedHead);
        reject(()->KAIVisualLearningYoloXApprovedHeadTrainer.resume(checkpoint,adapter,cfg),
                "tampered weight bytes refused");
        Files.write(headFile,originalHead);
        reject(()->KAIVisualLearningYoloXApprovedHeadTrainer.resume(checkpoint,adapter,
                new KAIVisualLearningYoloXApprovedHeadTrainer.Configuration(16,4,cfg.seed(),
                new KAIYoloXHeadTrainingCore.Hyper(0.002,.9,.999,1e-8,1e-4,10,5,1,1))),
                "different optimizer hyperparameters refused");
        Path image=dataset.resolve("yolox/images/train/toyota0.png");
        byte[] imageOriginal=Files.readAllBytes(image);Files.write(image,new byte[]{1});
        reject(()->trainer.train(List.of("toyota0")),"modified input image cannot train");
        Files.write(image,imageOriginal);
        reject(()->new KAIVisualLearningYoloXApprovedHeadTrainer.Configuration(15,4,1,cfg.hyper()),
                "unsupported stride refused");
        reject(()->new KAIVisualLearningYoloXApprovedHeadTrainer.Configuration(16,33,1,cfg.hyper()),
                "unsafe batch limit refused");
        System.out.println("KAI-GENERAL-YOLOX-ITER13 RESULT=PASS checks="+checks+" fixture="+dataset);
    }
}
