package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningYoloXTensorAdapter.*;
import java.io.ByteArrayOutputStream;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/** Integration: actual approved publication from iter11 -> decoded BGR tensors. */
public final class KAIVisualLearningYoloXTensorAdapterSelfTest {
    private static int checks;
    private static void yes(boolean expression,String message) {
        if(!expression)throw new AssertionError(message);checks++;
    }
    private interface Throwing {void run() throws Exception;}
    private static void rejected(Throwing action,String msg)throws Exception {
        try {action.run();}catch(IllegalStateException | IllegalArgumentException | java.io.IOException expected) {checks++;return;}
        throw new AssertionError("Expected refusal: "+msg);
    }
    public static void main(String[] args)throws Exception {
        // Use the previously certified authoring path; never invent a test-only dataset format.
        ByteArrayOutputStream output=new ByteArrayOutputStream();PrintStream original=System.out;
        try(PrintStream sink=new PrintStream(output,true,StandardCharsets.UTF_8)) {
            System.setOut(sink);
            KAIVisualLearningGeneralSupervisionBalanceSelfTest.main(new String[0]);
        }finally {System.setOut(original);}
        String text=output.toString(StandardCharsets.UTF_8);
        int index=text.indexOf(" fixture=");
        yes(text.contains("RESULT=PASS")&&index>=0,"prior supervision fixture certified");
        Path root=Path.of(text.substring(index+9).trim()).resolve("published");
        yes(Files.isDirectory(root),"published YOLO/COCO supervision fixture");
        var adapter=KAIVisualLearningYoloXTensorAdapter.open(root,new Options(96,96,16_000_000));
        yes(adapter.bundleSha256().matches("[a-f0-9]{64}"),"approved bundle SHA");
        yes(adapter.classCount()==2,"historic vehicle and fruit channels");
        yes(adapter.sampleCount(Partition.TRAIN)==6,"six training images");
        yes(adapter.sampleCount(Partition.VALIDATION)==3,"three independent holdouts");
        yes(adapter.sampleCount(Partition.TEST)==0,"no invented test photographs");
        yes(adapter.sourceRevision()>0,"source revision intact");
        yes(adapter.ids(Partition.TRAIN).contains("toyota0"),"Toyota train sample");
        yes(adapter.ids(Partition.VALIDATION).contains("toyota2"),"Toyota validation sample");
        var toyota=adapter.trainTensor("toyota0");
        yes(toyota.channels()==3&&toyota.width()==96&&toyota.height()==96,"NCHW image dimensions");
        yes(toyota.bgrNchw().length==3*96*96,"tensor shape");
        yes(toyota.targets().size()==1,"single approved bounding box");
        yes(toyota.targets().get(0).classChannel()>=0&&
                toyota.targets().get(0).classChannel()<2,"frozen YOLOX channel");
        yes(toyota.targets().get(0).width()>0&&toyota.targets().get(0).height()>0,"scaled pixel targets");
        yes(toyota.sourceSha256().matches("[a-f0-9]{64}"),"image sha traceability");
        yes(toyota.resizeScale()>1,"top-left letterbox resize");
        float[] pixels=toyota.bgrNchw();int plane=96*96;
        yes(pixels[95*96]==114&&pixels[plane+95*96]==114&&pixels[2*plane+95*96]==114,
                "YOLOX top-left padded BGR 114");
        yes(pixels[0]>=0&&pixels[0]<=255&&pixels[plane]>=0&&pixels[plane]<=255,"no /255 normalization");
        BufferedImage originalImage=ImageIO.read(root.resolve("yolox/images/train/toyota0.png").toFile());
        int first=originalImage.getRGB(0,0);
        yes(pixels[0]==(first&255) && pixels[plane]==((first>>>8)&255) &&
                pixels[2*plane]==((first>>>16)&255),"first decoded pixel matches YOLOX BGR channel order");
        float remembered=pixels[0];pixels[0]=-500;
        yes(toyota.bgrNchw()[0]==remembered,"defensive tensor copy");
        yes(toyota.advisoryWeight()>=1&&toyota.advisoryWeight()<=4,"bounded advisory weight");
        yes(adapter.trainTensor("lemon0").advisoryWeight()==2,"category imbalance suggestion retained");
        yes(adapter.validationTensor("toyota2").advisoryWeight()==1,"validation never weighted for training");
        rejected(()->adapter.trainTensor("toyota2"),"holdout not trainable");
        rejected(()->adapter.validationTensor("toyota0"),"train sample not validation");
        rejected(()->adapter.trainTensor("missing"),"unknown image");
        var order=adapter.trainOrder(123456);
        yes(order.equals(adapter.trainOrder(123456)),"deterministic epoch order");
        yes(new HashSet<>(order).size()==6,"no sampled duplicates");
        yes(adapter.trainBatch(List.of("toyota0","lemon0")).samples().size()==2,"typed training batch");
        rejected(()->adapter.trainBatch(List.of("toyota0","toyota2")),"no split mixing");
        rejected(()->adapter.trainBatch(List.of()),"empty batch forbidden");
        rejected(()->new Options(640,639,12),"invalid canvas geometry");
        rejected(()->new Options(2048,2048,16_000_000),"unbounded allocations forbidden");
        // Editing one image after bundle freeze must not go unnoticed.
        Path changed=root.resolve("yolox/images/train/toyota0.png");
        byte[] old=Files.readAllBytes(changed);
        Files.write(changed,new byte[]{5,4,3});
        rejected(()->adapter.trainTensor("toyota0"),"mutated image caught before decode");
        rejected(()->KAIVisualLearningYoloXTensorAdapter.open(root,Options.standard()),"mutated image rejected on reopen");
        Files.write(changed,old);
        // Do not trust edited quality audit even if bytes are legible.
        Path audit=root.resolve("supervision/quality.tsv");
        String quality=Files.readString(audit);Files.writeString(audit,quality.replace("VERDICT\tREADY","VERDICT\tBLOCKED"));
        rejected(()->KAIVisualLearningYoloXTensorAdapter.open(root,Options.standard()),"quality signature mismatch");
        System.out.println("KAI-GENERAL-YOLOX-ITER12 RESULT=PASS checks="+checks+" fixture="+root.getParent());
    }
}
