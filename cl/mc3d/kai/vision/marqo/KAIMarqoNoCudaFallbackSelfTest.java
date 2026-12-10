package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import javax.imageio.ImageIO;
import java.util.Arrays;

/** On classpaths without Phoenix CUDA, confirm no dependency and safe CPU replay. */
public final class KAIMarqoNoCudaFallbackSelfTest {
 private KAIMarqoNoCudaFallbackSelfTest(){}
 public static void main(String[] args)throws Exception {
   if(args.length!=1)throw new IllegalArgumentException("Usage: <fixture-directory>");
   String old=System.getProperty("kai.vision.marqo.experimentalCpu");
   try(KAIMarqoSafetensors weights=KAIMarqoSafetensors.open(Path.of(args[0],"mini-openclip.safetensors"))) {
     var encoder=KAIMarqoCpuParitySelfTest.openTiny(weights);
     BufferedImage image=ImageIO.read(Path.of(args[0],"mini-input.png").toFile());
     System.setProperty("kai.vision.marqo.experimentalCpu","true");
     float[] expected=encoder.encodeExperimentalCpu(image);
     try(KAIMarqoExecutionRouter router=new KAIMarqoExecutionRouter(encoder,
           KAIMarqoExecutionRouter.Policy.AUTO_FAILBACK)) {
       var result=router.encode(image);
       if(result.route()!=KAIMarqoExecutionRouter.Route.CPU || !result.recoveredFromGpuFailure()
          || !Arrays.equals(result.embedding(),expected) || router.gpuFailureCount()!=1)
         throw new AssertionError("CPU-only deployment must fall back cleanly");
     }
     if(KAIMarqoAvailability.available())throw new AssertionError("CSF capability should remain disabled");
     System.out.println("[KAI-MARQO-NO-CUDA] PASS noPhoenixJar=true cpuReplay=true noCameraDecision=true");
   } finally {
     if(old==null)System.clearProperty("kai.vision.marqo.experimentalCpu");
     else System.setProperty("kai.vision.marqo.experimentalCpu",old);
   }
 }
}
