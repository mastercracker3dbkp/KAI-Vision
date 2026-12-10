package cl.mc3d.kai.vision.marqo;

import java.nio.file.Path;
import java.util.Arrays;
import javax.imageio.ImageIO;

/** Tests opt-in bounded CPU tensor caching, not full checkpoint parity. */
public final class KAIMarqoCpuWeightCacheSelfTest {
    public static void main(String[] args)throws Exception {
        if(args.length!=1)throw new IllegalArgumentException("fixture path required");
        String oldBudget=System.getProperty("kai.vision.marqo.cpu.weightCacheMiB");
        String oldCpu=System.getProperty("kai.vision.marqo.experimentalCpu");
        try {
            System.setProperty("kai.vision.marqo.experimentalCpu","true");
            System.setProperty("kai.vision.marqo.cpu.weightCacheMiB","1");
            var image=ImageIO.read(Path.of(args[0],"mini-input.png").toFile());
            try(KAIMarqoSafetensors weights=KAIMarqoSafetensors.open(Path.of(args[0],"mini-openclip.safetensors"))){
                var cache=KAIMarqoCpuParitySelfTest.openTiny(weights);
                float[] first=cache.encodeExperimentalCpu(image);
                long bytes=cache.cachedTensorBytesForDiagnostics();
                if(bytes<128 || bytes>1024*1024)throw new AssertionError("cache memory bound: "+bytes);
                float[] second=cache.encodeExperimentalCpu(image);
                if(!Arrays.equals(first,second))throw new AssertionError("warm/cold mismatch");
                System.setProperty("kai.vision.marqo.cpu.weightCacheMiB","0");
                var noCache=KAIMarqoCpuParitySelfTest.openTiny(weights);
                float[] without=noCache.encodeExperimentalCpu(image);
                if(noCache.cachedTensorBytesForDiagnostics()!=0)throw new AssertionError("disabled still caching");
                if(!Arrays.equals(first,without))throw new AssertionError("cache changes numbers");
                System.setProperty("kai.vision.marqo.cpu.weightCacheMiB","1025");
                try{KAIMarqoCpuParitySelfTest.openTiny(weights);throw new AssertionError("overbudget accepted");}
                catch(java.io.IOException expected){if(!expected.getMessage().contains("CACHE_BUDGET"))throw expected;}
                System.out.println("[KAI-MARQO-ITER10-CACHE] PASS cacheBytes="+bytes+
                    " warmDeterministic=true cacheZeroEquivalent=true overbudgetRejected=true originalModel=false");
            }
        }finally {
            if(oldBudget==null)System.clearProperty("kai.vision.marqo.cpu.weightCacheMiB");
            else System.setProperty("kai.vision.marqo.cpu.weightCacheMiB",oldBudget);
            if(oldCpu==null)System.clearProperty("kai.vision.marqo.experimentalCpu");
            else System.setProperty("kai.vision.marqo.experimentalCpu",oldCpu);
        }
    }
}
