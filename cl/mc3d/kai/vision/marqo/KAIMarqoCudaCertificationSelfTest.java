package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import javax.imageio.ImageIO;

/** Pure deterministic tests, NOT a claim of real NVIDIA hardware execution. */
public final class KAIMarqoCudaCertificationSelfTest {
    private KAIMarqoCudaCertificationSelfTest() { }
    private static int checks;
    private static void check(boolean ok,String msg){if(!ok)throw new AssertionError(msg);checks++;}
    private static void reject(RunnableWithError r,String error)throws Exception{
        try{r.run();}catch(IOException e){check(e.toString().contains(error),"wrong rejection: "+e);return;}
        throw new AssertionError("expected rejection: "+error);
    }
    @FunctionalInterface interface RunnableWithError {void run() throws Exception;}
    private static final class SimulatedCuda implements KAIMarqoDenseBackend {
        private boolean used;
        @Override public boolean usedAccelerator(){return used;}
        @Override public void close(){ }
        @Override public float[][] linear(String layer,float[][] rows,float[] w,float[] bias,int in,int out) {
            if(rows.length!=1)return null;
            used=true;
            float[][] v=new float[1][out];
            for(int j=0;j<out;j++){
                double d=bias==null?0:bias[j];
                for(int i=0;i<in;i++)d+=rows[0][i]*w[j*in+i];
                v[0][j]=(float)d;
            }
            return v;
        }
    }
    public static void main(String[] args)throws Exception {
        if(args.length!=1)throw new IllegalArgumentException("Usage: <tiny-fixture-dir>");
        Path fixture=Path.of(args[0]);
        String old=System.getProperty("kai.vision.marqo.experimentalCpu");
        try(KAIMarqoSafetensors weights=KAIMarqoSafetensors.open(fixture.resolve("mini-openclip.safetensors"))){
            KAIMarqoVisionEncoder encoder=KAIMarqoCpuParitySelfTest.openTiny(weights);
            BufferedImage img=ImageIO.read(fixture.resolve("mini-input.png").toFile());
            System.setProperty("kai.vision.marqo.experimentalCpu","true");
            float[] cpu=encoder.encodeExperimentalCpu(img);
            var recovery=KAIMarqoCudaCertification.verifyRecovery(encoder,img,SimulatedCuda::new);
            check(recovery.cpuReplay(),"full image CPU replay");
            check(recovery.cooldownObserved(),"no GPU attempts during backoff");
            check(recovery.gpuRecovered(),"GPU recovery");
            check(recovery.deviceAttempts()==2,"one failure one reattempt");
            KAIMarqoCudaCertification.assertGpuCpuParity(cpu,cpu.clone());checks++;
            KAIMarqoCudaCertification.assertGpuRepeat(cpu,cpu.clone());checks++;
            float[] corrupted=cpu.clone();corrupted[0]+=1f;
            final float[] invalidParity=corrupted;
            reject(()->KAIMarqoCudaCertification.assertGpuCpuParity(cpu,invalidParity),"PARITY_FAILED");
            corrupted=cpu.clone();corrupted[0]+=0.1f;
            final float[] changed=corrupted;
            reject(()->KAIMarqoCudaCertification.assertGpuRepeat(cpu,changed),"NONDETERMINISTIC");
            check(!KAIMarqoAvailability.available(),"no KAI capability promotion");
            System.out.println("[KAI-MARQO-ITER11] PASS assertions="+checks+
                " simulatedFallback=true simulatedFailback=true"+
                " physicalNvidiaCertified=false producer=KAI-Vision production=false");
        } finally {
            if(old==null)System.clearProperty("kai.vision.marqo.experimentalCpu");
            else System.setProperty("kai.vision.marqo.experimentalCpu",old);
        }
    }
}
