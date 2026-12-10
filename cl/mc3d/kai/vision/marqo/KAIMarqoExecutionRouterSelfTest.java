package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicInteger;
import javax.imageio.ImageIO;

/** Fault-injected test; does not imply physical NVIDIA CUDA certification. */
public final class KAIMarqoExecutionRouterSelfTest {
    private KAIMarqoExecutionRouterSelfTest(){}
    private static void check(boolean v,String reason){if(!v)throw new AssertionError(reason);}
    private static final class Device implements KAIMarqoDenseBackend {
        final boolean fail;
        boolean used,closed;
        Device(boolean fail){this.fail=fail;}
        public boolean usedAccelerator(){return used;}
        public void close(){closed=true;}
        public float[][] linear(String layer,float[][] x,float[] w,float[] bias,int in,int out) {
            if(x.length>1)return null;  // CPU for token-level batch operations
            if(fail)throw new IllegalStateException("INJECTED_GPU_GEMM_FAILURE");
            used=true;float[][] y=new float[x.length][out];
            for(int t=0;t<x.length;t++)for(int o=0;o<out;o++){
                double value=bias==null?0:bias[o];
                for(int k=0;k<in;k++)value+=x[t][k]*w[o*in+k];
                y[t][o]=(float)value;
            }
            return y;
        }
    }
    public static void main(String[] args)throws Exception {
        if(args.length!=1)throw new IllegalArgumentException("Usage: <fixture-dir>");
        String old=System.getProperty("kai.vision.marqo.experimentalCpu");
        try (KAIMarqoSafetensors st=KAIMarqoSafetensors.open(Path.of(args[0],"mini-openclip.safetensors"))) {
            KAIMarqoVisionEncoder encoder=KAIMarqoCpuParitySelfTest.openTiny(st);
            BufferedImage image=ImageIO.read(Path.of(args[0],"mini-input.png").toFile());
            System.setProperty("kai.vision.marqo.experimentalCpu","true");
            float[] baseline=encoder.encodeExperimentalCpu(image);
            long[] clock={0};AtomicInteger openings=new AtomicInteger();
            try(KAIMarqoExecutionRouter r=new KAIMarqoExecutionRouter(encoder,
                    KAIMarqoExecutionRouter.Policy.AUTO_FAILBACK,()->{
                        int n=openings.incrementAndGet();return new Device(n==1);
                    },()->clock[0],100)) {
                var a=r.encode(image);
                check(a.route()==KAIMarqoExecutionRouter.Route.CPU&&a.recoveredFromGpuFailure(),"fallback on CUDA error");
                check(r.fallbackActive()&&r.gpuFailureCount()==1,"fallback state");
                check(Arrays.equals(a.embedding(),baseline),"full CPU replay matches baseline");
                clock[0]=50;
                var b=r.encode(image);
                check(b.route()==KAIMarqoExecutionRouter.Route.CPU&&!b.recoveredFromGpuFailure(),"cooldown CPU");
                check(openings.get()==1,"no CUDA attempt while in cooldown");
                clock[0]=101;
                var c=r.encode(image);
                check(c.route()==KAIMarqoExecutionRouter.Route.CUDA_HYBRID,"automatic GPU recovery");
                check(!r.fallbackActive()&&r.gpuFailureCount()==0,"reset failback state");
                check(openings.get()==2,"CUDA probed once at cooldown expiry");
                for(int i=0;i<baseline.length;i++)check(Math.abs(c.embedding()[i]-baseline[i])<1e-6,"GPU kernel parity mini fixture");
                c.embedding()[0]=12345;
                check(c.embedding()[0]!=12345,"immutable output boundary");
            }
            try(KAIMarqoExecutionRouter r=new KAIMarqoExecutionRouter(encoder,
                    KAIMarqoExecutionRouter.Policy.GPU_ONLY,()->{throw new IOException("INJECTED_DRIVER_MISSING");},()->0,100)) {
                try{r.encode(image);throw new AssertionError("GPU_ONLY must fail closed");}
                catch(IOException ex){check(ex.getMessage().contains("GPU_REQUIRED"),"GPU_ONLY error");}
            }
            try(KAIMarqoExecutionRouter r=new KAIMarqoExecutionRouter(encoder,
                    KAIMarqoExecutionRouter.Policy.CPU_ONLY,()->{throw new AssertionError("CPU_ONLY opened CUDA");},()->0,100)) {
                check(r.encode(image).route()==KAIMarqoExecutionRouter.Route.CPU,"CPU_ONLY");
                r.close();
                try{r.encode(image);throw new AssertionError("closed router accepted work");}
                catch(IOException ex){check(ex.getMessage().contains("CLOSED"),"closed router guard");}
            }
            System.clearProperty("kai.vision.marqo.experimentalCpu");
            try(KAIMarqoExecutionRouter r=new KAIMarqoExecutionRouter(encoder,
                    KAIMarqoExecutionRouter.Policy.AUTO_FAILBACK,()->new Device(false),()->0,0)) {
                try{r.encode(image);throw new AssertionError("experimental gate bypass");}
                catch(IOException ex){check(ex.getMessage().contains("NOT_CERTIFIED"),"experimental opt-in required");}
            }
            check(!KAIMarqoAvailability.available(),"never advertise CSF capacity");
            System.out.println("[KAI-MARQO-ITERATION-5] PASS cpuOnly=true gpuFailureReplay=true "+
                    "cooldown=true automaticFailback=true gpuOnlyFailClosed=true testGemmParity=true "+
                    "CSFDisabled=true physicalCUDA=false");
        } finally {
            if(old==null)System.clearProperty("kai.vision.marqo.experimentalCpu");
            else System.setProperty("kai.vision.marqo.experimentalCpu",old);
        }
    }
}
