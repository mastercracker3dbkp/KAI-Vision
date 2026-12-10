package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Files;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import javax.imageio.ImageIO;

/**
 * Iteration 11: explicit OFFLINE physical CUDA hybrid certification for Marqo B.
 *
 * Checkpoint, OpenCLIP reference TSV and original Phoenix CUDA runtime must be
 * independently provided. This utility never enables production inference,
 * publishes a KAI capability or writes any CSF capability metadata.
 *
 * It validates original checkpoint SHA-256, CPU/OpenCLIP parity, actual Phoenix
 * GPU_ONLY execution, GPU/CPU parity, repeatability and injected failure/retry.
 * A functional nvidia-smi is mandatory as independent device preflight; CPU
 * tests and synthetic CUDA mocks cannot produce a field certificate.
 */
public final class KAIMarqoCudaCertification {
    private KAIMarqoCudaCertification() { }

    static final double CPU_GPU_MIN_COSINE=0.99995;
    static final double CPU_GPU_MAX_ABS=0.01;
    static final double CPU_GPU_MAX_RMS=0.002;
    static final double REPEAT_MAX_ABS=1.e-5;
    record GpuMeasurement(String imageSha,double gpuCpuCosine,double gpuCpuMaxAbs,
        double gpuCpuRms,double gpuRepeatMaxAbs,long cpuMs,long gpuMs,long gpuRepeatMs) { }
    record Recovery(boolean cpuReplay,boolean cooldownObserved,
                    boolean gpuRecovered,int deviceAttempts) { }

    static double repeatMaxAbs(float[] a,float[] b)throws IOException {
        if(a==null||b==null||a.length==0||a.length!=b.length)
            throw new IOException("MARQO_CUDA11_EMBEDDING_SHAPE");
        double max=0;
        for(int i=0;i<a.length;i++) {
            if(!Float.isFinite(a[i])||!Float.isFinite(b[i]))
                throw new IOException("MARQO_CUDA11_NONFINITE_EMBEDDING");
            max=Math.max(max,Math.abs((double)a[i]-b[i]));
        }
        return max;
    }
    static void assertGpuCpuParity(float[] cpu,float[] gpu)throws IOException {
        double max=repeatMaxAbs(cpu,gpu), dot=0,aa=0,bb=0,sq=0;
        for(int i=0;i<cpu.length;i++){
            double d=(double)gpu[i]-cpu[i];sq+=d*d;
            dot+=(double)gpu[i]*cpu[i];aa+=(double)gpu[i]*gpu[i];bb+=(double)cpu[i]*cpu[i];
        }
        double cosine=dot/Math.sqrt(aa*bb),rms=Math.sqrt(sq/cpu.length);
        if(!Double.isFinite(cosine) || cosine<CPU_GPU_MIN_COSINE ||
                max>CPU_GPU_MAX_ABS || rms>CPU_GPU_MAX_RMS)
            throw new IOException("MARQO_CUDA11_GPU_CPU_PARITY_FAILED: cosine="+cosine+
                " maxAbs="+max+" rms="+rms);
    }
    static void assertGpuRepeat(float[] first,float[] second)throws IOException {
        double max=repeatMaxAbs(first,second);
        if(max>REPEAT_MAX_ABS)
            throw new IOException("MARQO_CUDA11_GPU_NONDETERMINISTIC: "+max);
    }

    /** Fail closed if there is no independent evidence of an NVIDIA GPU. */
    static String requireNvidiaDevice()throws IOException {
        Process p=null;
        try {
            p=new ProcessBuilder("nvidia-smi","-L").redirectErrorStream(true).start();
            if(!p.waitFor(10,TimeUnit.SECONDS)) {
                p.destroyForcibly();throw new IOException("MARQO_CUDA11_NVIDIA_SMI_TIMEOUT");
            }
            String listing=new String(p.getInputStream().readNBytes(32768),
                java.nio.charset.StandardCharsets.UTF_8);
            if(p.exitValue()!=0 || !listing.contains("GPU ") ||
               !listing.toLowerCase(Locale.ROOT).contains("nvidia") && !listing.contains("UUID:"))
                throw new IOException("MARQO_CUDA11_NVIDIA_DEVICE_NOT_VERIFIED");
            return listing.strip();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();throw new IOException("MARQO_CUDA11_DEVICE_PROBE_INTERRUPTED",e);
        } catch (IOException e) {
            throw new IOException("MARQO_CUDA11_PHYSICAL_GPU_REQUIRED: "+e.getMessage(),e);
        } finally {
            if(p!=null && p.isAlive())p.destroyForcibly();
        }
    }

    /**
     * Fault injects ONLY the first device-open (never modifies the real driver),
     * proves whole-image CPU replay and cooldown, then reopens the REAL backend.
     * The fake clock avoids sleeping or background work and is scoped to QA.
     */
    static Recovery verifyRecovery(KAIMarqoVisionEncoder encoder,BufferedImage image,
                                    KAIMarqoExecutionRouter.Factory realGpu) throws Exception {
        AtomicInteger attempts=new AtomicInteger();
        long[] nanos={1_000_000L};
        float[] expected=encoder.encodeExperimentalCpu(image);
        KAIMarqoExecutionRouter.Factory faultThenReal=()->{
            if(attempts.incrementAndGet()==1)
                throw new IOException("MARQO_CUDA11_INJECTED_FIRST_OPEN_FAILURE");
            return realGpu.open();
        };
        try (KAIMarqoExecutionRouter router=new KAIMarqoExecutionRouter(encoder,
                KAIMarqoExecutionRouter.Policy.AUTO_FAILBACK,
                faultThenReal,()->nanos[0],1_000_000L)) {
            var a=router.encode(image);
            boolean replay=a.route()==KAIMarqoExecutionRouter.Route.CPU &&
                a.recoveredFromGpuFailure() && router.fallbackActive() &&
                Arrays.equals(expected,a.embedding()) && attempts.get()==1;
            nanos[0]=1_500_000L;
            var b=router.encode(image);
            boolean cooldown=b.route()==KAIMarqoExecutionRouter.Route.CPU &&
                !b.recoveredFromGpuFailure() && attempts.get()==1;
            nanos[0]=2_100_000L;
            var c=router.encode(image);
            if(c.route()!=KAIMarqoExecutionRouter.Route.CUDA_HYBRID ||
                c.recoveredFromGpuFailure() || router.fallbackActive() ||
                router.gpuFailureCount()!=0 || attempts.get()!=2)
                throw new IOException("MARQO_CUDA11_GPU_FAILBACK_NOT_RECOVERED");
            assertGpuCpuParity(expected,c.embedding());
            if(!replay || !cooldown)
                throw new IOException("MARQO_CUDA11_CPU_REPLAY_OR_COOLDOWN_FAILED");
            return new Recovery(replay,cooldown,true,attempts.get());
        }
    }

    static List<GpuMeasurement> evaluate(KAIMarqoVisionEncoder encoder,
                    List<KAIMarqoOfficialCpuBatch.Sample> samples) throws Exception {
        List<GpuMeasurement> results=new ArrayList<>();
        try (KAIMarqoExecutionRouter cpu=new KAIMarqoExecutionRouter(encoder,
                       KAIMarqoExecutionRouter.Policy.CPU_ONLY);
             KAIMarqoExecutionRouter gpu=new KAIMarqoExecutionRouter(encoder,
                       KAIMarqoExecutionRouter.Policy.GPU_ONLY)) {
            for(var sample:samples) {
                BufferedImage image=ImageIO.read(sample.image().toFile());
                if(image==null)throw new IOException("MARQO_CUDA11_INVALID_IMAGE");
                float[] golden=KAIMarqoFieldCertification.vector(sample.golden());
                long t0=System.nanoTime();
                var c=cpu.encode(image);long t1=System.nanoTime();
                var g=gpu.encode(image);long t2=System.nanoTime();
                var r=gpu.encode(image);long t3=System.nanoTime();
                if(c.route()!=KAIMarqoExecutionRouter.Route.CPU ||
                   g.route()!=KAIMarqoExecutionRouter.Route.CUDA_HYBRID ||
                   r.route()!=KAIMarqoExecutionRouter.Route.CUDA_HYBRID ||
                   g.recoveredFromGpuFailure() || r.recoveredFromGpuFailure())
                    throw new IOException("MARQO_CUDA11_NOT_PHYSICAL_GPU_ONLY");
                KAIMarqoFieldCertification.assertParity(
                    KAIMarqoFieldCertification.parity(c.embedding(),golden));
                KAIMarqoFieldCertification.assertParity(
                    KAIMarqoFieldCertification.parity(g.embedding(),golden));
                assertGpuCpuParity(c.embedding(),g.embedding());
                assertGpuRepeat(g.embedding(),r.embedding());
                var p=KAIMarqoFieldCertification.parity(g.embedding(),c.embedding());
                results.add(new GpuMeasurement(sample.imageSha(),p.cosine(),p.maxAbs(),p.rms(),
                    KAIMarqoOfficialCpuBatch.deterministicMaxAbs(g.embedding(),r.embedding()),
                    (t1-t0)/1_000_000,(t2-t1)/1_000_000,(t3-t2)/1_000_000));
            }
        }
        return List.copyOf(results);
    }

    public static void main(String[] args)throws Exception {
        if(args.length!=4)throw new IllegalArgumentException(
            "Usage: java -Xmx4g -Dkai.vision.marqo.experimentalCpu=true " +
            "KAIMarqoCudaCertification <original-model-dir> <openclip-references.tsv> " +
            "<report.tsv> <max-p95-ms>");
        if(!Boolean.getBoolean("kai.vision.marqo.experimentalCpu"))
            throw new IOException("MARQO_CUDA11_EXPERIMENTAL_OPTIN_REQUIRED");
        long budget=Long.parseLong(args[3]);
        if(budget<=0||budget>3_600_000L)throw new IOException("MARQO_CUDA11_INVALID_P95_BUDGET");
        Path model=Path.of(args[0]),report=Path.of(args[2]);
        // Prevent an old PASS report from surviving a failed certification rerun.
        if(Files.exists(report))throw new IOException("MARQO_CUDA11_FRESH_REPORT_PATH_REQUIRED");
        List<KAIMarqoOfficialCpuBatch.Sample> samples=
            KAIMarqoOfficialCpuBatch.readManifest(Path.of(args[1]));
        KAIMarqoOfficialCpuBatch.requireOfficialOriginal(model);
        String devices=requireNvidiaDevice(); // Must happen before model allocation.
        List<GpuMeasurement> measured;
        Recovery recovery;
        try (KAIMarqoModelWeights weights=KAIMarqoModelWeights.open(model)) {
            if(!weights.source().getFileName().toString().equals(KAIMarqoModelWeights.SAFETENSORS_NAME))
                throw new IOException("MARQO_CUDA11_ORIGINAL_FORMAT_REQUIRED");
            KAIMarqoVisionEncoder encoder=KAIMarqoVisionEncoder.inspect(weights);
            measured=evaluate(encoder,samples);
            BufferedImage sample=ImageIO.read(samples.get(0).image().toFile());
            recovery=verifyRecovery(encoder,sample,KAIMarqoPhoenixCudaDense::open);
        }
        List<Long> latencies=new ArrayList<>();
        for(GpuMeasurement m:measured)latencies.add(m.gpuMs());
        latencies.sort(Comparator.naturalOrder());
        long p95=KAIMarqoFieldCertification.percentile(latencies,95);
        if(p95>budget)throw new IOException("MARQO_CUDA11_P95_BUDGET_EXCEEDED: "+p95+">"+budget);
        List<String> rows=new ArrayList<>();
        rows.add("image_sha256\tgpu_cpu_cosine\tgpu_cpu_max_abs\tgpu_cpu_rms\t"+
            "gpu_repeat_max_abs\tcpu_ms\tgpu_ms\tgpu_repeat_ms");
        for(GpuMeasurement m:measured)rows.add(String.join("\t",m.imageSha(),
            Double.toString(m.gpuCpuCosine()),Double.toString(m.gpuCpuMaxAbs()),
            Double.toString(m.gpuCpuRms()),Double.toString(m.gpuRepeatMaxAbs()),
            Long.toString(m.cpuMs()),Long.toString(m.gpuMs()),Long.toString(m.gpuRepeatMs())));
        rows.add("# status=GPU_HYBRID_SAMPLE_PARITY_PASS model_sha256="+
            KAIMarqoFieldCertification.OFFICIAL_SHA256+" samples="+measured.size()+
            " gpu_p95_ms="+p95+" maximum_p95_ms="+budget+
            " injected_failure_cpu_replay="+recovery.cpuReplay()+
            " cooldown_verified="+recovery.cooldownObserved()+
            " gpu_failback_verified="+recovery.gpuRecovered()+
            " phoenix_cuda_kernel_required=true physical_device_preflight=true"+
            " production_certified=false owner=KAI-Vision csf_capabilities_published=false");
        // Do not write a PASS report until every requirement above has passed.
        KAIMarqoOfficialCpuBatch.writeAtomic(report,rows);
        System.out.println("[KAI-MARQO-ITER11] status=GPU_HYBRID_SAMPLE_PARITY_PASS"+
            " devices="+devices.replace('\n',';')+" samples="+measured.size()+
            " p95Ms="+p95+" cpuFallback=true gpuFailback=true"+
            " fullGpuTransformer=false productionCertified=false");
    }
}
