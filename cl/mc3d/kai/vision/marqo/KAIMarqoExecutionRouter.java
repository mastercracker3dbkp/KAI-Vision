package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.Locale;
import java.util.Objects;

/**
 * Experimental per-image server-side CPU/CUDA hybrid router with CPU fallback
 * and event-driven CUDA failback. The CPU route replays the WHOLE input image,
 * never mixes partial GPU/CPU results after an exception.
 *
 * No camera-side decisions, no CSF registration, no background threads.
 */
public final class KAIMarqoExecutionRouter implements AutoCloseable {
    public enum Policy { CPU_ONLY, GPU_ONLY, GPU_PREFERRED, AUTO_FAILBACK }
    public enum Route { CPU, CUDA_HYBRID }
    public record Result(float[] embedding,Route route,boolean recoveredFromGpuFailure) {
        public Result { embedding=embedding.clone(); }
        @Override public float[] embedding(){return embedding.clone();}
    }
    @FunctionalInterface interface Factory {KAIMarqoDenseBackend open() throws Exception;}
    interface Clock {long nanoTime();}

    private final KAIMarqoVisionEncoder encoder;
    private final Policy policy;
    private final Factory cuda;
    private final Clock clock;
    private final long retryNanos;
    private long retryAfter;
    private boolean fallbackActive,closed;
    private int failureCount;

    /** Public server-only entry: disabled unless explicitly opted into experimental CPU. */
    public KAIMarqoExecutionRouter(KAIMarqoVisionEncoder encoder,Policy policy){
        this(encoder,policy,KAIMarqoPhoenixCudaDense::open,System::nanoTime,
             Long.getLong("kai.vision.marqo.cuda.retryMillis",30000L)*1_000_000L);
    }
    KAIMarqoExecutionRouter(KAIMarqoVisionEncoder encoder,Policy policy,Factory gpu,Clock clock,long retryNanos){
        this.encoder=Objects.requireNonNull(encoder);this.policy=Objects.requireNonNull(policy);
        this.cuda=Objects.requireNonNull(gpu);this.clock=Objects.requireNonNull(clock);
        if(retryNanos<0)throw new IllegalArgumentException("MARQO_CUDA_NEGATIVE_COOLDOWN");
        this.retryNanos=retryNanos;
    }
    public static Policy parsePolicy(String policy){
        return Policy.valueOf(Objects.requireNonNull(policy).trim().toUpperCase(Locale.ROOT));
    }
    public synchronized Result encode(BufferedImage image) throws IOException {
        if(closed)throw new IOException("MARQO_ROUTER_CLOSED");
        if(!Boolean.getBoolean("kai.vision.marqo.experimentalCpu"))
            throw new IOException("MARQO_EXPERIMENTAL_INFERENCE_NOT_CERTIFIED");
        if(image==null)throw new IOException("MARQO_IMAGE_REQUIRED");
        if(policy==Policy.CPU_ONLY)return cpu(image,false);
        long now=clock.nanoTime();
        if(policy==Policy.AUTO_FAILBACK && fallbackActive && now-retryAfter<0)return cpu(image,false);
        try (KAIMarqoDenseBackend backend=cuda.open()) {
            float[] result=encoder.encodeExperimentalHybrid(image,backend);
            if(!backend.usedAccelerator())throw new IOException("MARQO_CUDA_NO_KERNEL_EXECUTED");
            fallbackActive=false;failureCount=0;retryAfter=0;
            return new Result(result,Route.CUDA_HYBRID,false);
        } catch (Exception | LinkageError ex) {
            fallbackActive=true;failureCount=Math.min(30,failureCount+1);
            long mult=1L<<Math.min(4,failureCount-1);
            long backoff=retryNanos>Long.MAX_VALUE/mult?Long.MAX_VALUE:retryNanos*mult;
            retryAfter=saturatingAdd(now,backoff);
            if(policy==Policy.GPU_ONLY)throw new IOException("MARQO_GPU_REQUIRED: CUDA failed",ex);
            return cpu(image,true);
        }
    }
    private static long saturatingAdd(long a,long b){return a>Long.MAX_VALUE-b?Long.MAX_VALUE:a+b;}
    private Result cpu(BufferedImage image,boolean recovered)throws IOException {
        return new Result(encoder.encodeExperimentalCpu(image),Route.CPU,recovered);
    }
    public synchronized boolean fallbackActive(){return fallbackActive;}
    public synchronized int gpuFailureCount(){return failureCount;}
    @Override public synchronized void close(){closed=true;}
}
