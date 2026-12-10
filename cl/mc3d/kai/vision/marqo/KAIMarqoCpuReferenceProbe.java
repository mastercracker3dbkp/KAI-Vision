package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.Arrays;

/**
 * Diagnostic-only, server-side CPU golden-vector probe for the ORIGINAL
 * Marqo Ecommerce B OpenCLIP safetensors checkpoint. Does not publish a CSF
 * capability or change any existing detector/OCR/face/vehicle runtime.
 *
 * A PASS proves that THIS image agrees with the separately supplied OpenCLIP
 * golden vector. No golden = no certification. Golden must be raw (not L2
 * normalized) 768-dimensional visual feature array.
 */
public final class KAIMarqoCpuReferenceProbe {
    // Pinned hash from upstream Hugging Face original open_clip_model.safetensors.
    private static final String OFFICIAL_SHA256 =
        "43c734d562a70e79111a48cf2f4fa2bc8e26e6fe29cec9fb818f106254afc865";
    private static final long MIN_HEAP = 1024L * 1024 * 1024;
    private static final long MIN_PHYSICAL_FREE = 1536L * 1024 * 1024;
    private KAIMarqoCpuReferenceProbe() { }

    private static float[] golden(Path p) throws IOException {
        String[] values=Files.readString(p).trim().split("\\s+");
        if(values.length!=768)throw new IOException("MARQO_REFERENCE_DIMENSIONS: expected 768 got "+values.length);
        float[] x=new float[768];
        for(int i=0;i<x.length;i++) {
            try {x[i]=Float.parseFloat(values[i]);}
            catch(NumberFormatException e) {throw new IOException("MARQO_REFERENCE_FLOAT: index="+i,e);}
            if(!Float.isFinite(x[i]))throw new IOException("MARQO_REFERENCE_NONFINITE");
        }
        return x;
    }
    private static String sha256(Path p) throws Exception {
        MessageDigest md=MessageDigest.getInstance("SHA-256");
        byte[] buf=new byte[1024*1024];
        try(InputStream in=Files.newInputStream(p)) {
            int n;
            while((n=in.read(buf))>=0)if(n>0)md.update(buf,0,n);
        }
        return java.util.HexFormat.of().formatHex(md.digest());
    }
    private static void requireResources() throws IOException {
        long heap=Runtime.getRuntime().maxMemory();
        if(heap<MIN_HEAP)throw new IOException("MARQO_CPU_HEAP_ADMISSION_REJECTED: -Xmx2g or larger recommended");
        java.lang.management.OperatingSystemMXBean os=
           java.lang.management.ManagementFactory.getOperatingSystemMXBean();
        if(os instanceof com.sun.management.OperatingSystemMXBean m) {
            long free=m.getFreeMemorySize();
            if(free>0 && free<MIN_PHYSICAL_FREE)
                throw new IOException("MARQO_CPU_PHYSICAL_ADMISSION_REJECTED: free="+free);
        }
    }
    public static void main(String[] args) throws Exception {
        if(args.length!=3)throw new IllegalArgumentException(
            "Usage: -Dkai.vision.marqo.experimentalCpu=true -Xmx2g " +
            "KAIMarqoCpuReferenceProbe <original-model-dir> <test-image> <openclip-raw-768-vector.txt>");
        if(!Boolean.getBoolean("kai.vision.marqo.experimentalCpu"))
            throw new IOException("MARQO_CPU_EXPERIMENTAL_OPTIN_REQUIRED");
        Path dir=Path.of(args[0]),imagePath=Path.of(args[1]),expectedPath=Path.of(args[2]);
        float[] expected=golden(expectedPath);
        requireResources();
        try(KAIMarqoModelWeights weights=KAIMarqoModelWeights.open(dir)) {
            if(!weights.source().getFileName().toString().equals(KAIMarqoModelWeights.SAFETENSORS_NAME))
                throw new IOException("MARQO_REFERENCE_REQUIRES_ORIGINAL_OPENCLIP_SAFETENSORS");
            String checkpointSha=sha256(weights.source());
            if(!OFFICIAL_SHA256.equals(checkpointSha))
                throw new IOException("MARQO_OFFICIAL_CHECKPOINT_SHA256_MISMATCH: "+checkpointSha);
            KAIMarqoVisionEncoder encoder=KAIMarqoVisionEncoder.inspect(weights);
            BufferedImage image=ImageIO.read(imagePath.toFile());
            if(image==null)throw new IOException("MARQO_REFERENCE_IMAGE_INVALID");
            long t0=System.nanoTime();
            float[] actual=encoder.encodeExperimentalCpu(image);
            long elapsed=(System.nanoTime()-t0)/1_000_000;
            double dot=0,a2=0,b2=0,sumSq=0,maxAbs=0;
            for(int i=0;i<expected.length;i++) {
                double delta=actual[i]-expected[i];
                dot+=actual[i]*expected[i];a2+=actual[i]*actual[i];b2+=expected[i]*expected[i];
                sumSq+=delta*delta;maxAbs=Math.max(maxAbs,Math.abs(delta));
            }
            double rms=Math.sqrt(sumSq/expected.length),cos=dot/Math.sqrt(a2*b2);
            boolean pass=Double.isFinite(cos)&&cos>=0.999 && maxAbs<=0.02 && rms<=0.005;
            System.out.println("[KAI-MARQO-CPU-REFERENCE] status="+(pass?"PASS":"FAIL")+
                " reference=ORIGINAL_OPENCLIP_RAW_VECTOR checkpointSha256="+checkpointSha+
                " imageSha256="+sha256(imagePath)+" embDim="+actual.length+
                " cosine="+cos+" maxAbs="+maxAbs+" rms="+rms+
                " elapsedMs="+elapsed+" cudaUsed=false csfPublished=false"+
                " productionCertified=false");
            if(!pass)throw new IOException("MARQO_OFFICIAL_REFERENCE_PARITY_FAILED");
        }
    }
}
