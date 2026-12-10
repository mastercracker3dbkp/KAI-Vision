package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import javax.imageio.ImageIO;

/**
 * Explicit offline/diagnostic certification of the ORIGINAL Marqo Ecommerce B
 * OpenCLIP visual checkpoint against independent raw OpenCLIP golden vectors.
 * Never registers a KAI/CSF capability, makes SKU decisions, or enables Marqo.
 *
 * A golden vector is external evidence. A successful run certifies ONLY the
 * images in this manifest, not the full model nor any production workload.
 */
public final class KAIMarqoOfficialCpuBatch {
    static final String HEADER = "image\timage_sha256\tgolden\tgolden_sha256\treference";
    static final String REFERENCE = "open_clip.encode_image(normalize=False)";
    static final String ORIGINAL_SHA256 = KAIMarqoFieldCertification.OFFICIAL_SHA256;
    record Sample(Path image,Path golden,String imageSha,String goldenSha) { }
    record Measurement(Sample sample,double cosine,double maxAbs,double rms,
                       double repeatMaxAbs,long coldMs,long warmMs) { }
    private KAIMarqoOfficialCpuBatch() { }

    static List<Sample> readManifest(Path path) throws Exception {
        if(!Files.isRegularFile(path) || Files.isSymbolicLink(path))
            throw new IOException("MARQO_CPU10_REFERENCE_MANIFEST_REQUIRED");
        Path root=path.toAbsolutePath().normalize().getParent();
        List<String> lines=Files.readAllLines(path,StandardCharsets.UTF_8);
        if(lines.size()<3 || lines.size()>257 || !HEADER.equals(lines.get(0)))
            throw new IOException("MARQO_CPU10_MANIFEST_HEADER_OR_COUNT: at least two samples required");
        List<Sample> items=new ArrayList<>();Set<String> hashes=new HashSet<>();
        for(int i=1;i<lines.size();i++){
            String[] c=lines.get(i).split("\\t",-1);
            if(c.length!=5 || !REFERENCE.equals(c[4]) ||
                    !c[1].matches("[0-9a-f]{64}") || !c[3].matches("[0-9a-f]{64}"))
                throw new IOException("MARQO_CPU10_REFERENCE_PROVENANCE_OR_COLUMNS_INVALID: "+i);
            Path image=KAIMarqoFieldCertification.inside(root,c[0]);
            Path golden=KAIMarqoFieldCertification.inside(root,c[2]);
            String imageSha=KAIMarqoFieldCertification.sha256(image);
            String goldenSha=KAIMarqoFieldCertification.sha256(golden);
            if(!imageSha.equals(c[1]) || !goldenSha.equals(c[3]))
                throw new IOException("MARQO_CPU10_IMAGE_OR_GOLDEN_SHA256_MISMATCH: "+i);
            if(!hashes.add(imageSha))
                throw new IOException("MARQO_CPU10_DUPLICATE_TEST_IMAGE: "+i);
            KAIMarqoFieldCertification.vector(golden); // Verify all references before loading model.
            items.add(new Sample(image,golden,imageSha,goldenSha));
        }
        return List.copyOf(items);
    }

    static void requireOfficialOriginal(Path model) throws Exception {
        Path checkpoint=model.resolve(KAIMarqoModelWeights.SAFETENSORS_NAME);
        if(!Files.isRegularFile(checkpoint) || Files.isSymbolicLink(checkpoint))
            throw new IOException("MARQO_CPU10_ORIGINAL_OPENCLIP_SAFETENSORS_REQUIRED");
        if(!ORIGINAL_SHA256.equals(KAIMarqoFieldCertification.sha256(checkpoint)))
            throw new IOException("MARQO_CPU10_OFFICIAL_SHA256_MISMATCH");
        if(Runtime.getRuntime().maxMemory()<2L*1024*1024*1024)
            throw new IOException("MARQO_CPU10_MIN_HEAP_REQUIRED: use -Xmx4g");
    }

    static double deterministicMaxAbs(float[] a,float[] b)throws IOException {
        if(a.length!=768 || b.length!=768)throw new IOException("MARQO_CPU10_EMBEDDING_DIMENSION");
        double max=0;
        for(int i=0;i<a.length;i++){
            if(!Float.isFinite(a[i]) || !Float.isFinite(b[i]))throw new IOException("MARQO_CPU10_NONFINITE");
            max=Math.max(max,Math.abs((double)a[i]-b[i]));
        }
        return max;
    }

    static void writeAtomic(Path report,List<String> lines)throws IOException {
        Path target=report.toAbsolutePath().normalize();
        Path dir=target.getParent();
        if(!Files.isDirectory(dir) || Files.isSymbolicLink(target))
            throw new IOException("MARQO_CPU10_REPORT_PARENT_OR_TARGET_INVALID");
        Path temp=Files.createTempFile(dir,".kai-marqo-cpu10-",".tmp");
        try {
            Files.write(temp,lines,StandardCharsets.UTF_8);
            try{Files.move(temp,target,StandardCopyOption.REPLACE_EXISTING,StandardCopyOption.ATOMIC_MOVE);}
            catch(AtomicMoveNotSupportedException e){
                throw new IOException("MARQO_CPU10_ATOMIC_REPORT_MOVE_REQUIRED",e);
            }
        } finally {Files.deleteIfExists(temp);}
    }

    /** Runs twice per image to detect run-to-run variation and exercise optional CPU tensor cache. */
    static List<Measurement> evaluate(List<Sample> samples,KAIMarqoVisionEncoder encoder)throws Exception {
        List<Measurement> out=new ArrayList<>();
        for(Sample sample:samples){
            BufferedImage image=ImageIO.read(sample.image.toFile());
            if(image==null)throw new IOException("MARQO_CPU10_INVALID_IMAGE: "+sample.image);
            float[] expected=KAIMarqoFieldCertification.vector(sample.golden);
            long start=System.nanoTime();
            float[] cold=encoder.encodeExperimentalCpu(image);
            long mid=System.nanoTime();
            float[] warm=encoder.encodeExperimentalCpu(image);
            long end=System.nanoTime();
            var p=KAIMarqoFieldCertification.parity(cold,expected);
            var q=KAIMarqoFieldCertification.parity(warm,expected);
            KAIMarqoFieldCertification.assertParity(p);
            KAIMarqoFieldCertification.assertParity(q);
            double repeat=deterministicMaxAbs(cold,warm);
            if(repeat>1.e-6)throw new IOException("MARQO_CPU10_NONDETERMINISTIC_EMBEDDING: "+repeat);
            out.add(new Measurement(sample,p.cosine(),p.maxAbs(),p.rms(),repeat,
                (mid-start)/1_000_000,(end-mid)/1_000_000));
        }
        return out;
    }

    public static void main(String[] args)throws Exception {
        if(args.length!=3)throw new IllegalArgumentException(
            "Usage: -Dkai.vision.marqo.experimentalCpu=true -Dkai.vision.marqo.cpu.weightCacheMiB=384 " +
            "-Xmx4g KAIMarqoOfficialCpuBatch <original-model-directory> <reference.tsv> <report.tsv>");
        if(!Boolean.getBoolean("kai.vision.marqo.experimentalCpu"))
            throw new IOException("MARQO_CPU10_EXPERIMENTAL_OPTIN_REQUIRED");
        Path model=Path.of(args[0]);Path manifest=Path.of(args[1]);Path report=Path.of(args[2]);
        List<Sample> samples=readManifest(manifest);
        requireOfficialOriginal(model);
        List<String> rows=new ArrayList<>();
        rows.add("image_sha256\tgolden_sha256\tcosine\tmax_abs\trms\trepeat_max_abs\tcold_ms\twarm_ms");
        try(KAIMarqoModelWeights weights=KAIMarqoModelWeights.open(model)){
            if(!weights.source().getFileName().toString().equals(KAIMarqoModelWeights.SAFETENSORS_NAME))
                throw new IOException("MARQO_CPU10_NON_ORIGINAL_FORMAT");
            KAIMarqoVisionEncoder encoder=KAIMarqoVisionEncoder.inspect(weights);
            for(Measurement m:evaluate(samples,encoder)){
                rows.add(String.join("\t",m.sample.imageSha,m.sample.goldenSha,
                    Double.toString(m.cosine),Double.toString(m.maxAbs),Double.toString(m.rms),
                    Double.toString(m.repeatMaxAbs),Long.toString(m.coldMs),Long.toString(m.warmMs)));
            }
            rows.add("# status=CPU_SAMPLE_PARITY_PASS checkpoint_sha256="+ORIGINAL_SHA256+
                " samples="+samples.size()+" cache_bytes="+encoder.cachedTensorBytesForDiagnostics()+
                " owner=KAI-Vision cuda_used=false production_certified=false");
        }
        writeAtomic(report,rows);
        System.out.println("[KAI-MARQO-ITER10] status=CPU_SAMPLE_PARITY_PASS images="+samples.size()+
            " report="+report+" gpu=false csf_capability_published=false production_certified=false");
    }
}
