package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Set;
import javax.imageio.ImageIO;

/**
 * Server-only PHYSICAL certification probe, NOT a production SKU decision
 * service. Operates only with original pinned checkpoint and a separately
 * prepared image/OpenCLIP golden dataset. Never creates a KAI or CSF capability.
 *
 * Dataset TSV columns: split (ENROLL|QUERY|UNKNOWN), sku, image, golden.
 * Paths are relative to dataset TSV directory, whose references are not allowed
 * to escape that root. Golden files contain exactly 768 raw float values.
 * The probe never calls cameras or modifies existing KAI models.
 */
public final class KAIMarqoFieldCertification {
    static final String OFFICIAL_SHA256 =
        "43c734d562a70e79111a48cf2f4fa2bc8e26e6fe29cec9fb818f106254afc865";
    private static final double REFERENCE_MIN_COS = .999;
    private static final double REFERENCE_MAX_ABS = .02;
    private static final double REFERENCE_MAX_RMS = .005;
    record Item(String split,String sku,Path image,Path golden,String imageSha) { }
    record Parity(double cosine,double maxAbs,double rms) { }
    record Outcome(String split,String expected,String got,String status,String route,
                   boolean recovered,long latencyMs,Parity parity) { }

    private KAIMarqoFieldCertification() { }

    static Path inside(Path root,String relative) throws IOException {
        if(relative.isBlank() || relative.contains("\0") || relative.startsWith("/") ||
                relative.contains("\\") || relative.contains(":"))
            throw new IOException("MARQO_FIELD_PATH_REJECTED");
        Path p=root.resolve(relative).normalize();
        if (!p.startsWith(root) || !Files.isRegularFile(p) || Files.isSymbolicLink(p) ||
                !p.toRealPath().startsWith(root.toRealPath()))
            throw new IOException("MARQO_FIELD_PATH_OUTSIDE_OR_MISSING: "+relative);
        return p;
    }
    static String sha256(Path file) throws Exception {
        MessageDigest md=MessageDigest.getInstance("SHA-256");
        try(var input=Files.newInputStream(file)) {
            byte[] b=new byte[65536];int n;
            while((n=input.read(b))!=-1)if(n>0)md.update(b,0,n);
        }
        return HexFormat.of().formatHex(md.digest());
    }
    static float[] vector(Path file)throws IOException {
        String[] parts=Files.readString(file,StandardCharsets.UTF_8).strip().split("\\s+");
        if(parts.length!=768)throw new IOException("MARQO_FIELD_GOLDEN_NOT_768: "+file);
        float[] v=new float[768];double sum=0;
        for(int i=0;i<768;i++) {
            try {v[i]=Float.parseFloat(parts[i]);}
            catch(NumberFormatException n) {throw new IOException("MARQO_FIELD_GOLDEN_INVALID",n);}
            if(!Float.isFinite(v[i]))throw new IOException("MARQO_FIELD_GOLDEN_NONFINITE");
            sum+=(double)v[i]*v[i];
        }
        if(sum<1.e-24)throw new IOException("MARQO_FIELD_GOLDEN_ZERO");
        return v;
    }
    static List<Item> manifest(Path tsv)throws Exception {
        if (!Files.isRegularFile(tsv))throw new IOException("MARQO_FIELD_DATASET_MISSING");
        Path root=tsv.toAbsolutePath().getParent();
        List<String> lines=Files.readAllLines(tsv,StandardCharsets.UTF_8);
        if(lines.size()<7 || lines.size()>1001 ||
                !lines.get(0).equals("split\tsku\timage\tgolden"))
            throw new IOException("MARQO_FIELD_DATASET_HEADER_OR_SIZE");
        List<Item> list=new ArrayList<>();Set<String> hashes=new HashSet<>();
        int enroll=0,query=0,unknown=0;Set<String> skus=new HashSet<>();
        for(int i=1;i<lines.size();i++) {
            String[] cols=lines.get(i).split("\\t",-1);
            if(cols.length!=4)throw new IOException("MARQO_FIELD_DATASET_COLUMNS: "+i);
            String split=cols[0],sku=cols[1];
            if(!Set.of("ENROLL","QUERY","UNKNOWN").contains(split) ||
                (split.equals("UNKNOWN") ? !sku.equals("-") : !sku.matches("[a-zA-Z0-9_.:/-]{1,128}")))
                throw new IOException("MARQO_FIELD_DATASET_ROW_INVALID: "+i);
            Path pic=inside(root,cols[2]),golden=inside(root,cols[3]);
            String hash=sha256(pic);
            if(!hashes.add(hash))throw new IOException("MARQO_FIELD_IMAGE_LEAKAGE_OR_DUPLICATE: "+i);
            // Enforce external OpenCLIP golden for every image (including unknown samples).
            vector(golden);
            if(split.equals("ENROLL")){enroll++;skus.add(sku);}
            if(split.equals("QUERY"))query++;
            if(split.equals("UNKNOWN"))unknown++;
            list.add(new Item(split,sku,pic,golden,hash));
        }
        if(enroll<2 || skus.size()<2 || query<2 || unknown<2)
            throw new IOException("MARQO_FIELD_MINIMUM_ENROLL_QUERY_UNKNOWN_NOT_MET");
        for(Item item:list) if(item.split.equals("QUERY") && !skus.contains(item.sku))
            throw new IOException("MARQO_FIELD_UNENROLLED_SKU: "+item.sku);
        return List.copyOf(list);
    }
    static Parity parity(float[] actual,float[] expected) throws IOException {
        if(actual.length!=768||expected.length!=768)throw new IOException("MARQO_FIELD_OUTPUT_DIMENSION");
        double dot=0,aa=0,bb=0,maximum=0,squared=0;
        for(int i=0;i<768;i++) {
            if(!Float.isFinite(actual[i]))throw new IOException("MARQO_FIELD_NONFINITE_OUTPUT");
            double d=(double)actual[i]-expected[i];maximum=Math.max(maximum,Math.abs(d));squared+=d*d;
            dot+=(double)actual[i]*expected[i];aa+=(double)actual[i]*actual[i];bb+=(double)expected[i]*expected[i];
        }
        double cos=dot/Math.sqrt(aa*bb);
        if(!Double.isFinite(cos))throw new IOException("MARQO_FIELD_PARITY_NONFINITE");
        return new Parity(cos,maximum,Math.sqrt(squared/768));
    }
    static void assertParity(Parity p) throws IOException {
        if(p.cosine<REFERENCE_MIN_COS || p.maxAbs>REFERENCE_MAX_ABS || p.rms>REFERENCE_MAX_RMS)
            throw new IOException("MARQO_FIELD_OFFICIAL_REFERENCE_PARITY_FAILED: "+p);
    }
    static long percentile(List<Long> sorted,int percentile){
        if(sorted.isEmpty())return 0;
        int index=(int)Math.ceil(sorted.size()*percentile/100.0)-1;
        return sorted.get(Math.max(0,Math.min(sorted.size()-1,index)));
    }

    /** Main invocation is intentionally explicit and never runs on application startup. */
    public static void main(String[] args) throws Exception {
        if(args.length!=7)throw new IllegalArgumentException(
            "Usage: -Dkai.vision.marqo.experimentalCpu=true -Xmx4g " +
            "KAIMarqoFieldCertification <model-dir> <dataset.tsv> <report.tsv> " +
            "<CPU_ONLY|GPU_ONLY|AUTO_FAILBACK> <minimum-cosine> <minimum-margin> <max-p95-ms>");
        if(!Boolean.getBoolean("kai.vision.marqo.experimentalCpu"))
            throw new IOException("MARQO_FIELD_EXPERIMENTAL_CPU_OPTIN_REQUIRED");
        Path model=Path.of(args[0]),dataset=Path.of(args[1]),out=Path.of(args[2]);
        KAIMarqoExecutionRouter.Policy policy=KAIMarqoExecutionRouter.parsePolicy(args[3]);
        double threshold=Double.parseDouble(args[4]),margin=Double.parseDouble(args[5]);
        long maximumP95=Long.parseLong(args[6]);
        if(maximumP95<1 || maximumP95>3600000)throw new IOException("MARQO_FIELD_INVALID_LATENCY_BUDGET");
        if(!Double.isFinite(threshold) || threshold < -1 || threshold > 1 ||
           !Double.isFinite(margin)|| margin<0 || margin>2)throw new IOException("MARQO_FIELD_BAD_THRESHOLDS");
        List<Item> items=manifest(dataset); // Fail before allocating model memory.
        Path original=model.resolve(KAIMarqoModelWeights.SAFETENSORS_NAME);
        if(!Files.isRegularFile(original) || !OFFICIAL_SHA256.equals(sha256(original)))
            throw new IOException("MARQO_FIELD_OFFICIAL_CHECKPOINT_REQUIRED");
        if(Runtime.getRuntime().maxMemory()<2L*1024*1024*1024)
            throw new IOException("MARQO_FIELD_HEAP_ADMISSION_REJECTED: use -Xmx4g");
        Path catalogPath=Files.createTempFile("kai-marqo-field-",".idx");
        Files.delete(catalogPath);
        List<Outcome> results=new ArrayList<>();List<Long> latency=new ArrayList<>();
        int known=0,correct=0,unknown=0,rejected=0,unknownFalsePositive=0,physicalGpu=0,fallback=0;
        boolean passed=false;
        try(KAIMarqoModelWeights weights=KAIMarqoModelWeights.open(model)) {
            KAIMarqoVisionEncoder encoder=KAIMarqoVisionEncoder.inspect(weights);
            try(KAIMarqoExecutionRouter runtime=new KAIMarqoExecutionRouter(encoder,policy)) {
                KAIMarqoSkuCatalog index=KAIMarqoSkuCatalog.open(catalogPath,OFFICIAL_SHA256);
                int id=0;
                for(Item item:items) {
                    BufferedImage image=ImageIO.read(item.image.toFile());
                    if(image==null)throw new IOException("MARQO_FIELD_CORRUPT_IMAGE: "+item.image);
                    long t0=System.nanoTime();
                    var output=runtime.encode(image);
                    long elapsed=(System.nanoTime()-t0)/1_000_000;
                    if(output.route()==KAIMarqoExecutionRouter.Route.CUDA_HYBRID)physicalGpu++;
                    if(output.recoveredFromGpuFailure())fallback++;
                    Parity p=parity(output.embedding(),vector(item.golden));
                    assertParity(p);
                    if(item.split.equals("ENROLL")) {
                        index.upsert(new KAIMarqoSkuCatalog.Reference(item.sku,"PHOTO-"+(++id),item.sku,"",output.embedding()));
                    } else {
                        var lookup=index.search(output.embedding(),5,threshold,margin);
                        String pred=lookup.candidates().isEmpty()?"-":lookup.candidates().get(0).sku();
                        boolean accepted=lookup.status()==KAIMarqoSkuCatalog.RetrievalStatus.MATCH_CANDIDATE;
                        if(item.split.equals("QUERY")){known++;if(accepted && pred.equals(item.sku))correct++;}
                        else {unknown++;if(!accepted)rejected++;else unknownFalsePositive++;}
                        results.add(new Outcome(item.split,item.sku,pred,lookup.status().name(),
                            output.route().name(),output.recoveredFromGpuFailure(),elapsed,p));
                        latency.add(elapsed);
                    }
                }
                if(policy!=KAIMarqoExecutionRouter.Policy.CPU_ONLY && physicalGpu==0)
                    throw new IOException("MARQO_FIELD_NO_PHYSICAL_GPU_EXECUTION");
                // Metrics are reported without pretending these candidate matches are SKU decisions.
                // Thresholds for production must be chosen on an independent, larger test set.
                passed=known>0&&unknown>0&&correct==known&&rejected==unknown;
            }
        } finally {Files.deleteIfExists(catalogPath);}
        latency.sort(Comparator.naturalOrder());
        passed=passed && percentile(latency,95)<=maximumP95;
        List<String> lines=new ArrayList<>();
        lines.add("split\texpected_sku\ttop_candidate\tretrieval_status\troute\tgpu_recovered\tlatency_ms\treference_cosine\tmax_abs\trms");
        for(Outcome r:results)lines.add(String.join("\t",r.split,r.expected,r.got,r.status,r.route,
            Boolean.toString(r.recovered),Long.toString(r.latencyMs),Double.toString(r.parity.cosine),
            Double.toString(r.parity.maxAbs),Double.toString(r.parity.rms)));
        lines.add("# known="+known+" correct="+correct+" unknown="+unknown+" rejected="+rejected+
            " false_positive_unknown="+unknownFalsePositive+" gpu_inferences="+physicalGpu+
            " recovered_from_gpu="+fallback+" p50_ms="+percentile(latency,50)+" p95_ms="+percentile(latency,95)+" maximum_p95_ms="+maximumP95);
        lines.add("# status="+(passed?"DATASET_ACCEPTED":"DATASET_NOT_ACCEPTED")+
            " production_certified=false physical_yolox_ocr_tested=false sku_decisions=false counting=false");
        Files.write(out,lines,StandardCharsets.UTF_8);
        System.out.println("[KAI-MARQO-ITER9-FIELD] status="+(passed?"DATASET_ACCEPTED":"DATASET_NOT_ACCEPTED")+
           " known="+known+" correct="+correct+" unknown="+unknown+" rejected="+rejected+
           " p95Ms="+percentile(latency,95)+" cudaHybrid="+physicalGpu+
           " report="+out+" productionCertified=false");
        if(!passed)throw new IOException("MARQO_FIELD_SKU_EVALUATION_FAILED");
    }
}
