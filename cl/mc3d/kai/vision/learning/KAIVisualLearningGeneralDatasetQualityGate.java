package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.ClassMap;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.Policy;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Base64;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Iteration 9/18: read-only dataset quality gate for reviewed YOLOX/Marqo samples.
 * Pure Java. No Marqo index edits, human decisions, labels or model weights are changed.
 * Evidence is scoped to one immutable repository revision and an explicit class map.
 */
public final class KAIVisualLearningGeneralDatasetQualityGate {
    private KAIVisualLearningGeneralDatasetQualityGate() {}

    public enum Severity { BLOCK, REVIEW }
    public enum Verdict { BLOCKED, REVIEW_REQUIRED, READY }

    /** Conservative starting thresholds. Tune against real annotated validation sets. */
    public record Thresholds(int minTrainPerClass, int minValidationPerClass,
                             double minimumBoxAreaPx, double imbalanceRatio) {
        public Thresholds {
            if (minTrainPerClass < 1 || minValidationPerClass < 0 ||
                    !Double.isFinite(minimumBoxAreaPx) || minimumBoxAreaPx <= 0 ||
                    !Double.isFinite(imbalanceRatio) || imbalanceRatio < 1)
                throw new IllegalArgumentException("Invalid visual quality thresholds");
        }
        public static Thresholds conservative() { return new Thresholds(2, 1, 25.0, 10.0); }
    }

    public record Finding(Severity severity, String code, String subject, String detail) {
        public Finding { Objects.requireNonNull(severity); Objects.requireNonNull(code);
            Objects.requireNonNull(subject); Objects.requireNonNull(detail); }
    }
    public record ClassEvidence(int channel, String label, int train, int validation, int test) {}
    public record Report(long revision, String sourceSha256, String mappingSha256,
                         int images, int approvedImages, int trainImages, int validationImages,
                         int testImages, int skippedImages, int pendingRegions,
                         List<ClassEvidence> classes, List<Finding> findings) {
        public Report {
            classes=List.copyOf(classes); findings=List.copyOf(findings);
        }
        public long blocking() { return findings.stream().filter(f -> f.severity()==Severity.BLOCK).count(); }
        public long reviewRequired() { return findings.stream().filter(f -> f.severity()==Severity.REVIEW).count(); }
        public Verdict verdict() {return blocking()>0 ? Verdict.BLOCKED : reviewRequired()>0 ? Verdict.REVIEW_REQUIRED : Verdict.READY;}
        /** No unreviewed or weakly supported dataset is published through checked training entry points. */
        public void requireReady() {
            if(verdict()!=Verdict.READY) throw new IllegalStateException(
                    "YOLOX dataset quality gate="+verdict()+"; block="+blocking()+" review="+reviewRequired());
        }
        /** Stable UTF-8 audit with source/class-map digests, NEVER an approval. */
        public String auditTsv() {
            StringBuilder out=new StringBuilder("KAI-GENERAL-YOLOX-QUALITY-1\n")
                    .append("SOURCE\t").append(revision).append('\t').append(sourceSha256).append('\n')
                    .append("CLASSES\t").append(mappingSha256).append('\n')
                    .append("VERDICT\t").append(verdict()).append('\n')
                    .append("IMAGES\t").append(images).append('\t').append(approvedImages).append('\t')
                    .append(trainImages).append('\t').append(validationImages).append('\t')
                    .append(testImages).append('\t').append(skippedImages).append('\n')
                    .append("PENDING\t").append(pendingRegions).append('\n');
            for(ClassEvidence c:classes)out.append("CATEGORY\t").append(c.channel()).append('\t')
                    .append(escape(c.label())).append('\t').append(c.train()).append('\t')
                    .append(c.validation()).append('\t').append(c.test()).append('\n');
            for(Finding f:findings)out.append("ISSUE\t").append(f.severity()).append('\t')
                    .append(f.code()).append('\t').append(escape(f.subject())).append('\t')
                    .append(escape(f.detail())).append('\n');
            return out.toString();
        }
    }

    private static String escape(String s) { return s.replace("\\", "\\\\").replace("\t","\\t")
            .replace("\r","\\r").replace("\n","\\n"); }
    private static void add(List<Finding> issues, Severity severity,String code,String key,String explanation) {
        issues.add(new Finding(severity,code,key,explanation));
    }

    /** Does not mutate the learning repository or approve unknown/SKU candidate regions. */
    public static Report evaluate(KAIVisualLearningRepository repository, long revision,
                                  ClassMap map, Policy policy, Thresholds thresholds) throws IOException {
        Objects.requireNonNull(repository); Objects.requireNonNull(map); Objects.requireNonNull(policy);
        Objects.requireNonNull(thresholds);
        if(revision<=0) throw new IllegalArgumentException("Committed revision required");
        Snapshot data=repository.revision(revision);
        // Detect tampering of any photograph, even images excluded from training.
        repository.verifyAssets(data);
        String sourceHash=sha256(Files.readAllBytes(repository.root().resolve("versions")
                .resolve(String.format(Locale.ROOT,"v%09d",revision)).resolve("manifest.tsv")));
        Map<String,Integer> channel=map.sourceToIndex();
        Set<String> registered=new HashSet<>();
        for(Category category:data.categories())registered.add(category.id());
        List<Finding> findings=new ArrayList<>();
        for(String category:channel.keySet())if(!registered.contains(category))
            add(findings,Severity.BLOCK,"STALE_CLASS_MAP",category,"Mapping refers to a removed category");
        Map<String,Sample> samples=new HashMap<>();
        for(Sample s:data.samples())samples.put(s.id(),s);
        Set<String> synthetics=new HashSet<>();
        for(SceneLink link:data.sceneLinks())synthetics.add(link.sceneImageId());
        Map<String,SourceLink> links=new HashMap<>();
        for(SourceLink link:data.sourceLinks()) links.put(link.imageId(),link);
        Map<String,Split> shaSplits=new HashMap<>(), groupSplits=new HashMap<>(), marqoSplits=new HashMap<>();
        Map<Integer,int[]> counts=new LinkedHashMap<>();
        for(int i=0;i<map.classes().size();i++)counts.put(i,new int[3]);
        int approved=0, skipped=0,train=0,validation=0,test=0;
        Set<String> pendingImages=new HashSet<>();
        for(RegionProposal p:data.proposals())pendingImages.add(p.imageId());
        for(Sample s:data.samples()) {
            if(s.review()!=Review.APPROVED || s.split()==Split.UNASSIGNED ||
                    (synthetics.contains(s.id())&&!policy.includeSyntheticTrain())) {skipped++;continue;}
            approved++;
            if(s.split()==Split.TRAIN)train++; else if(s.split()==Split.VALIDATION)validation++;else test++;
            if(pendingImages.contains(s.id()))
                add(findings,Severity.BLOCK,"PENDING_IN_APPROVED",s.id(),"Unresolved proposals in a training image");
            if(synthetics.contains(s.id())&&s.split()!=Split.TRAIN)
                add(findings,Severity.BLOCK,"SYNTHETIC_HOLDOUT",s.id(),"Synthetic scenes cannot be independent holdouts");
            checkSplit(shaSplits,s.sha256(),s.split(),findings,"DUPLICATE_IMAGE_SPLIT",s.id());
            if(!s.groupId().isBlank())checkSplit(groupSplits,s.groupId(),s.split(),findings,"GROUP_LEAKAGE",s.id());
            SourceLink link=links.get(s.id());
            if(link!=null) {
                if(!link.imageSha256().equals(s.sha256()))
                    add(findings,Severity.BLOCK,"STALE_MARQO_IMAGE",s.id(),"Source reference has different image digest");
                String key=link.modelId()+"/"+link.sku()+"/"+link.referenceSampleId();
                checkSplit(marqoSplits,key,s.split(),findings,"MARQO_REFERENCE_LEAKAGE",s.id());
            }
            Set<String> boxIds=new HashSet<>(); int mapped=0;
            List<Box> earlierBoxes=new ArrayList<>();
            for(Box b:s.boxes()) {
                for(Box earlier:earlierBoxes) {
                    if(iou(b,earlier)>=0.95)
                        add(findings,Severity.REVIEW,
                                b.categoryId().equals(earlier.categoryId()) ? "OVERLAPPING_ANNOTATIONS" : "CONFLICTING_ANNOTATIONS",
                                s.id(),earlier.id()+" / "+b.id()+" should be reviewed");
                }
                earlierBoxes.add(b);
                if(!boxIds.add(b.id()))add(findings,Severity.BLOCK,"DUPLICATE_BOX_ID",s.id(),b.id());
                if(!registered.contains(b.categoryId()))
                    add(findings,Severity.BLOCK,"UNKNOWN_CATEGORY",s.id(),b.categoryId());
                Integer index=channel.get(b.categoryId());
                if(index==null){if(policy.strictClassCoverage())
                    add(findings,Severity.BLOCK,"UNMAPPED_CLASS",s.id(),b.categoryId());continue;}
                mapped++;
                if(b.x()+b.width()>s.width()+1e-9 || b.y()+b.height()>s.height()+1e-9)
                    add(findings,Severity.BLOCK,"OUT_OF_IMAGE",s.id(),b.id()+" exceeds image boundaries");
                else if(b.width()*b.height()<thresholds.minimumBoxAreaPx())
                    add(findings,Severity.REVIEW,"TINY_BOX",s.id(),b.id()+" has too few pixels for robust supervision");
                counts.get(index)[s.split()==Split.TRAIN ? 0 : s.split()==Split.VALIDATION ? 1 : 2]++;
            }
            if(mapped==0)add(findings,Severity.BLOCK,"NO_SUPERVISION",s.id(),"Approved image has no mapped boxes");
        }
        if(train==0)add(findings,Severity.BLOCK,"NO_TRAIN_IMAGES","TRAIN","No approved training images");
        if(policy.requireValidation()&&validation==0)
            add(findings,Severity.BLOCK,"NO_VALIDATION_IMAGES","VALIDATION","Validation partition required");
        if(policy.requireTest()&&test==0)
            add(findings,Severity.BLOCK,"NO_TEST_IMAGES","TEST","Test partition required");
        int low=Integer.MAX_VALUE, high=0;
        List<ClassEvidence> classEvidence=new ArrayList<>();
        for(int i=0;i<map.classes().size();i++) {
            int[] c=counts.get(i);String name=map.classes().get(i).label();
            classEvidence.add(new ClassEvidence(i,name,c[0],c[1],c[2]));
            if(c[0]<thresholds.minTrainPerClass())
                add(findings,Severity.REVIEW,"FEW_TRAIN_EXAMPLES",name,
                        "TRAIN boxes="+c[0]+" minimum="+thresholds.minTrainPerClass());
            if(policy.requireValidation() && c[1]<thresholds.minValidationPerClass())
                add(findings,Severity.REVIEW,"FEW_VALIDATION_EXAMPLES",name,
                        "VALIDATION boxes="+c[1]+" minimum="+thresholds.minValidationPerClass());
            if(c[0]>0){low=Math.min(low,c[0]);high=Math.max(high,c[0]);}
        }
        if(low!=Integer.MAX_VALUE && high>(double)low*thresholds.imbalanceRatio())
            add(findings,Severity.REVIEW,"CLASS_IMBALANCE","TRAIN",
                    "Largest/smallest represented class ratio exceeds "+thresholds.imbalanceRatio());
        findings.sort(Comparator.comparing((Finding f)->f.severity().ordinal())
                .thenComparing(Finding::code).thenComparing(Finding::subject));
        // Report captures exact repository and mapping contents; checked export must use the same snapshot.
        // Match the exact canonical serialized class map digest used by the iter8 exporter.
        StringBuilder mappingText=new StringBuilder("KAI-YOLOX-CLASS-MAP-1\n");
        for(var c:map.classes()) {
            mappingText.append("CLASS\t").append(c.index()).append('\t').append(b64(c.label()));
            for(String id:c.categoryIds())mappingText.append('\t').append(b64(id));
            mappingText.append('\n');
        }
        return new Report(revision,sourceHash,sha256(mappingText.toString().getBytes(StandardCharsets.UTF_8)),
                data.samples().size(),approved,train,validation,test,skipped,data.proposals().size(),
                classEvidence,findings);
    }
    private static void checkSplit(Map<String,Split> seen,String key,Split split,List<Finding> findings,
                                   String code,String id) {
        Split old=seen.putIfAbsent(key,split);
        if(old!=null && old!=split)add(findings,Severity.BLOCK,code,id,"Reused evidence across "+old+"/"+split);
    }
    /** Optional strict path for a future trainer. Does not replace the legacy export entry point. */
    public static KAIVisualLearningGeneralTrainingDataset.Result prepareWhenReady(
            KAIVisualLearningRepository repository,long revision,ClassMap map,ClassMap previous,
            Policy policy,Thresholds thresholds,Path destination) throws IOException {
        if(previous!=null)KAIVisualLearningMulticlassDataset.requireAppendOnly(previous,map);
        Report check=evaluate(repository,revision,map,policy,thresholds);
        check.requireReady();
        return KAIVisualLearningGeneralTrainingDataset.prepare(
                repository,revision,map,previous,policy,destination);
    }
    /** Write audit without overwriting previous reports, outside the mutable repository. */
    public static void saveAudit(Report report,Path reportFile,Path repositoryRoot) throws IOException {
        Objects.requireNonNull(report);Objects.requireNonNull(reportFile);Objects.requireNonNull(repositoryRoot);
        Path out=reportFile.toAbsolutePath().normalize();
        if(out.startsWith(repositoryRoot.toAbsolutePath().normalize()))
            throw new IllegalArgumentException("Audit cannot be saved inside the repository");
        if(Files.isSymbolicLink(out.getParent())||Files.exists(out,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Audit target must be new and outside repository");
        Files.writeString(out,report.auditTsv(),StandardCharsets.UTF_8,java.nio.file.StandardOpenOption.CREATE_NEW);
    }
    private static String b64(String value) {
        return Base64.getUrlEncoder().withoutPadding().encodeToString(value.getBytes(StandardCharsets.UTF_8));
    }
    private static double iou(Box a,Box b) {
        double w=Math.max(0,Math.min(a.x()+a.width(),b.x()+b.width())-Math.max(a.x(),b.x()));
        double h=Math.max(0,Math.min(a.y()+a.height(),b.y()+b.height())-Math.max(a.y(),b.y()));
        double intersection=w*h;
        return intersection<=0 ? 0 : intersection/(a.width()*a.height()+b.width()*b.height()-intersection);
    }
    private static String sha256(byte[] bytes) {
        try {byte[] hash=MessageDigest.getInstance("SHA-256").digest(bytes);
            StringBuilder b=new StringBuilder(64);
            for(byte c:hash)b.append(Character.forDigit((c>>>4)&15,16)).append(Character.forDigit(c&15,16));
            return b.toString();
        } catch(NoSuchAlgorithmException ex) {throw new AssertionError(ex);}
    }
}
