package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralDatasetQualityGate.Thresholds;
import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralMultiviewPreparation.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.ClassMap;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.Policy;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;

/**
 * Iteration 11/18. Conservative, read-only supervision audit for approved general YOLOX images.
 * Uses exactly the source revision and frozen class map accepted by iteration 9 and 10.
 * Weights are ADVISORY training metadata, not labels, detector probabilities or model updates.
 * No synthetic images, additional annotations, automatic approvals or SKU-as-class mapping.
 */
public final class KAIVisualLearningGeneralSupervisionBalance {
    private KAIVisualLearningGeneralSupervisionBalance() {}

    public enum Severity { BLOCK, REVIEW }
    public enum Verdict { BLOCKED, REVIEW_REQUIRED, READY }
    public record Requirements(double maximumSkuShare, double maximumViewShare,
                               double maximumSessionShare, double maximumCategoryRatio,
                               double maxAdvisoryWeight) {
        public Requirements {
            if(!Double.isFinite(maximumSkuShare) || maximumSkuShare<=0.5 || maximumSkuShare>1 ||
               !Double.isFinite(maximumViewShare) || maximumViewShare<=0.5 || maximumViewShare>1 ||
               !Double.isFinite(maximumSessionShare) || maximumSessionShare<=0.5 || maximumSessionShare>1 ||
               !Double.isFinite(maximumCategoryRatio) || maximumCategoryRatio<1 ||
               !Double.isFinite(maxAdvisoryWeight) || maxAdvisoryWeight<1 || maxAdvisoryWeight>10)
                throw new IllegalArgumentException("Invalid supervision balance requirements");
        }
        public static Requirements conservative() { return new Requirements(.85,.80,.80,5.0,4.0); }
    }
    public record Finding(Severity severity,String code,String subject,String detail) {}
    public record CategoryStats(int classChannel,String label,int trainBoxes,int trainImages,
                                int catalogSkus,int explicitViews,int independentSessions) {}
    public record SampleWeight(String imageId,String imageSha256,String categoryId,
                               int channel,String sku,String view,String captureSession,
                               double advisoryWeight) {}
    public record Plan(long revision,String sourceSha256,String mappingSha256,String multiviewSha256,
                       List<CategoryStats> categories,List<SampleWeight> samples,List<Finding> findings,
                       String scheduleSha256) {
        public Plan { categories=List.copyOf(categories);samples=List.copyOf(samples);findings=List.copyOf(findings); }
        public Verdict verdict() {
            return findings.stream().anyMatch(f->f.severity()==Severity.BLOCK) ? Verdict.BLOCKED
                    : findings.isEmpty() ? Verdict.READY : Verdict.REVIEW_REQUIRED;
        }
        public void requireReady() {
            if(verdict()!=Verdict.READY)
                throw new IllegalStateException("General YOLOX supervision="+verdict()+" issues="+findings.size());
        }
        public String scheduleTsv() {
            StringBuilder out=new StringBuilder("KAI-YOLOX-MARQO-SUPERVISION-1\n")
                    .append("SOURCE\t").append(revision).append('\t').append(sourceSha256).append('\n')
                    .append("CLASSES\t").append(mappingSha256).append('\n')
                    .append("MULTIVIEW\t").append(multiviewSha256).append('\n');
            for(SampleWeight w:samples) out.append("SAMPLE\t").append(enc(w.imageId())).append('\t')
                    .append(w.imageSha256()).append('\t').append(w.channel()).append('\t')
                    .append(enc(w.categoryId())).append('\t').append(enc(w.sku())).append('\t')
                    .append(enc(w.view())).append('\t').append(enc(w.captureSession())).append('\t')
                    .append(String.format(Locale.ROOT,"%.6f",w.advisoryWeight())).append('\n');
            return out.toString();
        }
        public String auditTsv() {
            StringBuilder out=new StringBuilder("KAI-YOLOX-MARQO-SUPERVISION-QUALITY-1\n")
                    .append("SOURCE\t").append(revision).append('\t').append(sourceSha256).append('\n')
                    .append("CLASSES\t").append(mappingSha256).append('\n')
                    .append("MULTIVIEW\t").append(multiviewSha256).append('\n')
                    .append("SCHEDULE\t").append(scheduleSha256).append('\n')
                    .append("VERDICT\t").append(verdict()).append('\n');
            for(CategoryStats c:categories)out.append("CLASS\t").append(c.classChannel())
                    .append('\t').append(enc(c.label())).append('\t').append(c.trainBoxes())
                    .append('\t').append(c.trainImages()).append('\t').append(c.catalogSkus())
                    .append('\t').append(c.explicitViews()).append('\t').append(c.independentSessions()).append('\n');
            for(Finding f:findings)out.append("ISSUE\t").append(f.severity()).append('\t')
                    .append(f.code()).append('\t').append(enc(f.subject())).append('\t')
                    .append(enc(f.detail())).append('\n');
            return out.toString();
        }
    }
    public record Result(Path destination,long revision,String bundleSha256,String scheduleSha256,
                         int sampleChannels,int categories) {}

    private static String enc(String value) {return Base64.getUrlEncoder().withoutPadding()
            .encodeToString(value.getBytes(StandardCharsets.UTF_8));}
    private static String sha(byte[] input) {
        try {
            StringBuilder b=new StringBuilder(64);
            for(byte x:MessageDigest.getInstance("SHA-256").digest(input))
                b.append(Character.forDigit((x>>4)&15,16)).append(Character.forDigit(x&15,16));
            return b.toString();
        }catch(NoSuchAlgorithmException e){throw new AssertionError(e);}
    }
    private static String sha(String text){return sha(text.getBytes(StandardCharsets.UTF_8));}
    private static void issue(List<Finding> findings,Severity severity,String code,String key,String detail) {
        findings.add(new Finding(severity,code,key,detail));
    }

    /** No repository writes. A human decision remains authoritative for boxes and SKU references. */
    public static Plan assess(KAIVisualLearningRepository repository,long revision,
                              ClassMap map,Policy policy,Thresholds qualityThresholds,
                              KAIVisualLearningGeneralMultiviewPreparation.Requirements viewRequirements,
                              List<ViewEvidence> evidence,Requirements requirements) throws IOException {
        Objects.requireNonNull(repository);Objects.requireNonNull(map);Objects.requireNonNull(policy);
        Objects.requireNonNull(qualityThresholds);Objects.requireNonNull(viewRequirements);
        Objects.requireNonNull(evidence);Objects.requireNonNull(requirements);
        var quality=KAIVisualLearningGeneralDatasetQualityGate.evaluate(repository,revision,map,policy,qualityThresholds);
        var multiview=KAIVisualLearningGeneralMultiviewPreparation.assess(repository,revision,map,policy,viewRequirements,evidence);
        List<Finding> findings=new ArrayList<>();
        for(var f:quality.findings())issue(findings,f.severity()==KAIVisualLearningGeneralDatasetQualityGate.Severity.BLOCK
                ?Severity.BLOCK:Severity.REVIEW,"QUALITY_"+f.code(),f.subject(),f.detail());
        for(var f:multiview.issues())issue(findings,f.severity()==KAIVisualLearningGeneralMultiviewPreparation.Severity.BLOCK
                ?Severity.BLOCK:Severity.REVIEW,"MULTIVIEW_"+f.code(),f.subject(),f.detail());
        if(!quality.sourceSha256().equals(multiview.sourceSha256()) ||
                !quality.mappingSha256().equals(multiview.mappingSha256()))
            issue(findings,Severity.BLOCK,"EVIDENCE_REVISION_MISMATCH","dataset", "Quality and multiview snapshots differ");

        Snapshot snapshot=repository.revision(revision);
        Map<String,Entry> linked=new HashMap<>();
        for(Entry e:multiview.entries())linked.put(e.imageId(),e);
        Set<String> synthetic=new HashSet<>();
        for(SceneLink scene:snapshot.sceneLinks()) synthetic.add(scene.sceneImageId());
        Map<String,Integer> channels=map.sourceToIndex();
        Map<Integer,Integer> counts=new HashMap<>();
        Map<Integer,Set<String>> imageIds=new HashMap<>(),skus=new HashMap<>(),views=new HashMap<>(),sessions=new HashMap<>();
        Map<Integer,Map<String,Integer>> skuCounts=new HashMap<>(),viewCounts=new HashMap<>(),sessionCounts=new HashMap<>();
        // One source image/class appears only once in the sampling schedule, even with multiple boxes.
        List<Sample> train=new ArrayList<>();
        for(Sample s:snapshot.samples())if(s.review()==Review.APPROVED && s.split()==Split.TRAIN &&
                (policy.includeSyntheticTrain() || !synthetic.contains(s.id())))train.add(s);
        train.sort(Comparator.comparing(Sample::id));
        for(Sample s:train) {
            Entry link=linked.get(s.id());
            Set<Integer> oncePerClass=new HashSet<>();
            for(Box b:s.boxes()) {
                Integer channel=channels.get(b.categoryId());
                if(channel==null) {issue(findings,Severity.BLOCK,"UNMAPPED_APPROVED_BOX",s.id(),b.categoryId());continue;}
                counts.merge(channel,1,Integer::sum);
                imageIds.computeIfAbsent(channel,k->new HashSet<>()).add(s.id());
                if(link!=null) {
                    String sku=link.modelId()+"/"+link.sku();
                    skus.computeIfAbsent(channel,k->new HashSet<>()).add(sku);
                    views.computeIfAbsent(channel,k->new HashSet<>()).add(link.view().name());
                    sessions.computeIfAbsent(channel,k->new HashSet<>()).add(sku+"/"+link.captureSession());
                    if(oncePerClass.add(channel)) {
                        skuCounts.computeIfAbsent(channel,k->new HashMap<>()).merge(sku,1,Integer::sum);
                        viewCounts.computeIfAbsent(channel,k->new HashMap<>()).merge(link.view().name(),1,Integer::sum);
                        sessionCounts.computeIfAbsent(channel,k->new HashMap<>()).merge(sku+"/"+link.captureSession(),1,Integer::sum);
                    }
                }
            }
        }
        int max=counts.values().stream().mapToInt(Integer::intValue).max().orElse(0);
        int min=counts.values().stream().mapToInt(Integer::intValue).filter(c->c>0).min().orElse(0);
        if(min>0 && max>min*requirements.maximumCategoryRatio())
            issue(findings,Severity.REVIEW,"CATEGORY_BALANCE","TRAIN", "Maximum/minimum TRAIN box ratio="+((double)max/min));
        List<CategoryStats> categoryStats=new ArrayList<>();
        for(var cls:map.classes()) {
            int channel=cls.index();
            categoryStats.add(new CategoryStats(channel,cls.label(),counts.getOrDefault(channel,0),
                    imageIds.getOrDefault(channel,Set.of()).size(),skus.getOrDefault(channel,Set.of()).size(),
                    views.getOrDefault(channel,Set.of()).size(),sessions.getOrDefault(channel,Set.of()).size()));
            String subject="class:"+channel+":"+cls.label();
            checkDominance(findings,"SKU_DOMINANCE",subject,skuCounts.get(channel),requirements.maximumSkuShare(),true);
            checkDominance(findings,"VIEW_DOMINANCE",subject,viewCounts.get(channel),requirements.maximumViewShare(),false);
            checkDominance(findings,"SESSION_DOMINANCE",subject,sessionCounts.get(channel),requirements.maximumSessionShare(),false);
        }
        List<SampleWeight> weights=new ArrayList<>();
        for(Sample s:train) {
            Entry link=linked.get(s.id());
            Set<Integer> emitted=new HashSet<>();
            for(Box b:s.boxes()) {
                Integer channel=channels.get(b.categoryId());
                if(channel==null || !emitted.add(channel))continue;
                double classRatio=counts.get(channel)==null||counts.get(channel)==0 ? 1 :
                        (double)max/counts.get(channel);
                double weight=Math.min(requirements.maxAdvisoryWeight(),Math.max(1,classRatio));
                // This optional numeric suggestion is not applied by the current YOLOX inferencer/trainer.
                weights.add(new SampleWeight(s.id(),s.sha256(),b.categoryId(),channel,
                        link==null?"":link.sku(),link==null?"UNSPECIFIED":link.view().name(),
                        link==null?"":link.captureSession(),weight));
            }
        }
        categoryStats.sort(Comparator.comparingInt(CategoryStats::classChannel));
        weights.sort(Comparator.comparing(SampleWeight::imageId).thenComparingInt(SampleWeight::channel));
        findings.sort(Comparator.comparing(Finding::severity).thenComparing(Finding::code)
                .thenComparing(Finding::subject).thenComparing(Finding::detail));
        Plan preliminary=new Plan(revision,quality.sourceSha256(),quality.mappingSha256(),
                multiview.evidenceSha256(),categoryStats,weights,findings,"");
        return new Plan(revision,quality.sourceSha256(),quality.mappingSha256(),
                multiview.evidenceSha256(),categoryStats,weights,findings,sha(preliminary.scheduleTsv()));
    }

    private static void checkDominance(List<Finding> findings,String code,String subject,
                                       Map<String,Integer> counts,double threshold,boolean needsMultiple) {
        if(counts==null || counts.isEmpty() || (needsMultiple && counts.size()<2))return;
        if(counts.size()<2)return; // Single known view/session is handled by mandatory multiview gate.
        int total=counts.values().stream().mapToInt(Integer::intValue).sum();
        int high=counts.values().stream().mapToInt(Integer::intValue).max().orElse(0);
        if(total>0 && (double)high/total > threshold)
            issue(findings,Severity.REVIEW,code,subject,"Largest evidence group="+high+"/"+total);
    }

    /** Strict opt-in publication: retains reviewed YOLO/COCO data and adds advisory supervision only. */
    public static Result prepareWhenReady(KAIVisualLearningRepository repository,long revision,
            ClassMap mapping,ClassMap previous,Policy policy,Thresholds qualityThresholds,
            KAIVisualLearningGeneralMultiviewPreparation.Requirements viewRequirements,
            List<ViewEvidence> evidence,Requirements requirements,Path destination) throws IOException {
        Objects.requireNonNull(destination);
        Path target=destination.toAbsolutePath().normalize(), parent=target.getParent();
        if(parent==null || target.startsWith(repository.root().toAbsolutePath().normalize()) ||
                Files.isSymbolicLink(parent) || !Files.isDirectory(parent,LinkOption.NOFOLLOW_LINKS) ||
                Files.exists(target,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Output must be new and outside the learning repository");
        if(previous!=null)KAIVisualLearningMulticlassDataset.requireAppendOnly(previous,mapping);
        Plan plan=assess(repository,revision,mapping,policy,qualityThresholds,viewRequirements,evidence,requirements);
        plan.requireReady();
        Path stage=Files.createTempDirectory(parent,".kai-supervision-");
        try {
            Path bundle=stage.resolve("dataset");
            var base=KAIVisualLearningGeneralMultiviewPreparation.prepareWhenReady(repository,revision,
                    mapping,previous,policy,qualityThresholds,viewRequirements,evidence,bundle);
            Plan again=assess(repository,revision,mapping,policy,qualityThresholds,viewRequirements,evidence,requirements);
            if(!again.equals(plan))throw new IOException("Repository or evidence changed during export");
            Path layer=bundle.resolve("supervision");Files.createDirectory(layer);
            Files.writeString(layer.resolve("schedule.tsv"),plan.scheduleTsv(),StandardCharsets.UTF_8);
            Files.writeString(layer.resolve("quality.tsv"),plan.auditTsv(),StandardCharsets.UTF_8);
            String qualitySha=sha(Files.readAllBytes(layer.resolve("quality.tsv")));
            Path manifest=bundle.resolve("bundle-manifest.tsv");
            String text=Files.readString(manifest,StandardCharsets.UTF_8)+
                    "MULTIVIEW_BUNDLE\t"+base.bundleSha256()+"\n"+
                    "SUPERVISION\t"+plan.scheduleSha256()+"\n"+
                    "SUPERVISION_QUALITY\t"+qualitySha+"\n";
            Files.writeString(manifest,text,StandardCharsets.UTF_8);
            String digest=sha(text);
            Files.writeString(bundle.resolve("bundle.sha256"),digest+"\n",StandardCharsets.UTF_8);
            if(Files.exists(target,LinkOption.NOFOLLOW_LINKS))throw new IOException("Output appeared during export");
            try{Files.move(bundle,target,StandardCopyOption.ATOMIC_MOVE);}
            catch(AtomicMoveNotSupportedException ex){Files.move(bundle,target);}
            return new Result(target,revision,digest,plan.scheduleSha256(),plan.samples().size(),plan.categories().size());
        }finally{delete(stage);}
    }
    private static void delete(Path root) throws IOException {
        if(!Files.exists(root,LinkOption.NOFOLLOW_LINKS))return;
        try(var walk=Files.walk(root)) {
            for(Path p:walk.sorted(Comparator.reverseOrder()).toList())Files.deleteIfExists(p);
        }
    }
}
