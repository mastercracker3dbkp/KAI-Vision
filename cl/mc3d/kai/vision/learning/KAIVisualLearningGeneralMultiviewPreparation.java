package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningGeneralDatasetQualityGate.Thresholds;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.ClassMap;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.Policy;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Iteration 10/18: explicit multi-view/capture-session evidence for reviewed
 * YOLOX datasets. A Marqo SKU is retrieval provenance, NOT a detector class.
 * No views, labels, annotation approvals, or model weights are inferred/altered.
 * One immutable snapshot and a frozen append-only class map underpin each plan.
 */
public final class KAIVisualLearningGeneralMultiviewPreparation {
    private KAIVisualLearningGeneralMultiviewPreparation() {}
    public enum View { FRONT, REAR, LEFT, RIGHT, TOP, BOTTOM, OBLIQUE, UNKNOWN }
    public enum Severity { BLOCK, REVIEW }
    public enum Verdict { BLOCKED, REVIEW_REQUIRED, READY }

    private static void id(String text, String field) {
        if (text == null || !text.matches("[A-Za-z0-9][A-Za-z0-9._-]{0,95}"))
            throw new IllegalArgumentException("Invalid " + field);
    }
    /** View and session are operator- or acquisition-provided; NEVER guessed from SKU or filename. */
    public record ViewEvidence(String imageId, View view, String cameraId, String captureSession) {
        public ViewEvidence {
            id(imageId, "imageId"); Objects.requireNonNull(view, "view");
            id(cameraId, "cameraId"); id(captureSession, "captureSession");
        }
    }
    public record Requirements(int trainViewsPerSku, int independentTrainSessions,
                               int validationSamplesPerSku) {
        public Requirements {
            if (trainViewsPerSku < 1 || independentTrainSessions < 1 || validationSamplesPerSku < 0)
                throw new IllegalArgumentException("Invalid multiview requirements");
        }
        public static Requirements conservative() { return new Requirements(2, 2, 1); }
    }
    public record Issue(Severity severity, String code, String subject, String detail) {
        public Issue { Objects.requireNonNull(severity); Objects.requireNonNull(code);
            Objects.requireNonNull(subject); Objects.requireNonNull(detail); }
    }
    public record Entry(String imageId, String imageSha256, String categoryId,
                        String sku, String referenceId, String modelId,
                        String checkpointSha256, String catalogSha256, long catalogVersion,
                        Split split, View view, String cameraId, String captureSession,
                        String groupId, int approvedBoxes) {}
    public record SkuCoverage(String modelId, String sku, int trainImages,
                              int validationImages, int testImages, int trainViews,
                              int trainSessions) {}
    public record Plan(long revision, String sourceSha256, String mappingSha256,
                       List<Entry> entries, List<SkuCoverage> coverage, List<Issue> issues,
                       String evidenceSha256) {
        public Plan { entries=List.copyOf(entries);coverage=List.copyOf(coverage);issues=List.copyOf(issues); }
        public Verdict verdict() {
            return issues.stream().anyMatch(i->i.severity()==Severity.BLOCK) ? Verdict.BLOCKED
                    : issues.isEmpty() ? Verdict.READY : Verdict.REVIEW_REQUIRED;
        }
        public void requireReady() {
            if (verdict()!=Verdict.READY) throw new IllegalStateException("Multiview quality="+verdict()
                    +" issues="+issues.size());
        }
        public String viewsTsv() {
            StringBuilder b=new StringBuilder("KAI-YOLOX-MARQO-MULTIVIEW-1\n")
                    .append("SOURCE\t").append(revision).append('\t').append(sourceSha256).append('\n')
                    .append("CLASSES\t").append(mappingSha256).append('\n');
            for(Entry e:entries) b.append("VIEW\t").append(encode(e.imageId())).append('\t')
                    .append(e.imageSha256()).append('\t').append(encode(e.categoryId())).append('\t')
                    .append(encode(e.sku())).append('\t').append(encode(e.referenceId())).append('\t')
                    .append(encode(e.modelId())).append('\t').append(e.checkpointSha256()).append('\t')
                    .append(e.catalogSha256()).append('\t').append(e.catalogVersion()).append('\t')
                    .append(e.split()).append('\t').append(e.view()).append('\t')
                    .append(encode(e.cameraId())).append('\t').append(encode(e.captureSession())).append('\t')
                    .append(encode(e.groupId())).append('\t').append(e.approvedBoxes()).append('\n');
            return b.toString();
        }
        public String qualityTsv() {
            StringBuilder b=new StringBuilder("KAI-YOLOX-MULTIVIEW-QUALITY-1\n")
                    .append("SOURCE\t").append(revision).append('\t').append(sourceSha256).append('\n')
                    .append("CLASSES\t").append(mappingSha256).append('\n')
                    .append("EVIDENCE\t").append(evidenceSha256).append('\n')
                    .append("VERDICT\t").append(verdict()).append('\n');
            for(SkuCoverage c:coverage) b.append("SKU\t").append(encode(c.modelId()))
                    .append('\t').append(encode(c.sku())).append('\t').append(c.trainImages())
                    .append('\t').append(c.validationImages()).append('\t').append(c.testImages())
                    .append('\t').append(c.trainViews()).append('\t').append(c.trainSessions()).append('\n');
            for(Issue issue:issues) b.append("ISSUE\t").append(issue.severity()).append('\t')
                    .append(issue.code()).append('\t').append(encode(issue.subject()))
                    .append('\t').append(encode(issue.detail())).append('\n');
            return b.toString();
        }
    }
    public record Result(Path location, long revision, String bundleSha256, String multiviewSha256,
                         int linkedImages, int skus) {}

    private static String encode(String raw) {return Base64.getUrlEncoder().withoutPadding()
            .encodeToString(raw.getBytes(StandardCharsets.UTF_8));}
    private static String hash(byte[] bytes) {
        try {StringBuilder out=new StringBuilder(64);
            for(byte x:MessageDigest.getInstance("SHA-256").digest(bytes)) {
                out.append(Character.forDigit((x>>>4)&15,16));out.append(Character.forDigit(x&15,16));
            } return out.toString();
        }catch(NoSuchAlgorithmException ex){throw new AssertionError(ex);}
    }
    private static String hash(String value) {return hash(value.getBytes(StandardCharsets.UTF_8));}
    private static void add(List<Issue> list,Severity level,String code,String subject,String detail) {
        list.add(new Issue(level,code,subject,detail));
    }

    /** Read-only preflight. Every listed view must be explicit, independently sourced and linked to an approved image. */
    public static Plan assess(KAIVisualLearningRepository repository,long revision,
                              ClassMap map,Policy policy,Requirements requirements,
                              List<ViewEvidence> supplied) throws IOException {
        Objects.requireNonNull(repository);Objects.requireNonNull(map);Objects.requireNonNull(policy);
        Objects.requireNonNull(requirements);Objects.requireNonNull(supplied);
        if(revision<=0)throw new IllegalArgumentException("Committed revision required");
        Snapshot snapshot=repository.revision(revision);
        repository.verifyAssets(snapshot);
        Map<String,Sample> samples=new HashMap<>();
        for(Sample s:snapshot.samples())samples.put(s.id(),s);
        Map<String,SourceLink> sourceLinks=new HashMap<>();
        for(SourceLink s:snapshot.sourceLinks())sourceLinks.put(s.imageId(),s);
        Map<String,ViewEvidence> views=new HashMap<>();
        List<Issue> issues=new ArrayList<>();
        for(ViewEvidence v:supplied) {
            Objects.requireNonNull(v,"view evidence");
            if(views.putIfAbsent(v.imageId(),v)!=null)
                add(issues,Severity.BLOCK,"DUPLICATE_VIEW_EVIDENCE",v.imageId(),"Multiple view labels supplied");
            if(!samples.containsKey(v.imageId()))
                add(issues,Severity.BLOCK,"UNKNOWN_VIEW_IMAGE",v.imageId(),"No such immutable repository sample");
        }
        Set<String> synthetics=new HashSet<>();
        for(SceneLink s:snapshot.sceneLinks())synthetics.add(s.sceneImageId());
        List<Sample> selected=new ArrayList<>();
        for(Sample s:snapshot.samples()) if(s.review()==Review.APPROVED && s.split()!=Split.UNASSIGNED
                && (policy.includeSyntheticTrain() || !synthetics.contains(s.id()))) selected.add(s);
        selected.sort(Comparator.comparing(Sample::id));
        List<Entry> entries=new ArrayList<>();
        Map<String,Split> sessionSplits=new HashMap<>(), imageSplits=new HashMap<>(), referenceSplits=new HashMap<>();
        for(Sample s:selected) {
            SourceLink source=sourceLinks.get(s.id());
            if(source==null)continue; // Standard (non-Marqo) training images are not relabeled.
            ViewEvidence view=views.get(s.id());
            if(view==null) {add(issues,Severity.REVIEW,"MISSING_EXPLICIT_VIEW",s.id(),
                    "Specify camera, view and independent capture session"); continue;}
            if(view.view()==View.UNKNOWN)add(issues,Severity.REVIEW,"UNKNOWN_VIEW",s.id(),
                    "No camera perspective was explicitly verified");
            if(!s.groupId().isBlank() && !s.groupId().equals(view.captureSession()))
                add(issues,Severity.BLOCK,"CAPTURE_GROUP_MISMATCH",s.id(),
                        "Capture session must agree with the repository split group");
            if(!source.imageSha256().equals(s.sha256()))
                add(issues,Severity.BLOCK,"STALE_MARQO_IMAGE",s.id(),"Marqo reference SHA-256 differs");
            String skuKey=source.modelId()+"\u001f"+source.sku();
            String sessionKey=skuKey+"\u001f"+view.captureSession();
            checkSplit(sessionSplits,sessionKey,s.split(),issues,"CAPTURE_SESSION_LEAKAGE",s.id());
            checkSplit(imageSplits,s.sha256(),s.split(),issues,"DUPLICATE_IMAGE_SPLIT",s.id());
            String refKey=skuKey+"\u001f"+source.referenceSampleId();
            checkSplit(referenceSplits,refKey,s.split(),issues,"MARQO_REFERENCE_LEAKAGE",s.id());
            for(Box b:s.boxes()) if(!map.sourceToIndex().containsKey(b.categoryId()))
                add(issues,Severity.BLOCK,"UNMAPPED_APPROVED_CATEGORY",s.id(),b.categoryId());
            entries.add(new Entry(s.id(),s.sha256(),s.boxes().size()==1?s.boxes().get(0).categoryId():"MULTICLASS",
                    source.sku(),source.referenceSampleId(),source.modelId(),source.checkpointSha256(),
                    source.catalogSha256(),source.catalogVersion(),s.split(),view.view(),view.cameraId(),
                    view.captureSession(),s.groupId(),s.boxes().size()));
        }
        // An explicit view for an image not eligible for approved training cannot count toward coverage.
        Set<String> selectedIds=new HashSet<>();for(Entry e:entries)selectedIds.add(e.imageId());
        for(ViewEvidence v:views.values())if(!selectedIds.contains(v.imageId()))
            add(issues,Severity.REVIEW,"VIEW_NOT_EXPORTED",v.imageId(),
                    "View evidence is not an approved Marqo-linked image with a training split");
        Map<String,List<Entry>> grouped=new LinkedHashMap<>();
        for(Entry e:entries)grouped.computeIfAbsent(e.modelId()+"\u001f"+e.sku(),x->new ArrayList<>()).add(e);
        if(entries.isEmpty())
            add(issues,Severity.REVIEW,"NO_APPROVED_MARQO_REFERENCES","catalog",
                    "Multiview preparation needs approved, Marqo-linked image evidence");
        List<SkuCoverage> coverage=new ArrayList<>();
        for(var pair:grouped.entrySet()) {
            List<Entry> records=pair.getValue();
            Entry exemplar=records.get(0);
            int train=0,val=0,test=0;
            Set<String> checkpoints=new HashSet<>(), catalogs=new HashSet<>();
            Set<View> angles=new HashSet<>();Set<String> sessions=new HashSet<>();
            for(Entry r:records) {
                checkpoints.add(r.checkpointSha256());
                catalogs.add(r.catalogSha256());
                if(r.split()==Split.TRAIN) {train++; if(r.view()!=View.UNKNOWN)angles.add(r.view());
                    sessions.add(r.captureSession());}
                else if(r.split()==Split.VALIDATION)val++;else test++;
            }
            coverage.add(new SkuCoverage(exemplar.modelId(),exemplar.sku(),train,val,test,
                    angles.size(),sessions.size()));
            String label=exemplar.modelId()+"/"+exemplar.sku();
            if(checkpoints.size()>1 || catalogs.size()>1)
                add(issues,Severity.REVIEW,"MIXED_MARQO_MODEL_OR_CATALOG",label,
                        "Multiple catalog/model fingerprints within one SKU require review");
            if(angles.size()<requirements.trainViewsPerSku())
                add(issues,Severity.REVIEW,"INSUFFICIENT_TRAIN_VIEWS",label,
                        "Distinct explicit TRAIN views="+angles.size());
            if(sessions.size()<requirements.independentTrainSessions())
                add(issues,Severity.REVIEW,"INSUFFICIENT_TRAIN_SESSIONS",label,
                        "Independent TRAIN sessions="+sessions.size());
            if(val<requirements.validationSamplesPerSku())
                add(issues,Severity.REVIEW,"MISSING_SKU_HOLDOUT",label,
                        "VALIDATION samples="+val);
        }
        entries.sort(Comparator.comparing(Entry::imageId));
        coverage.sort(Comparator.comparing(SkuCoverage::modelId).thenComparing(SkuCoverage::sku));
        issues.sort(Comparator.comparing(Issue::severity).thenComparing(Issue::code)
                .thenComparing(Issue::subject).thenComparing(Issue::detail));
        Path manifest=repository.root().resolve("versions")
                .resolve(String.format(java.util.Locale.ROOT,"v%09d",revision)).resolve("manifest.tsv");
        String sourceHash=hash(Files.readAllBytes(manifest));
        String classHash=hash(classMapText(map));
        Plan interim=new Plan(revision,sourceHash,classHash,entries,coverage,issues,"");
        return new Plan(revision,sourceHash,classHash,entries,coverage,issues,hash(interim.viewsTsv()));
    }
    private static String classMapText(ClassMap mapping) {
        StringBuilder out=new StringBuilder("KAI-YOLOX-CLASS-MAP-1\n");
        for(var category:mapping.classes()) {
            out.append("CLASS\t").append(category.index()).append('\t').append(encode(category.label()));
            for(String id:category.categoryIds())out.append('\t').append(encode(id));
            out.append('\n');
        }
        return out.toString();
    }
    private static void checkSplit(Map<String,Split> seen,String key,Split split,List<Issue> issues,
                                   String code,String imageId) {
        Split previous=seen.putIfAbsent(key,split);
        if(previous!=null && previous!=split)
            add(issues,Severity.BLOCK,code,imageId,"Shared evidence in "+previous+" and "+split);
    }

    /** Strict opt-in bundle preparation: checked previous class map + iteration 9 + explicit multiview checks. */
    public static Result prepareWhenReady(KAIVisualLearningRepository repository,long revision,
                                          ClassMap mapping,ClassMap previous,Policy policy,
                                          Thresholds thresholds,Requirements requirements,
                                          List<ViewEvidence> views,Path destination) throws IOException {
        Objects.requireNonNull(destination);
        Path target=destination.toAbsolutePath().normalize(),parent=target.getParent();
        if(parent==null || target.startsWith(repository.root()) || Files.isSymbolicLink(parent)
                || !Files.isDirectory(parent,LinkOption.NOFOLLOW_LINKS)
                || Files.exists(target,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Multiview target must be new and outside the learning repository");
        if(previous!=null)KAIVisualLearningMulticlassDataset.requireAppendOnly(previous,mapping);
        var quality=KAIVisualLearningGeneralDatasetQualityGate.evaluate(repository,revision,mapping,policy,thresholds);
        quality.requireReady();
        Plan plan=assess(repository,revision,mapping,policy,requirements,views);
        plan.requireReady();
        if(!plan.sourceSha256().equals(quality.sourceSha256()) ||
                !plan.mappingSha256().equals(quality.mappingSha256()))
            throw new IllegalStateException("Source/map digest mismatch between quality and views");
        Path temp=Files.createTempDirectory(parent,".kai-multiview-");
        try {
            Path bundle=temp.resolve("bundle");
            var exported=KAIVisualLearningGeneralDatasetQualityGate.prepareWhenReady(
                    repository,revision,mapping,previous,policy,thresholds,bundle);
            var latest=assess(repository,revision,mapping,policy,requirements,views);
            if(!latest.equals(plan))throw new IOException("Multiview evidence changed during preparation");
            Path multiview=bundle.resolve("multiview");Files.createDirectory(multiview);
            Files.writeString(multiview.resolve("views.tsv"),plan.viewsTsv(),StandardCharsets.UTF_8);
            Files.writeString(multiview.resolve("quality.tsv"),plan.qualityTsv(),StandardCharsets.UTF_8);
            String digest=hash(Files.readAllBytes(multiview.resolve("views.tsv")));
            String qualityDigest=hash(Files.readAllBytes(multiview.resolve("quality.tsv")));
            Path manifest=bundle.resolve("bundle-manifest.tsv");
            String previousManifest=Files.readString(manifest,StandardCharsets.UTF_8);
            String updated=previousManifest+"BASE_BUNDLE\t"+exported.datasetSha256()+"\n"
                    +"MULTIVIEW\t"+digest+"\nMULTIVIEW_QUALITY\t"+qualityDigest+"\n";
            Files.writeString(manifest,updated,StandardCharsets.UTF_8);
            String finalDigest=hash(updated);
            Files.writeString(bundle.resolve("bundle.sha256"),finalDigest+"\n",StandardCharsets.UTF_8);
            if(Files.exists(target,LinkOption.NOFOLLOW_LINKS))throw new IOException("Output appeared during export");
            try{Files.move(bundle,target,StandardCopyOption.ATOMIC_MOVE);}
            catch(AtomicMoveNotSupportedException ex){Files.move(bundle,target);}
            return new Result(target,revision,finalDigest,digest,plan.entries().size(),plan.coverage().size());
        }finally {delete(temp);}
    }
    private static void delete(Path dir) throws IOException {
        if(!Files.exists(dir,LinkOption.NOFOLLOW_LINKS))return;
        try(var walk=Files.walk(dir)) {
            for(Path p:walk.sorted(Comparator.reverseOrder()).toList())Files.deleteIfExists(p);
        }
    }
}
