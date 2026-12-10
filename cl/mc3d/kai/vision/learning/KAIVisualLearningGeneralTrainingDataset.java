package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Box;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.RegionDecision;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Sample;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Snapshot;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.SourceLink;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Split;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Review;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.ClassMap;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.ExportResult;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.Policy;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.TrainingClass;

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
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Iteration 8/18: pure-Java reproducible training-data assembly for general
 * YOLOX/Marqo learning. This class NEVER trains, approves, infers or writes a
 * Marqo .kaimsku catalog. It adds COCO-format boxes and human/Marqo audit
 * records to the existing reviewed-only YOLO export.
 *
 * The output class map is a NEW model-head mapping, not the pre-trained COCO
 * vehicle detector's indices. Re-using that detector's head needs a separately
 * certified mapping and weight transfer in a later training iteration.
 */
public final class KAIVisualLearningGeneralTrainingDataset {
    private static final String MAGIC="KAI-GENERAL-YOLOX-DATASET-1";
    private KAIVisualLearningGeneralTrainingDataset() {}

    public record Result(Path location, long sourceRevision, String datasetSha256,
                         int trainImages, int validationImages, int testImages,
                         int approvedBoxes, int acceptedReviewedBoxes,
                         int excludedPendingProposals, int marqoLinkedImages,
                         int modelClasses, String mappingSha256) {}

    /**
     * New project: previousClassMap==null creates a first deterministic mapping;
     * subsequent revisions MUST supply previous exported yolox/classes.tsv.
     */
    public static Result prepare(KAIVisualLearningRepository repository, long revision,
                                 Path previousClassMap, Policy policy, Path destination) throws IOException {
        Objects.requireNonNull(repository, "repository");
        if (revision <= 0) throw new IllegalArgumentException("Committed revision required");
        Snapshot snapshot=repository.revision(revision);
        ClassMap map=previousClassMap==null
                ? KAIVisualLearningMulticlassDataset.initialMap(snapshot)
                : KAIVisualLearningMulticlassDataset.readClassMap(previousClassMap).appendNewCategories(snapshot);
        return prepare(repository,revision,map,previousClassMap==null ? null
                : KAIVisualLearningMulticlassDataset.readClassMap(previousClassMap),policy,destination);
    }

    /** Explicit grouping/aliasing is allowed, but historic channel indices cannot change. */
    public static Result prepare(KAIVisualLearningRepository repository, long revision,
                                 ClassMap mapping, ClassMap previousMap,
                                 Policy policy, Path destination) throws IOException {
        Objects.requireNonNull(repository,"repository");
        Objects.requireNonNull(mapping,"mapping");
        Objects.requireNonNull(policy,"policy");
        Objects.requireNonNull(destination,"destination");
        if(revision<=0) throw new IllegalArgumentException("Committed revision required");
        if(previousMap!=null) KAIVisualLearningMulticlassDataset.requireAppendOnly(previousMap,mapping);
        Path target=destination.toAbsolutePath().normalize();
        if(target.getFileName()==null || target.startsWith(repository.root()))
            throw new IllegalArgumentException("Bundle cannot overwrite the learning repository");
        Path parent=target.getParent();
        if(parent==null || !Files.isDirectory(parent,LinkOption.NOFOLLOW_LINKS) ||
                Files.isSymbolicLink(parent) || Files.exists(target,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Destination must be a new folder with a safe existing parent");

        Snapshot snapshot=repository.revision(revision);
        Map<String,Sample> imageById=new HashMap<>();
        for(Sample s:snapshot.samples()) imageById.put(s.id(),s);
        Map<String,SourceLink> sourceByImage=new HashMap<>();
        for(SourceLink link:snapshot.sourceLinks()) sourceByImage.put(link.imageId(),link);
        Map<String,Integer> channel=mapping.sourceToIndex();
        Set<String> synthetic=new HashSet<>();
        for(var scene:snapshot.sceneLinks()) synthetic.add(scene.sceneImageId());
        List<Sample> selected=new ArrayList<>();
        for(Sample s:snapshot.samples()) if(s.review()==Review.APPROVED && s.split()!=Split.UNASSIGNED &&
                (policy.includeSyntheticTrain() || !synthetic.contains(s.id()))) selected.add(s);
        selected.sort(Comparator.comparing(Sample::id));
        Set<String> pendingImages=new HashSet<>();
        for(var proposal:snapshot.proposals()) pendingImages.add(proposal.imageId());
        for(Sample s:selected) if(pendingImages.contains(s.id()))
            throw new IllegalStateException("Unresolved proposals in approved training image: "+s.id());

        // Human acceptance must still refer to the reviewed bounding box in the
        // exact imported image. An SKU candidate is never a label by itself.
        Map<String,RegionDecision> acceptedByBox=new HashMap<>();
        for(RegionDecision d:snapshot.decisions()) {
            if(!d.action().equals("ACCEPTED")) continue;
            Sample s=imageById.get(d.originalProposal().imageId());
            if(s==null || !s.sha256().equals(d.originalProposal().imageSha256()))
                throw new IllegalStateException("Accepted decision has stale/missing image: "+d.id());
            boolean matched=s.boxes().stream().anyMatch(b->b.id().equals(d.boxId()) &&
                    b.categoryId().equals(d.categoryId()));
            if(!matched) throw new IllegalStateException("Accepted proposal has no unchanged reviewed box: "+d.id());
            String key=s.id()+"/"+d.boxId();
            if(acceptedByBox.putIfAbsent(key,d)!=null)
                throw new IllegalStateException("Multiple accept decisions for one box");
        }
        // Do not treat multiple crops/references of the exact same Marqo sample
        // as independent holdouts. Otherwise reported accuracy can be inflated.
        Map<String,Split> marqoReferenceSplit=new HashMap<>();
        for(Sample s:selected) {
            SourceLink source=sourceByImage.get(s.id());
            if(source==null) continue;
            if(!source.imageSha256().equals(s.sha256()))
                throw new IllegalStateException("Stale Marqo source image: "+s.id());
            String key=source.modelId()+"/"+source.sku()+"/"+source.referenceSampleId();
            Split earlier=marqoReferenceSplit.putIfAbsent(key,s.split());
            if(earlier!=null && earlier!=s.split())
                throw new IllegalStateException("Marqo reference leaked across TRAIN/holdout: "+key);
        }

        Path stage=Files.createTempDirectory(parent,".kai-general-yolox-");
        boolean moved=false;
        try {
            Path yolox=stage.resolve("yolox");
            ExportResult export=KAIVisualLearningMulticlassDataset.export(repository,revision,mapping,policy,yolox);
            // Fail closed if the image set changes between preflight and the verified export.
            Snapshot again=repository.revision(revision);
            if(!again.equals(snapshot)) throw new IOException("Source revision changed during preparation");
            List<String> splitNames=List.of("train","validation","test");
            int[] images={0,0,0};
            StringBuilder evidence=new StringBuilder("KAI-YOLOX-REVIEW-PROVENANCE-1\n")
                    .append("# image, box, class channel, reviewer/accept decision, Marqo SKU/reference/checkpoint/catalog\n");
            int accepted=0, linked=0;
            for(Sample s:selected) {
                int splitIndex=s.split()==Split.TRAIN ? 0 : s.split()==Split.VALIDATION ? 1 : 2;
                images[splitIndex]++;
                SourceLink src=sourceByImage.get(s.id());
                if(src!=null) linked++;
                for(Box b:s.boxes()) {
                    Integer idx=channel.get(b.categoryId());
                    if(idx==null) {
                        if(policy.strictClassCoverage())
                            throw new IllegalArgumentException("Unmapped approved category: "+b.categoryId());
                        continue;
                    }
                    RegionDecision decision=acceptedByBox.get(s.id()+"/"+b.id());
                    if(decision!=null) accepted++;
                    evidence.append("BOX\t").append(enc(s.id())).append('\t').append(enc(b.id()))
                            .append('\t').append(idx).append('\t')
                            .append(decision==null ? "MANUAL_OR_LEGACY" : "HUMAN_ACCEPTED")
                            .append('\t').append(enc(decision==null ? "" : decision.reviewer()))
                            .append('\t').append(enc(decision==null ? "" : decision.id()))
                            .append('\t').append(enc(src==null ? "" : src.sku()))
                            .append('\t').append(enc(src==null ? "" : src.referenceSampleId()))
                            .append('\t').append(src==null ? "" : src.checkpointSha256())
                            .append('\t').append(src==null ? "" : src.catalogSha256())
                            .append('\t').append(src==null ? "" : Long.toString(src.catalogVersion()))
                            .append('\n');
                }
            }
            Files.writeString(stage.resolve("review-provenance.tsv"),evidence,StandardCharsets.UTF_8);

            Path annotations=stage.resolve("annotations");
            Files.createDirectories(annotations);
            StringBuilder audit=new StringBuilder(MAGIC).append('\n')
                    .append("SOURCE\t").append(revision).append('\t').append(export.sourceManifestSha256()).append('\n')
                    .append("CLASS_MAP\t").append(export.classMapSha256()).append('\n')
                    .append("YOLO\t").append(export.exportManifestSha256()).append('\n')
                    .append("CHANNELS\tNEW_MODEL_HEAD_NOT_PRETRAINED_COCO_IDS\n");
            for(int i=0;i<splitNames.size();i++) {
                String part=splitNames.get(i);
                List<Sample> subset=selected.stream().filter(s->s.split().name().equals(
                        part.equals("train") ? "TRAIN" : part.equals("validation") ? "VALIDATION" : "TEST")).toList();
                String json=cocoJson(subset,mapping,channel,part);
                Path file=annotations.resolve("instances_"+part+".json");
                Files.writeString(file,json,StandardCharsets.UTF_8);
                audit.append("COCO\t").append(part).append('\t')
                        .append(sha256(json.getBytes(StandardCharsets.UTF_8))).append('\n');
            }
            audit.append("PROVENANCE\t").append(sha256(Files.readAllBytes(stage.resolve("review-provenance.tsv")))).append('\n')
                    .append("IMAGES\t").append(images[0]).append('\t').append(images[1]).append('\t').append(images[2]).append('\n')
                    .append("OBJECTS\t").append(export.objects()).append('\n')
                    .append("PENDING_NOT_LABELS\t").append(snapshot.proposals().size()).append('\n');
            if(images[0]!=export.train() || images[1]!=export.validation() ||
                    images[2]!=export.test()) throw new IllegalStateException("YOLO/COCO split count mismatch");
            String manifest=audit.toString();
            Files.writeString(stage.resolve("bundle-manifest.tsv"),manifest,StandardCharsets.UTF_8);
            String hash=sha256(manifest.getBytes(StandardCharsets.UTF_8));
            Files.writeString(stage.resolve("bundle.sha256"),hash+"\n",StandardCharsets.UTF_8);
            if(Files.exists(target,LinkOption.NOFOLLOW_LINKS)) throw new IOException("Destination appeared during export");
            try {Files.move(stage,target,StandardCopyOption.ATOMIC_MOVE);}
            catch(AtomicMoveNotSupportedException ex){Files.move(stage,target);}
            moved=true;
            return new Result(target,revision,hash,export.train(),export.validation(),export.test(),
                    export.objects(),accepted,snapshot.proposals().size(),linked,mapping.classes().size(),
                    export.classMapSha256());
        } finally {
            if(!moved) delete(stage);
        }
    }

    /** COCO pixel boxes: positive 1-based category IDs; YOLO txt IDs are 0-based. */
    private static String cocoJson(List<Sample> subset, ClassMap mapping, Map<String,Integer> channel,
                                   String split) {
        StringBuilder b=new StringBuilder(256+subset.size()*256).append("{\"info\":{\"description\":")
                .append(quoted("KAI reviewed-only general YOLOX dataset"))
                .append("},\"images\":[");
        for(int i=0;i<subset.size();i++) {
            Sample s=subset.get(i);
            if(i>0)b.append(',');
            b.append("{\"id\":").append(i+1).append(",\"file_name\":")
                    .append(quoted("images/"+split+"/"+s.id()+"."+s.format()))
                    .append(",\"width\":").append(s.width()).append(",\"height\":")
                    .append(s.height()).append('}');
        }
        b.append("],\"annotations\":[");
        long id=0;
        for(int i=0;i<subset.size();i++) {
            Sample s=subset.get(i);
            for(Box box:s.boxes()) {
                Integer ch=channel.get(box.categoryId());
                if(ch==null)continue;
                if(id++>0)b.append(',');
                b.append("{\"id\":").append(id).append(",\"image_id\":").append(i+1)
                        .append(",\"category_id\":").append(ch+1)
                        .append(",\"bbox\":[").append(d(box.x())).append(',').append(d(box.y()))
                        .append(',').append(d(box.width())).append(',').append(d(box.height()))
                        .append("],\"area\":").append(d(box.width()*box.height()))
                        .append(",\"iscrowd\":0,\"segmentation\":[]}");
            }
        }
        b.append("],\"categories\":[");
        for(int i=0;i<mapping.classes().size();i++) {
            TrainingClass c=mapping.classes().get(i);
            if(i>0)b.append(',');
            b.append("{\"id\":").append(c.index()+1).append(",\"name\":")
                    .append(quoted(c.label())).append(",\"supercategory\":\"KAI\"}");
        }
        return b.append("]}\n").toString();
    }
    private static String d(double value) {
        if(!Double.isFinite(value)) throw new IllegalArgumentException("Non finite geometry");
        return Double.toString(value);
    }
    private static String quoted(String value) {
        StringBuilder b=new StringBuilder("\"");
        for(int i=0;i<value.length();i++) {
            char c=value.charAt(i);
            switch(c) {
                case '"' -> b.append("\\\"");
                case '\\' -> b.append("\\\\");
                case '\n' -> b.append("\\n");
                case '\r' -> b.append("\\r");
                case '\t' -> b.append("\\t");
                default -> {if(c<32)b.append(String.format(Locale.ROOT,"\\u%04x",(int)c));else b.append(c);}
            }
        }
        return b.append('"').toString();
    }
    private static String enc(String s) {
        return Base64.getUrlEncoder().withoutPadding().encodeToString(s.getBytes(StandardCharsets.UTF_8));
    }
    private static String sha256(byte[] bytes) {
        try {
            byte[] hash=MessageDigest.getInstance("SHA-256").digest(bytes);
            StringBuilder b=new StringBuilder(64);
            for(byte n:hash) b.append(Character.forDigit(n>>4&15,16)).append(Character.forDigit(n&15,16));
            return b.toString();
        }catch(NoSuchAlgorithmException e){throw new AssertionError(e);}
    }
    private static void delete(Path p) throws IOException {
        if(!Files.exists(p,LinkOption.NOFOLLOW_LINKS))return;
        try(var walk=Files.walk(p)){
            for(Path f:walk.sorted(Comparator.reverseOrder()).toList()) Files.deleteIfExists(f);
        }
    }
}
