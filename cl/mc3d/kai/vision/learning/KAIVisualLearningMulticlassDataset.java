package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Box;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Category;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Review;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Sample;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.SceneLink;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Snapshot;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Split;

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
import java.util.EnumMap;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * Iteration 7/14: frozen multiclasse training targets for the FUTURE YOLOX trainer.
 * Does not load, train or alter a YOLOX/Marqo model. No CSF/Grid dependency.
 *
 * Only explicitly APPROVED, split-assigned boxes become labels. Pending YOLOX
 * proposals and Marqo SKU candidates are intentionally ignored. Synthetic
 * scenes can only be used for TRAIN, never as holdout validation or test data.
 */
public final class KAIVisualLearningMulticlassDataset {
    private static final String MAGIC = "KAI-YOLOX-DATASET-1";
    private static final String CLASS_MAGIC = "KAI-YOLOX-CLASS-MAP-1";
    private static final Pattern ID = Pattern.compile("[A-Za-z0-9][A-Za-z0-9._-]{0,95}");
    private static final Map<Split,String> DIRS = Map.of(
            Split.TRAIN, "train", Split.VALIDATION, "validation", Split.TEST, "test");

    private KAIVisualLearningMulticlassDataset() {}

    /** One model output channel, possibly grouping several explicitly chosen annotation classes. */
    public record TrainingClass(int index, String label, List<String> categoryIds) {
        public TrainingClass {
            if (index < 0 || index > 4095 || label == null || label.isBlank() ||
                    label.length() > 256 || label.indexOf('\0') >= 0 || categoryIds == null ||
                    categoryIds.isEmpty()) throw new IllegalArgumentException("Invalid training class");
            categoryIds = List.copyOf(categoryIds);
            Set<String> unique = new HashSet<>();
            for (String id : categoryIds) {
                if (id == null || !ID.matcher(id).matches() || !unique.add(id))
                    throw new IllegalArgumentException("Invalid/repeated source category: " + id);
            }
        }
    }

    /** IDs in this mapping are NOT the COCO indices of the existing YOLOX vehicle model. */
    public record ClassMap(List<TrainingClass> classes) {
        public ClassMap {
            if (classes == null || classes.isEmpty() || classes.size() > 4096)
                throw new IllegalArgumentException("At least one output class required");
            classes = List.copyOf(classes);
            Set<String> categoryIds = new HashSet<>();
            Set<String> classLabels = new HashSet<>();
            for (int i = 0; i < classes.size(); i++) {
                TrainingClass c = classes.get(i);
                if (c == null || c.index() != i || !classLabels.add(c.label()))
                    throw new IllegalArgumentException("Classes require dense, stable indices and unique labels");
                for (String id : c.categoryIds()) {
                    if (!categoryIds.add(id)) throw new IllegalArgumentException("Category mapped twice: " + id);
                }
            }
        }
        public Map<String,Integer> sourceToIndex() {
            Map<String,Integer> out = new LinkedHashMap<>();
            for (TrainingClass c : classes)
                for (String id : c.categoryIds()) out.put(id,c.index());
            return Map.copyOf(out);
        }
        /** Stable across category insertions ONLY if the previous ClassMap is retained. */
        public ClassMap appendNewCategories(Snapshot snapshot) {
            Objects.requireNonNull(snapshot,"snapshot");
            List<TrainingClass> updated = new ArrayList<>(classes);
            Set<String> existing = sourceToIndex().keySet();
            List<Category> missing = new ArrayList<>();
            for (Category c : snapshot.categories()) if (!existing.contains(c.id())) missing.add(c);
            missing.sort(Comparator.comparing(Category::id));
            for (Category c : missing) updated.add(new TrainingClass(updated.size(),c.name(),List.of(c.id())));
            return new ClassMap(updated);
        }
    }

    /** Deterministic first mapping. Persist it and use appendNewCategories for subsequent versions. */
    public static ClassMap initialMap(Snapshot snapshot) {
        Objects.requireNonNull(snapshot,"snapshot");
        List<Category> categories = new ArrayList<>(snapshot.categories());
        categories.sort(Comparator.comparing(Category::id));
        List<TrainingClass> out = new ArrayList<>();
        for (Category c : categories) out.add(new TrainingClass(out.size(),c.name(),List.of(c.id())));
        return new ClassMap(out);
    }

    /** Stop accidental channel re-indexing when training another YOLOX checkpoint. */
    public static void requireAppendOnly(ClassMap earlier, ClassMap later) {
        Objects.requireNonNull(earlier,"earlier");
        Objects.requireNonNull(later,"later");
        if (later.classes().size() < earlier.classes().size())
            throw new IllegalArgumentException("Existing YOLOX classes cannot be removed");
        for (int i=0;i<earlier.classes().size();i++) {
            if (!earlier.classes().get(i).equals(later.classes().get(i)))
                throw new IllegalArgumentException("YOLOX output class was changed at channel " + i);
        }
    }

    /**
     * strictClassCoverage requires every APPROVED selected annotation class to be
     * mapped explicitly (recommended). Synthetic train images may be excluded.
     */
    public record Policy(boolean includeSyntheticTrain, boolean requireValidation,
                         boolean requireTest, boolean strictClassCoverage) {
        public static Policy safeDefaults() { return new Policy(true,true,false,true); }
    }

    public record ExportResult(long sourceRevision, String sourceManifestSha256, String classMapSha256,
                               String exportManifestSha256, Path location, int train, int validation,
                               int test, int excludedUnreviewed, int excludedUnassigned,
                               int excludedSynthetic, int objects, List<Integer> perClass) {
        public ExportResult { perClass = List.copyOf(perClass); }
    }

    private record Chosen(Sample sample, List<String> labelRows, int[] count) {}

    /**
     * Creates a separate, immutable training bundle from one VERIFIED repository
     * revision. Will not overwrite an existing target. Exports labels in standard
     * YOLO normalized cx cy w h syntax, with this bundle's frozen zero-based IDs.
     */
    public static ExportResult export(KAIVisualLearningRepository repository, long sourceRevision,
                                      ClassMap mapping, Policy policy, Path destination) throws IOException {
        Objects.requireNonNull(repository,"repository");
        Objects.requireNonNull(mapping,"mapping");
        Objects.requireNonNull(policy,"policy");
        Objects.requireNonNull(destination,"destination");
        if (sourceRevision <= 0) throw new IllegalArgumentException("A committed source revision is required");
        Path target = destination.toAbsolutePath().normalize();
        if (target.getFileName() == null || target.equals(repository.root()) || target.startsWith(repository.root()))
            throw new IllegalArgumentException("Output must be outside the learning repository");
        if (Files.exists(target, LinkOption.NOFOLLOW_LINKS)) throw new IOException("Export target already exists");
        Path parent = target.getParent();
        if (parent == null || !Files.isDirectory(parent, LinkOption.NOFOLLOW_LINKS)
                || Files.isSymbolicLink(parent)) throw new IOException("Export parent missing or symlinked");

        Snapshot snapshot = repository.revision(sourceRevision); // verifies version checksum
        Path rawManifest = repository.root().resolve("versions")
                .resolve(String.format(Locale.ROOT,"v%09d",sourceRevision)).resolve("manifest.tsv");
        String sourceDigest = sha256(Files.readAllBytes(rawManifest));
        Map<String,Category> registered = new HashMap<>();
        for (Category c : snapshot.categories()) registered.put(c.id(),c);
        Map<String,Integer> channels = mapping.sourceToIndex();
        for (String id : channels.keySet()) {
            if (!registered.containsKey(id))
                throw new IllegalArgumentException("Mapped category missing from source revision: " + id);
        }
        Set<String> synthetic = new HashSet<>();
        for (SceneLink scene : snapshot.sceneLinks()) synthetic.add(scene.sceneImageId());
        List<Sample> samples = new ArrayList<>(snapshot.samples());
        samples.sort(Comparator.comparing(Sample::id));
        List<Chosen> selected = new ArrayList<>();
        EnumMap<Split,Integer> totals = new EnumMap<>(Split.class);
        for (Split split : DIRS.keySet()) totals.put(split,0);
        int excludedUnreviewed=0, excludedUnassigned=0, excludedSynthetic=0, objects=0;
        int[] perClass = new int[mapping.classes().size()];
        Map<String,Split> imageSplit = new HashMap<>();
        Map<String,Split> groupSplit = new HashMap<>();
        for (Sample sample : samples) {
            if (sample.review() != Review.APPROVED) { excludedUnreviewed++; continue; }
            if (sample.split() == Split.UNASSIGNED) { excludedUnassigned++; continue; }
            boolean isSynthetic = synthetic.contains(sample.id());
            if (isSynthetic && sample.split() != Split.TRAIN)
                throw new IllegalStateException("Synthetic data in holdout: " + sample.id());
            if (isSynthetic && !policy.includeSyntheticTrain()) { excludedSynthetic++; continue; }
            List<String> labelRows = new ArrayList<>();
            int[] counts = new int[mapping.classes().size()];
            for (Box box : sample.boxes()) {
                Integer classIndex = channels.get(box.categoryId());
                if (classIndex == null) {
                    if (policy.strictClassCoverage())
                        throw new IllegalArgumentException("Unmapped approved annotation: " + box.categoryId());
                    continue;
                }
                double cx = (box.x() + box.width()/2) / sample.width();
                double cy = (box.y() + box.height()/2) / sample.height();
                double w = box.width() / sample.width();
                double h = box.height() / sample.height();
                if (!(cx >= 0 && cx <= 1 && cy >= 0 && cy <= 1 && w > 0 && w <= 1 && h > 0 && h <= 1))
                    throw new IllegalArgumentException("Box could not be normalized: " + box.id());
                labelRows.add(classIndex + " " + Double.toString(cx) + " " + Double.toString(cy) +
                        " " + Double.toString(w) + " " + Double.toString(h));
                counts[classIndex]++;
            }
            // Dataset API does not yet support certified empty negative examples;
            // do not present an image as background-only by dropping its boxes.
            if (labelRows.isEmpty()) throw new IllegalArgumentException("Approved image has no mapped boxes: " + sample.id());
            Split prev = imageSplit.putIfAbsent(sample.sha256(),sample.split());
            if (prev != null && prev != sample.split())
                throw new IllegalStateException("Image fingerprint leaked across splits");
            if (!sample.groupId().isEmpty()) {
                prev = groupSplit.putIfAbsent(sample.groupId(),sample.split());
                if (prev != null && prev != sample.split())
                    throw new IllegalStateException("Scene group leaked across splits");
            }
            selected.add(new Chosen(sample,List.copyOf(labelRows),counts));
            totals.merge(sample.split(),1,Integer::sum);
            objects+=labelRows.size();
            for (int i=0;i<counts.length;i++) perClass[i]+=counts[i];
        }
        if (totals.get(Split.TRAIN)==0 || policy.requireValidation() && totals.get(Split.VALIDATION)==0 ||
                policy.requireTest() && totals.get(Split.TEST)==0)
            throw new IllegalStateException("Missing mandatory TRAIN/VALIDATION/TEST approved examples");

        // Verify ALL assets, even excluded drafts: corrupt source corpus must fail closed.
        repository.verifyAssets(snapshot);
        String classContents = classMapText(mapping);
        String classDigest = sha256(classContents.getBytes(StandardCharsets.UTF_8));
        Path stage = Files.createTempDirectory(parent,".kai-yolox-export-");
        boolean moved=false;
        try {
            Files.writeString(stage.resolve("classes.tsv"),classContents,StandardCharsets.UTF_8);
            Files.writeString(stage.resolve("classes.sha256"),classDigest+"\n",StandardCharsets.UTF_8);
            StringBuilder manifest = new StringBuilder(MAGIC).append('\n')
                    .append("REV\t").append(sourceRevision).append('\t').append(sourceDigest).append('\n')
                    .append("CLASSES\t").append(classDigest).append('\n');
            for (Chosen row : selected) {
                Sample sample=row.sample();
                String split=DIRS.get(sample.split());
                Path img=stage.resolve("images").resolve(split).resolve(sample.id()+"."+sample.format());
                Path lab=stage.resolve("labels").resolve(split).resolve(sample.id()+".txt");
                Files.createDirectories(img.getParent());
                Files.createDirectories(lab.getParent());
                Files.copy(repository.assetPath(sample),img);
                if (!sha256(Files.readAllBytes(img)).equals(sample.sha256()))
                    throw new IOException("Image changed during export: " + sample.id());
                byte[] labels=(String.join("\n",row.labelRows())+"\n").getBytes(StandardCharsets.UTF_8);
                Files.write(lab,labels);
                manifest.append("SAMPLE\t").append(b64(sample.id())).append('\t')
                        .append(split).append('\t').append("images/").append(split).append('/')
                        .append(sample.id()).append('.').append(sample.format()).append('\t')
                        .append(sample.sha256()).append('\t').append("labels/").append(split).append('/')
                        .append(sample.id()).append(".txt\t").append(sha256(labels)).append('\t')
                        .append(sample.width()).append('\t').append(sample.height()).append('\t')
                        .append(row.labelRows().size()).append('\t')
                        .append(synthetic.contains(sample.id()) ? "SYNTHETIC" : "REAL").append('\t')
                        .append(b64(sample.groupId())).append('\n');
            }
            manifest.append("COUNT\t").append(totals.get(Split.TRAIN)).append('\t')
                    .append(totals.get(Split.VALIDATION)).append('\t').append(totals.get(Split.TEST))
                    .append('\t').append(objects).append('\n');
            String digest=sha256(manifest.toString().getBytes(StandardCharsets.UTF_8));
            Files.writeString(stage.resolve("manifest.tsv"),manifest,StandardCharsets.UTF_8);
            Files.writeString(stage.resolve("manifest.sha256"),digest+"\n",StandardCharsets.UTF_8);
            Files.writeString(stage.resolve("per-class.tsv"),perClassText(mapping,perClass),StandardCharsets.UTF_8);
            if (Files.exists(target,LinkOption.NOFOLLOW_LINKS)) throw new IOException("Output exists");
            try { Files.move(stage,target,StandardCopyOption.ATOMIC_MOVE); }
            catch (AtomicMoveNotSupportedException e) { Files.move(stage,target); }
            moved=true;
            List<Integer> classCounts=new ArrayList<>();
            for (int n:perClass) classCounts.add(n);
            return new ExportResult(sourceRevision,sourceDigest,classDigest,digest,target,
                    totals.get(Split.TRAIN),totals.get(Split.VALIDATION),totals.get(Split.TEST),
                    excludedUnreviewed,excludedUnassigned,excludedSynthetic,objects,classCounts);
        } finally {
            if (!moved) deleteTree(stage);
        }
    }

    /**
     * Standalone local exporter. Usage:
     * repository-dir committed-revision output-dir [previous/classes.tsv]
     * Supplying the previous class map is essential when growing an existing
     * trained model: old YOLOX output indices MUST NOT silently change.
     */
    public static void main(String[] args) throws Exception {
        if (args.length != 3 && args.length != 4)
            throw new IllegalArgumentException("Usage: <repository-dir> <revision> <output-dir> [previous/classes.tsv]");
        KAIVisualLearningRepository repository = new KAIVisualLearningRepository(Path.of(args[0]));
        long revision = Long.parseLong(args[1]);
        Snapshot snapshot = repository.revision(revision);
        ClassMap mapping = args.length == 4
                ? readClassMap(Path.of(args[3])).appendNewCategories(snapshot)
                : initialMap(snapshot);
        ExportResult result = export(repository, revision, mapping, Policy.safeDefaults(), Path.of(args[2]));
        System.out.printf(Locale.ROOT,
                "[KAI-YOLOX-DATASET] exported revision=%d classes=%d TRAIN=%d VALIDATION=%d TEST=%d objects=%d folder=%s%n",
                result.sourceRevision(),mapping.classes().size(),result.train(),result.validation(),
                result.test(),result.objects(),result.location());
    }

    private static String classMapText(ClassMap map) {
        StringBuilder b=new StringBuilder(CLASS_MAGIC).append('\n');
        for (TrainingClass c:map.classes()) {
            b.append("CLASS\t").append(c.index()).append('\t').append(b64(c.label()));
            for (String id:c.categoryIds()) b.append('\t').append(b64(id));
            b.append('\n');
        }
        return b.toString();
    }

    /** Load the exact class-index mapping from an earlier export to prevent index drift. */
    public static ClassMap readClassMap(Path path) throws IOException {
        if (Files.isSymbolicLink(path) || !Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Class mapping missing or symlinked");
        List<String> lines=Files.readAllLines(path,StandardCharsets.UTF_8);
        if (lines.isEmpty() || !CLASS_MAGIC.equals(lines.get(0)))
            throw new IOException("Invalid class map header");
        List<TrainingClass> list=new ArrayList<>();
        try {
            for(int i=1;i<lines.size();i++) {
                if (lines.get(i).isEmpty()) continue;
                String[] f=lines.get(i).split("\t",-1);
                if(f.length<4 || !"CLASS".equals(f[0])) throw new IOException("Bad class line");
                List<String> ids=new ArrayList<>();
                for(int j=3;j<f.length;j++) ids.add(unb64(f[j]));
                list.add(new TrainingClass(Integer.parseInt(f[1]),unb64(f[2]),ids));
            }
            ClassMap map=new ClassMap(list);
            // Reject non-canonical serialization (prevents duplicate/ambiguous forms).
            if(!String.join("\n",lines).stripTrailing().equals(classMapText(map).stripTrailing()))
                throw new IOException("Noncanonical class mapping");
            Path checksum=path.resolveSibling("classes.sha256");
            if(Files.exists(checksum,LinkOption.NOFOLLOW_LINKS)) {
                if (Files.isSymbolicLink(checksum) || !sha256(Files.readAllBytes(path))
                        .equals(Files.readString(checksum,StandardCharsets.UTF_8).trim()))
                    throw new IOException("Class mapping checksum mismatch");
            }
            return map;
        } catch (IllegalArgumentException e) { throw new IOException("Invalid class mapping",e); }
    }
    private static String perClassText(ClassMap mapping,int[] counts) {
        StringBuilder b=new StringBuilder("CLASS\tLABEL\tOBJECTS\n");
        for(TrainingClass c:mapping.classes()) b.append(c.index()).append('\t')
                .append(b64(c.label())).append('\t').append(counts[c.index()]).append('\n');
        return b.toString();
    }
    private static String b64(String s) {
        return Base64.getUrlEncoder().withoutPadding().encodeToString(s.getBytes(StandardCharsets.UTF_8));
    }
    private static String unb64(String s) {
        byte[] bytes=Base64.getUrlDecoder().decode(s);
        String result=new String(bytes,StandardCharsets.UTF_8);
        if(!b64(result).equals(s)) throw new IllegalArgumentException("Noncanonical class field");
        return result;
    }
    private static String sha256(byte[] data) {
        try {
            byte[] digest=MessageDigest.getInstance("SHA-256").digest(data);
            StringBuilder b=new StringBuilder(64);
            for(byte x:digest) b.append(String.format(Locale.ROOT,"%02x",x&0xff));
            return b.toString();
        } catch (NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
    }
    private static void deleteTree(Path path) throws IOException {
        if(!Files.exists(path,LinkOption.NOFOLLOW_LINKS)) return;
        try(var walk=Files.walk(path)) {
            for(Path p:walk.sorted(Comparator.reverseOrder()).toList()) Files.deleteIfExists(p);
        }
    }
}
