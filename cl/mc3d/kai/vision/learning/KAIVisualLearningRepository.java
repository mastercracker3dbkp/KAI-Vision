package cl.mc3d.kai.vision.learning;

import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Base64;
import java.util.ConcurrentModificationException;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * Local, versioned, image-backed training corpus for KAI-Vision.
 * NO model execution, inference, CSF/Grid, Marqo, Python or remote resources.
 * A .kaimsku file is a *different* catalog and is never read or modified here.
 *
 * On-disk format KAI-VISUAL-LEARNING-1 is private to this module. Versioned
 * manifests are immutable; HEAD is atomically replaced after a complete commit.
 */
public final class KAIVisualLearningRepository {
    private static final String MAGIC = "KAI-VISUAL-LEARNING-1";
    private static final Pattern ID = Pattern.compile("[A-Za-z0-9][A-Za-z0-9._-]{0,95}");
    private static final Pattern SHA = Pattern.compile("[0-9a-f]{64}");
    private static final long MAX_IMAGE_BYTES = 40L * 1024 * 1024;
    private static final int MAX_DIMENSION = 16384;
    private final Path root;

    public enum Review { DRAFT, IN_REVIEW, APPROVED, REJECTED }
    public enum Split { UNASSIGNED, TRAIN, VALIDATION, TEST }

    public record Category(String id, String name) {
        public Category {
            validateId(id, "categoryId");
            name = validText(name, "categoryName", 256);
        }
    }

    /** Bounding boxes use absolute pixels in the imported, unscaled source image. */
    public record Box(String id, String categoryId, double x, double y, double width, double height) {
        public Box {
            validateId(id, "boxId");
            validateId(categoryId, "categoryId");
            if (!Double.isFinite(x) || !Double.isFinite(y) || !Double.isFinite(width)
                    || !Double.isFinite(height) || x < 0 || y < 0 || width <= 0 || height <= 0)
                throw new IllegalArgumentException("Invalid box: " + id);
        }
    }

    public record Sample(String id, String sha256, String format, int width, int height,
                         String originalName, String groupId, Split split, Review review,
                         List<Box> boxes) {
        public Sample {
            validateId(id, "sampleId");
            if (sha256 == null || !SHA.matcher(sha256).matches())
                throw new IllegalArgumentException("Invalid asset SHA-256");
            if (!Set.of("png", "jpg", "bmp").contains(format))
                throw new IllegalArgumentException("Unsupported image format");
            if (width <= 0 || height <= 0 || width > MAX_DIMENSION || height > MAX_DIMENSION)
                throw new IllegalArgumentException("Invalid dimensions");
            originalName = validText(originalName, "originalName", 512);
            groupId = groupId == null ? "" : groupId;
            if (!groupId.isEmpty()) validateId(groupId, "groupId");
            if (split == null || review == null || boxes == null)
                throw new IllegalArgumentException("Null sample properties");
            boxes = List.copyOf(boxes);
        }
        Sample withBoxes(List<Box> updated) {
            return new Sample(id, sha256, format, width, height, originalName, groupId,
                    split, Review.DRAFT, updated);
        }
        Sample withReview(Review value) {
            return new Sample(id, sha256, format, width, height, originalName, groupId, split, value, boxes);
        }
        Sample withSplit(Split value) {
            return new Sample(id, sha256, format, width, height, originalName, groupId, value, review, boxes);
        }
    }

    /**
     * Provenance, NOT a training label.  A Marqo reference alone does not
     * prove the class or bounding box of an object in the picture.
     * The source catalog and checkpoint are pinned by independent SHA-256s.
     */
    public record SourceLink(String imageId, String sku, String referenceSampleId,
                             String modelId, String checkpointSha256, String catalogSha256,
                             long catalogVersion, String imageSha256) {
        public SourceLink {
            validateId(imageId, "imageId");
            if (sku == null || !sku.matches("[A-Za-z0-9_./:-]{1,128}"))
                throw new IllegalArgumentException("Invalid external SKU");
            if (referenceSampleId == null || !referenceSampleId.matches("[A-Za-z0-9_./:-]{1,128}"))
                throw new IllegalArgumentException("Invalid external reference sample ID");
            modelId = validText(modelId, "modelId", 160);
            if (checkpointSha256 == null || !SHA.matcher(checkpointSha256).matches() ||
                    catalogSha256 == null || !SHA.matcher(catalogSha256).matches() ||
                    imageSha256 == null || !SHA.matcher(imageSha256).matches() || catalogVersion < 0)
                throw new IllegalArgumentException("Invalid source fingerprint/version");
        }
    }

    /** A synthetic scene remembers exact, reviewed training crops. Not a Marqo SKU label. */
    public record SceneObject(String sourceImageId, String sourceSha256, String sourceBoxId,
                              String categoryId, Box sourceRegion, Box renderedBox, boolean rectangularPaste) {
        public SceneObject {
            validateId(sourceImageId, "sourceImageId");
            if (sourceSha256 == null || !SHA.matcher(sourceSha256).matches())
                throw new IllegalArgumentException("Invalid synthetic source fingerprint");
            validateId(sourceBoxId, "sourceBoxId");
            validateId(categoryId, "categoryId");
            if (sourceRegion == null || !sourceRegion.categoryId().equals(categoryId)
                    || !sourceRegion.id().equals(sourceBoxId) || renderedBox == null
                    || !renderedBox.categoryId().equals(categoryId))
                throw new IllegalArgumentException("Synthetic object region/category mismatch");
        }
    }
    public record SceneLink(String sceneImageId, long seed, long sourceRevision,
                            int backgroundRgb, double maxBoundingBoxIoU,
                            String opaquePolicy, List<SceneObject> objects) {
        public SceneLink {
            validateId(sceneImageId, "sceneImageId");
            if (sourceRevision <= 0 || objects == null || objects.size() > 256
                    || !Double.isFinite(maxBoundingBoxIoU) || maxBoundingBoxIoU < 0
                    || maxBoundingBoxIoU > 0.5 || !Set.of("ALPHA_REQUIRED", "ALLOW_RECTANGLES").contains(opaquePolicy))
                throw new IllegalArgumentException("Invalid scene provenance");
            objects = List.copyOf(objects);
        }
    }

    /** Immutable region suggestion. Never a training annotation or approved SKU. */
    public record RegionProposal(String id, String imageId, String imageSha256,
                                 String detectorId, int detectorClassId, double detectorConfidence,
                                 double x, double y, double width, double height,
                                 String matchStatus, String sku, String referenceSampleId,
                                 double cosine, String checkpointSha256, String catalogSha256,
                                 long catalogVersion, String executionRoute) {
        public RegionProposal {
            validateId(id, "proposalId");
            validateId(imageId, "proposalImageId");
            if (imageSha256 == null || !SHA.matcher(imageSha256).matches())
                throw new IllegalArgumentException("Invalid proposal image fingerprint");
            detectorId = validText(detectorId,"detectorId",160);
            if ((detectorClassId < 0 && !(detectorClassId == -1 && detectorId.equals("KAI_GENERAL_REGION_V1")))
                    || !Double.isFinite(detectorConfidence)
                    || detectorConfidence < 0 || detectorConfidence > 1 ||
                    !Double.isFinite(x) || !Double.isFinite(y) || !Double.isFinite(width)
                    || !Double.isFinite(height) || x < 0 || y < 0 || width <= 0 || height <= 0)
                throw new IllegalArgumentException("Invalid proposed detector region");
            if (!Set.of("MATCH_CANDIDATE","UNKNOWN","AMBIGUOUS","ERROR","NOT_APPLICABLE").contains(matchStatus))
                throw new IllegalArgumentException("Invalid retrieval state");
            sku = sku == null ? "" : sku;
            referenceSampleId = referenceSampleId == null ? "" : referenceSampleId;
            if (!sku.isEmpty() && !sku.matches("[A-Za-z0-9_./:-]{1,128}"))
                throw new IllegalArgumentException("Invalid proposed SKU");
            if (!referenceSampleId.isEmpty() && !referenceSampleId.matches("[A-Za-z0-9_./:-]{1,128}"))
                throw new IllegalArgumentException("Invalid Marqo reference ID");
            if (!Double.isFinite(cosine) || cosine < -1 || cosine > 1)
                throw new IllegalArgumentException("Invalid proposal cosine");
            checkpointSha256 = checkpointSha256 == null ? "" : checkpointSha256;
            catalogSha256 = catalogSha256 == null ? "" : catalogSha256;
            if ((!checkpointSha256.isEmpty() && !SHA.matcher(checkpointSha256).matches()) ||
                    (!catalogSha256.isEmpty() && !SHA.matcher(catalogSha256).matches()) ||
                    catalogVersion < 0)
                throw new IllegalArgumentException("Invalid proposal catalog fingerprint");
            executionRoute = executionRoute == null ? "" : executionRoute;
            if (executionRoute.length() > 100 || executionRoute.indexOf('\0') >= 0)
                throw new IllegalArgumentException("Invalid execution route");
            if ("MATCH_CANDIDATE".equals(matchStatus) &&
                    (sku.isEmpty() || referenceSampleId.isEmpty() || catalogSha256.isEmpty()
                    || checkpointSha256.isEmpty()))
                throw new IllegalArgumentException("Candidate requires catalog provenance");
            if (!"MATCH_CANDIDATE".equals(matchStatus) && (!sku.isEmpty() || !referenceSampleId.isEmpty()))
                throw new IllegalArgumentException("Uncertain proposal cannot assign an SKU");
        }
    }

    /** Auditable HUMAN decision on a proposed region, never an automatic training label. */
    public record RegionDecision(String id, RegionProposal originalProposal, String action,
                                 String categoryId, String boxId, String reviewer, Instant reviewedAt) {
        public RegionDecision {
            validateId(id, "decisionId");
            if (originalProposal == null || !Set.of("ACCEPTED", "REJECTED").contains(action))
                throw new IllegalArgumentException("Decision/proposal required");
            reviewer = validText(reviewer, "reviewer", 128);
            if (reviewedAt == null) throw new IllegalArgumentException("Review time required");
            categoryId = categoryId == null ? "" : categoryId;
            boxId = boxId == null ? "" : boxId;
            if (action.equals("ACCEPTED")) {
                validateId(categoryId,"decisionCategoryId");
                validateId(boxId,"decisionBoxId");
            } else if (!categoryId.isEmpty() || !boxId.isEmpty())
                throw new IllegalArgumentException("Rejected proposal cannot assign a box");
        }
    }

    public record Snapshot(long revision, Instant createdAt, List<Category> categories,
                           List<Sample> samples, List<SourceLink> sourceLinks,
                           List<SceneLink> sceneLinks, List<RegionProposal> proposals,
                           List<RegionDecision> decisions) {
        public Snapshot {
            categories = List.copyOf(categories);
            samples = List.copyOf(samples);
            sourceLinks = List.copyOf(sourceLinks);
            sceneLinks = List.copyOf(sceneLinks);
            proposals = List.copyOf(proposals);
            decisions = List.copyOf(decisions);
        }
        public Snapshot(long revision, Instant createdAt, List<Category> categories,
                        List<Sample> samples, List<SourceLink> sourceLinks, List<SceneLink> sceneLinks,
                        List<RegionProposal> proposals) {
            this(revision, createdAt, categories, samples, sourceLinks, sceneLinks, proposals, List.of());
        }
        /** Backwards-compatible constructor before assisted-region proposals. */
        public Snapshot(long revision, Instant createdAt, List<Category> categories,
                        List<Sample> samples, List<SourceLink> sourceLinks, List<SceneLink> sceneLinks) {
            this(revision, createdAt, categories, samples, sourceLinks, sceneLinks, List.of());
        }
        /** Backwards-compatible constructor for pre-synthetic datasets. */
        public Snapshot(long revision, Instant createdAt, List<Category> categories,
                        List<Sample> samples, List<SourceLink> sourceLinks) {
            this(revision, createdAt, categories, samples, sourceLinks, List.of());
        }
        /** Backwards-compatible constructor for revision-1 callers. */
        public Snapshot(long revision, Instant createdAt, List<Category> categories, List<Sample> samples) {
            this(revision, createdAt, categories, samples, List.of());
        }
    }

    public KAIVisualLearningRepository(Path root) throws IOException {
        if (root == null) throw new IllegalArgumentException("Missing repository directory");
        this.root = root.toAbsolutePath().normalize();
        if (Files.isSymbolicLink(this.root)) throw new IOException("Symlinked repository not allowed");
        Files.createDirectories(this.root);
        if (Files.isSymbolicLink(this.root.resolve("assets")) ||
                Files.isSymbolicLink(this.root.resolve("versions")))
            throw new IOException("Symlinked repository structure not allowed");
        Files.createDirectories(this.root.resolve("assets"));
        Files.createDirectories(this.root.resolve("versions"));
    }

    public Path root() { return root; }
    public synchronized Snapshot current() throws IOException {
        Path head = root.resolve("HEAD");
        if (!Files.exists(head)) return new Snapshot(0, Instant.EPOCH, List.of(), List.of());
        if (Files.isSymbolicLink(head)) throw new IOException("Symlink HEAD rejected");
        String[] fields = Files.readString(head, StandardCharsets.UTF_8).strip().split("\\t", -1);
        if (fields.length != 2) throw new IOException("Invalid HEAD");
        long revision = positiveLong(fields[0]);
        if (!SHA.matcher(fields[1]).matches()) throw new IOException("Invalid HEAD checksum");
        Snapshot data = revision(revision);
        if (!sha256(Files.readAllBytes(manifestPath(revision))).equals(fields[1]))
            throw new IOException("HEAD checksum mismatch");
        return data;
    }

    public synchronized Snapshot revision(long revision) throws IOException {
        if (revision == 0) return new Snapshot(0, Instant.EPOCH, List.of(), List.of());
        Path manifest = manifestPath(revision);
        Path checksum = manifest.getParent().resolve("manifest.sha256");
        if (Files.isSymbolicLink(manifest) || Files.isSymbolicLink(checksum))
            throw new IOException("Symlink snapshot rejected");
        if (!Files.isRegularFile(manifest) || !Files.isRegularFile(checksum))
            throw new IOException("Unknown revision: " + revision);
        byte[] bytes = Files.readAllBytes(manifest);
        String expected = Files.readString(checksum, StandardCharsets.UTF_8).trim();
        if (!sha256(bytes).equals(expected)) throw new IOException("Snapshot integrity check failed");
        return decodeManifest(new String(bytes, StandardCharsets.UTF_8), revision);
    }

    public synchronized Editor edit() throws IOException { return new Editor(current()); }

    /** Creates a *new* revision from an older snapshot; never mutates historic snapshots. */
    public synchronized Snapshot restore(long previousRevision) throws IOException {
        Editor editor = new Editor(current());
        Snapshot old = revision(previousRevision);
        editor.categories.clear();
        for (Category c : old.categories) editor.categories.put(c.id(), c);
        editor.samples.clear();
        for (Sample s : old.samples) editor.samples.put(s.id(), s);
        editor.sourceLinks.clear();
        for (SourceLink link : old.sourceLinks) editor.sourceLinks.put(link.imageId, link);
        editor.sceneLinks.clear();
        for (SceneLink scene : old.sceneLinks) editor.sceneLinks.put(scene.sceneImageId, scene);
        editor.proposals.clear();
        for (RegionProposal suggestion : old.proposals) editor.proposals.put(suggestion.id(), suggestion);
        editor.decisions.clear();
        for (RegionDecision decision : old.decisions) editor.decisions.put(decision.id(), decision);
        return editor.commit();
    }

    public final class Editor {
        private final long baseRevision;
        private final LinkedHashMap<String, Category> categories = new LinkedHashMap<>();
        private final LinkedHashMap<String, Sample> samples = new LinkedHashMap<>();
        private final LinkedHashMap<String, SourceLink> sourceLinks = new LinkedHashMap<>();
        private final LinkedHashMap<String, SceneLink> sceneLinks = new LinkedHashMap<>();
        private final LinkedHashMap<String, RegionProposal> proposals = new LinkedHashMap<>();
        private final LinkedHashMap<String, RegionDecision> decisions = new LinkedHashMap<>();
        private Editor(Snapshot source) {
            baseRevision = source.revision;
            for (Category c : source.categories) categories.put(c.id, c);
            for (Sample s : source.samples) samples.put(s.id, s);
            for (SourceLink link : source.sourceLinks) sourceLinks.put(link.imageId, link);
            for (SceneLink scene : source.sceneLinks) sceneLinks.put(scene.sceneImageId, scene);
            for (RegionProposal suggestion : source.proposals) proposals.put(suggestion.id(), suggestion);
            for (RegionDecision d : source.decisions) decisions.put(d.id(), d);
        }
        public long baseRevision() { return baseRevision; }
        public List<Category> categories() { return List.copyOf(categories.values()); }
        public List<Sample> samples() { return List.copyOf(samples.values()); }
        public List<SourceLink> sourceLinks() { return List.copyOf(sourceLinks.values()); }
        public List<SceneLink> sceneLinks() { return List.copyOf(sceneLinks.values()); }
        public List<RegionProposal> proposals() { return List.copyOf(proposals.values()); }
        public List<RegionDecision> decisions() { return List.copyOf(decisions.values()); }
        public Editor putRegionDecision(RegionDecision decision) {
            if (decision == null || !proposals.containsKey(decision.originalProposal().id()) ||
                    !proposals.get(decision.originalProposal().id()).equals(decision.originalProposal()))
                throw new IllegalArgumentException("Decision must reference an unchanged, pending proposal");
            if (decisions.containsKey(decision.id()) || decisions.values().stream()
                    .anyMatch(d -> d.originalProposal().id().equals(decision.originalProposal().id())))
                throw new IllegalArgumentException("Proposal was already reviewed");
            Sample img = get(decision.originalProposal().imageId());
            if (!img.sha256().equals(decision.originalProposal().imageSha256()))
                throw new IllegalArgumentException("Stale proposal image");
            if (decision.action().equals("ACCEPTED") && (!categories.containsKey(decision.categoryId()) ||
                    img.boxes().stream().noneMatch(b -> b.id().equals(decision.boxId()) &&
                            b.categoryId().equals(decision.categoryId()))))
                throw new IllegalArgumentException("Accepted decision requires explicit matching annotation");
            decisions.put(decision.id(), decision);
            proposals.remove(decision.originalProposal().id());
            return this;
        }
        /** Suggestions are proposals ONLY: never mutate a reviewed box or class. */
        public Editor putRegionProposal(RegionProposal proposal) {
            if (proposal == null) throw new IllegalArgumentException("Missing proposed region");
            Sample image = get(proposal.imageId());
            if (!image.sha256().equals(proposal.imageSha256()))
                throw new IllegalArgumentException("Proposal does not belong to image bytes");
            if (image.split() == Split.VALIDATION || image.split() == Split.TEST ||
                    image.review() == Review.APPROVED)
                throw new IllegalStateException("Do not introduce proposals into holdout/approved images");
            if (proposals.containsKey(proposal.id()))
                throw new IllegalArgumentException("Duplicate region proposal ID");
            proposals.put(proposal.id(), proposal);
            return this;
        }
        /**
         * Replace only *pending* proposals produced by one advisory algorithm.
         * This leaves other detector proposals and all historical human decisions
         * untouched. The caller must not convert proposals into training labels.
         */
        public Editor replaceRegionProposalsForDetector(String imageId, String detectorId,
                List<RegionProposal> replacements) {
            Sample image = get(imageId);
            if (image.review() == Review.APPROVED || image.split() == Split.VALIDATION ||
                    image.split() == Split.TEST)
                throw new IllegalStateException("No proposals into approved/holdout samples");
            if (detectorId == null || detectorId.isBlank() || replacements == null)
                throw new IllegalArgumentException("Missing replacement detector/proposals");
            Set<String> ids = new LinkedHashSet<>();
            for (RegionProposal proposal : replacements) {
                if (proposal == null || !proposal.imageId().equals(imageId) ||
                        !proposal.detectorId().equals(detectorId) || !ids.add(proposal.id()) ||
                        !proposal.imageSha256().equals(image.sha256()) ||
                        decisions.values().stream().anyMatch(d -> d.originalProposal().id().equals(proposal.id())))
                    throw new IllegalArgumentException("Invalid, duplicate or reviewed replacement proposal");
            }
            proposals.values().removeIf(p -> p.imageId().equals(imageId) &&
                    p.detectorId().equals(detectorId));
            for (RegionProposal proposal : replacements) putRegionProposal(proposal);
            return this;
        }

        /** Re-running proposals replaces only advisory records for one image. */
        public Editor clearRegionProposals(String imageId) {
            get(imageId);
            proposals.values().removeIf(p -> p.imageId().equals(imageId));
            return this;
        }
        /** Record deterministic compositor output in the same atomic dataset revision. */
        public Editor putSceneLink(SceneLink link) {
            if (link == null) throw new IllegalArgumentException("Null synthetic provenance");
            get(link.sceneImageId);
            sceneLinks.put(link.sceneImageId, link);
            return this;
        }

        /** Explicit, versioned provenance; no annotation is inferred or approved. */
        public Editor putSourceLink(SourceLink link) {
            if (link == null) throw new IllegalArgumentException("Null provenance");
            Sample image = get(link.imageId);
            if (!image.sha256.equals(link.imageSha256))
                throw new IllegalArgumentException("Provenance/image hash mismatch");
            sourceLinks.put(link.imageId, link);
            return this;
        }
        public Editor removeSourceLink(String imageId) {
            sourceLinks.remove(imageId);
            return this;
        }

        public Editor putCategory(String id, String name) {
            Category cat = new Category(id, name);
            Category former = categories.put(id, cat);
            if (former != null && !former.equals(cat)) {
                for (Sample sample : new ArrayList<>(samples.values()))
                    if (sample.boxes.stream().anyMatch(box -> box.categoryId.equals(id)))
                        samples.put(sample.id, sample.withReview(Review.DRAFT));
            }
            return this;
        }
        public Editor removeCategory(String id) {
            for (Sample sample : samples.values())
                for (Box b : sample.boxes) if (b.categoryId.equals(id))
                    throw new IllegalStateException("Category referenced by box: " + id);
            categories.remove(id);
            return this;
        }
        public String importImage(Path imagePath, String sampleId, String groupId) throws IOException {
            validateId(sampleId, "sampleId");
            if (samples.containsKey(sampleId)) throw new IllegalArgumentException("Duplicate sample ID");
            if (imagePath == null || !Files.isRegularFile(imagePath, LinkOption.NOFOLLOW_LINKS))
                throw new IOException("Image missing or symlinked");
            long size = Files.size(imagePath);
            if (size <= 0 || size > MAX_IMAGE_BYTES) throw new IOException("Image outside size limit");
            String sourceName = imagePath.getFileName().toString();
            int width, height;
            String format;
            try (ImageInputStream stream = ImageIO.createImageInputStream(imagePath.toFile())) {
                if (stream == null) throw new IOException("Cannot open image");
                var readers = ImageIO.getImageReaders(stream);
                if (!readers.hasNext()) throw new IOException("Unsupported or invalid image");
                ImageReader reader = readers.next();
                try {
                    reader.setInput(stream, true, true);
                    width = reader.getWidth(0);
                    height = reader.getHeight(0);
                    String kind = reader.getFormatName().toLowerCase(Locale.ROOT);
                    format = kind.equals("jpeg") || kind.equals("jpg") ? "jpg"
                            : kind.equals("png") ? "png" : kind.equals("bmp") ? "bmp" : "";
                } finally { reader.dispose(); }
            }
            if (format.isEmpty() || width < 1 || height < 1 || width > MAX_DIMENSION || height > MAX_DIMENSION)
                throw new IOException("Image type/dimensions unsupported");
            String digest = sha256(imagePath);
            Path destination = root.resolve("assets").resolve(digest + "." + format);
            if (Files.isSymbolicLink(destination)) throw new IOException("Symlink asset rejected");
            if (Files.exists(destination)) {
                if (!sha256(destination).equals(digest)) throw new IOException("Existing asset corrupted");
            } else {
                Path temp = Files.createTempFile(root.resolve("assets"), ".import-", ".tmp");
                try {
                    Files.copy(imagePath, temp, StandardCopyOption.REPLACE_EXISTING);
                    if (!sha256(temp).equals(digest)) throw new IOException("Image changed while importing");
                    move(temp, destination);
                } finally { Files.deleteIfExists(temp); }
            }
            Sample sample = new Sample(sampleId, digest, format, width, height,
                    sourceName, groupId, Split.UNASSIGNED, Review.DRAFT, List.of());
            samples.put(sampleId, sample);
            return sampleId;
        }
        public Editor removeImage(String id) {
            samples.remove(id);
            sourceLinks.remove(id);
            sceneLinks.remove(id);
            proposals.values().removeIf(p -> p.imageId().equals(id));
            decisions.values().removeIf(d -> d.originalProposal().imageId().equals(id));
            return this;
        }
        public Editor setSplit(String id, Split split) {
            Sample old = get(id); samples.put(id, old.withSplit(split)); return this;
        }
        public Editor setReview(String id, Review review) {
            Sample old = get(id);
            if (review == Review.APPROVED && old.boxes.isEmpty())
                throw new IllegalStateException("Cannot approve an image without annotations");
            samples.put(id, old.withReview(review)); return this;
        }
        public Editor putBox(String imageId, Box box) {
            Sample old = get(imageId);
            if (!categories.containsKey(box.categoryId)) throw new IllegalArgumentException("Unknown category");
            ensureBounds(box, old);
            List<Box> boxes = new ArrayList<>(old.boxes);
            boxes.removeIf(b -> b.id.equals(box.id));
            boxes.add(box);
            samples.put(imageId, old.withBoxes(boxes));
            return this;
        }
        public Editor removeBox(String imageId, String boxId) {
            Sample old = get(imageId);
            List<Box> boxes = new ArrayList<>(old.boxes);
            boxes.removeIf(b -> b.id.equals(boxId));
            samples.put(imageId, old.withBoxes(boxes));
            return this;
        }
        /** Read a staged image in O(1), including images imported in this editor. */
        public Sample sample(String id) { return get(id); }
        private Sample get(String id) {
            Sample s = samples.get(id);
            if (s == null) throw new IllegalArgumentException("Unknown sample: " + id);
            return s;
        }
        public Snapshot commit() throws IOException {
            synchronized (KAIVisualLearningRepository.this) {
                validateDataset(categories, samples, sourceLinks, sceneLinks, proposals, decisions);
                Path lockPath = root.resolve(".write-lock");
                if (Files.isSymbolicLink(lockPath)) throw new IOException("Symlink lock rejected");
                try (FileChannel channel = FileChannel.open(lockPath, StandardOpenOption.CREATE, StandardOpenOption.WRITE);
                     FileLock ignored = channel.lock()) {
                    long live = current().revision;
                    if (live != baseRevision)
                        throw new ConcurrentModificationException("Dataset changed: expected " + baseRevision + " but got " + live);
                    long next = live + 1;
                    Instant now = Instant.now();
                    byte[] manifest = encodeManifest(new Snapshot(next, now,
                            List.copyOf(categories.values()), List.copyOf(samples.values()),
                            List.copyOf(sourceLinks.values()), List.copyOf(sceneLinks.values()),
                            List.copyOf(proposals.values()), List.copyOf(decisions.values()))).getBytes(StandardCharsets.UTF_8);
                    String digest = sha256(manifest);
                    Path folder = root.resolve("versions").resolve(versionDir(next));
                    if (Files.exists(folder)) throw new IOException("Revision folder already exists");
                    Path staging = Files.createTempDirectory(root.resolve("versions"), ".snapshot-");
                    try {
                        Files.write(staging.resolve("manifest.tsv"), manifest, StandardOpenOption.CREATE_NEW);
                        Files.writeString(staging.resolve("manifest.sha256"), digest + "\n", StandardCharsets.UTF_8,
                                StandardOpenOption.CREATE_NEW);
                        move(staging, folder);
                    } finally {
                        if (Files.isDirectory(staging)) {
                            Files.deleteIfExists(staging.resolve("manifest.tsv"));
                            Files.deleteIfExists(staging.resolve("manifest.sha256"));
                            Files.deleteIfExists(staging);
                        }
                    }
                    Path tmpHead = Files.createTempFile(root, ".head-", ".tmp");
                    try {
                        Files.writeString(tmpHead, next + "\t" + digest + "\n", StandardCharsets.UTF_8);
                        move(tmpHead, root.resolve("HEAD"));
                    } finally { Files.deleteIfExists(tmpHead); }
                    return current();
                }
            }
        }
    }

    public Path assetPath(Sample sample) {
        return root.resolve("assets").resolve(sample.sha256 + "." + sample.format);
    }
    /** Verify only the photo opened in Swing; avoids rehashing an entire large dataset per click. */
    public synchronized void verifyAsset(Sample sample) throws IOException {
        Path path = assetPath(sample);
        if (Files.isSymbolicLink(path) || !Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)
                || !sha256(path).equals(sample.sha256))
            throw new IOException("Corrupted/missing image asset: " + sample.id);
    }
    /** Run before training/export; catches tampering with immutable photographic evidence. */
    public synchronized void verifyAssets(Snapshot snapshot) throws IOException {
        for (Sample sample : snapshot.samples) {
            Path path = assetPath(sample);
            if (Files.isSymbolicLink(path) || !Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)
                    || !sha256(path).equals(sample.sha256))
                throw new IOException("Corrupted/missing image asset: " + sample.id);
        }
    }
    private static void validateDataset(Map<String,Category> categories, Map<String,Sample> samples,
                                        Map<String,SourceLink> sourceLinks,
                                        Map<String,SceneLink> sceneLinks,
                                        Map<String,RegionProposal> proposals,
                                        Map<String,RegionDecision> decisions) {
        Set<String> reviewedProposalIds = new LinkedHashSet<>();
        for (RegionDecision decision : decisions.values()) {
            RegionProposal proposed = decision.originalProposal();
            Sample sample = samples.get(proposed.imageId());
            if (sample == null || !sample.sha256().equals(proposed.imageSha256()) ||
                    !reviewedProposalIds.add(proposed.id()) || proposals.containsKey(proposed.id()))
                throw new IllegalStateException("Invalid/duplicate reviewed proposal: " + proposed.id());
            if (decision.action().equals("ACCEPTED") && !categories.containsKey(decision.categoryId()))
                throw new IllegalStateException("Accepted decision category is missing");
        }
        for (RegionProposal proposal : proposals.values()) {
            Sample sample = samples.get(proposal.imageId());
            if (sample == null || !sample.sha256().equals(proposal.imageSha256()) ||
                    sample.split() == Split.VALIDATION || sample.split() == Split.TEST ||
                    sample.review() == Review.APPROVED ||
                    proposal.x() + proposal.width() > sample.width() + 1e-7 ||
                    proposal.y() + proposal.height() > sample.height() + 1e-7)
                throw new IllegalStateException("Invalid/stale/unreviewed proposal: " + proposal.id());
        }
        for (SceneLink scene : sceneLinks.values()) {
            if (scene.objects().isEmpty()) throw new IllegalStateException("Synthetic scene has no objects");
            Sample target = samples.get(scene.sceneImageId());
            if (target == null || target.split() != Split.TRAIN || !"png".equals(target.format()))
                throw new IllegalStateException("Synthetic scene must be a TRAIN PNG");
            if (scene.sourceRevision() >= 1_000_000_000L) throw new IllegalStateException("Invalid source revision");
            Set<String> boxIds = new LinkedHashSet<>();
            for (SceneObject obj : scene.objects()) {
                if (!boxIds.add(obj.renderedBox().id()))
                    throw new IllegalStateException("Repeated object in synthetic scene");
                Sample source = samples.get(obj.sourceImageId());
                if (source == null || !source.sha256().equals(obj.sourceSha256())
                        || source.review() != Review.APPROVED || source.split() != Split.TRAIN
                        || sceneLinks.containsKey(source.id()))
                    throw new IllegalStateException("Synthetic scene requires original APPROVED TRAIN source");
                boolean matched = source.boxes().contains(obj.sourceRegion());
                if (!matched || !target.boxes().contains(obj.renderedBox()))
                    throw new IllegalStateException("Synthetic boxes/source annotations changed");
            }
            if (target.boxes().size() != scene.objects().size())
                throw new IllegalStateException("Synthetic scene box count mismatch");
        }
        for (SourceLink link : sourceLinks.values()) {
            Sample sample = samples.get(link.imageId);
            if (sample == null || !sample.sha256.equals(link.imageSha256))
                throw new IllegalStateException("Source provenance without matching image: " + link.imageId);
        }
        Map<String, Split> groupSplits = new LinkedHashMap<>();
        Map<String, Split> imageSplits = new LinkedHashMap<>();
        for (Sample sample : samples.values()) {
            Set<String> boxIds = new LinkedHashSet<>();
            for (Box box : sample.boxes) {
                if (!categories.containsKey(box.categoryId)) throw new IllegalStateException("Unknown annotated category");
                if (!boxIds.add(box.id)) throw new IllegalStateException("Duplicate box ID in image");
                ensureBounds(box, sample);
            }
            if (sample.review == Review.APPROVED && sample.boxes.isEmpty())
                throw new IllegalStateException("Approved image has no annotations");
            // Grouping protects correlated shots of the same scene from train/test leakage.
            if (sample.split != Split.UNASSIGNED) {
                if (!sample.groupId.isEmpty()) {
                    Split old = groupSplits.putIfAbsent(sample.groupId, sample.split);
                    if (old != null && old != sample.split)
                        throw new IllegalStateException("Data leakage: group " + sample.groupId + " spans splits");
                }
                Split oldPhoto = imageSplits.putIfAbsent(sample.sha256, sample.split);
                if (oldPhoto != null && oldPhoto != sample.split)
                    throw new IllegalStateException("Data leakage: identical photographs span splits");
            }
        }
    }
    private static void ensureBounds(Box box, Sample image) {
        if (box.x + box.width > image.width + 1e-7 || box.y + box.height > image.height + 1e-7)
            throw new IllegalArgumentException("Box outside image: " + box.id);
    }
    private static void validateId(String id, String field) {
        if (id == null || !ID.matcher(id).matches()) throw new IllegalArgumentException("Invalid " + field);
    }
    private static String validText(String s, String field, int maxLength) {
        if (s == null || s.isBlank() || s.length() > maxLength || s.indexOf('\0') >= 0)
            throw new IllegalArgumentException("Invalid " + field);
        return s;
    }
    private static String enc(String s) {
        return s.isEmpty() ? "-" : Base64.getUrlEncoder().withoutPadding().encodeToString(s.getBytes(StandardCharsets.UTF_8));
    }
    private static String dec(String s) {
        if (s.equals("-")) return "";
        return new String(Base64.getUrlDecoder().decode(s), StandardCharsets.UTF_8);
    }
    private static String encodeManifest(Snapshot snapshot) {
        StringBuilder b = new StringBuilder(MAGIC).append('\n')
                .append("REV\t").append(snapshot.revision).append('\t').append(snapshot.createdAt).append('\n');
        for (Category cat : snapshot.categories)
            b.append("CAT\t").append(enc(cat.id)).append('\t').append(enc(cat.name)).append('\n');
        for (Sample sample : snapshot.samples) {
            b.append("IMG\t").append(enc(sample.id)).append('\t').append(sample.sha256)
                    .append('\t').append(sample.format).append('\t').append(sample.width).append('\t').append(sample.height)
                    .append('\t').append(enc(sample.originalName)).append('\t').append(enc(sample.groupId))
                    .append('\t').append(sample.split).append('\t').append(sample.review).append('\n');
            for (Box box : sample.boxes)
                b.append("BOX\t").append(enc(sample.id)).append('\t').append(enc(box.id)).append('\t')
                        .append(enc(box.categoryId)).append('\t').append(box.x).append('\t').append(box.y)
                        .append('\t').append(box.width).append('\t').append(box.height).append('\n');
        }
        for (SourceLink link : snapshot.sourceLinks)
            b.append("SRC\t").append(enc(link.imageId)).append('\t').append(enc(link.sku))
                    .append('\t').append(enc(link.referenceSampleId)).append('\t').append(enc(link.modelId))
                    .append('\t').append(link.checkpointSha256).append('\t').append(link.catalogSha256)
                    .append('\t').append(link.catalogVersion).append('\t').append(link.imageSha256).append('\n');
        for (SceneLink scene : snapshot.sceneLinks) {
            b.append("SCN\t").append(enc(scene.sceneImageId)).append('\t').append(scene.seed)
                    .append('\t').append(scene.sourceRevision).append('\t').append(scene.backgroundRgb)
                    .append('\t').append(scene.maxBoundingBoxIoU).append('\t')
                    .append(scene.opaquePolicy).append('\n');
            for (SceneObject obj : scene.objects) {
                Box box = obj.renderedBox;
                b.append("SOB\t").append(enc(scene.sceneImageId)).append('\t')
                        .append(enc(obj.sourceImageId)).append('\t').append(obj.sourceSha256)
                        .append('\t').append(enc(obj.sourceBoxId)).append('\t').append(enc(obj.categoryId))
                        .append('\t').append(enc(box.id())).append('\t').append(box.x())
                        .append('\t').append(box.y()).append('\t').append(box.width())
                        .append('\t').append(box.height()).append('\t').append(obj.rectangularPaste)
                        .append('\t').append(obj.sourceRegion.x()).append('\t').append(obj.sourceRegion.y())
                        .append('\t').append(obj.sourceRegion.width()).append('\t')
                        .append(obj.sourceRegion.height()).append('\n');
            }
        }
        for (RegionDecision decision : snapshot.decisions()) {
            RegionProposal proposal = decision.originalProposal();
            b.append("RVD\t").append(enc(decision.id())).append('\t')
                    .append(decision.action()).append('\t').append(enc(decision.categoryId()))
                    .append('\t').append(enc(decision.boxId())).append('\t')
                    .append(enc(decision.reviewer())).append('\t').append(decision.reviewedAt())
                    .append('\t').append(enc(proposal.id())).append('\t')
                    .append(enc(proposal.imageId())).append('\t').append(proposal.imageSha256())
                    .append('\t').append(enc(proposal.detectorId())).append('\t')
                    .append(proposal.detectorClassId()).append('\t').append(proposal.detectorConfidence())
                    .append('\t').append(proposal.x()).append('\t').append(proposal.y())
                    .append('\t').append(proposal.width()).append('\t').append(proposal.height())
                    .append('\t').append(proposal.matchStatus()).append('\t').append(enc(proposal.sku()))
                    .append('\t').append(enc(proposal.referenceSampleId())).append('\t')
                    .append(proposal.cosine()).append('\t').append(proposal.checkpointSha256())
                    .append('\t').append(proposal.catalogSha256()).append('\t')
                    .append(proposal.catalogVersion()).append('\t')
                    .append(enc(proposal.executionRoute())).append('\n');
        }
        for (RegionProposal proposal : snapshot.proposals()) {
            b.append("PRP\t").append(enc(proposal.id())).append('\t')
                    .append(enc(proposal.imageId())).append('\t').append(proposal.imageSha256())
                    .append('\t').append(enc(proposal.detectorId()))
                    .append('\t').append(proposal.detectorClassId())
                    .append('\t').append(proposal.detectorConfidence())
                    .append('\t').append(proposal.x()).append('\t').append(proposal.y())
                    .append('\t').append(proposal.width()).append('\t').append(proposal.height())
                    .append('\t').append(proposal.matchStatus())
                    .append('\t').append(enc(proposal.sku()))
                    .append('\t').append(enc(proposal.referenceSampleId()))
                    .append('\t').append(proposal.cosine())
                    .append('\t').append(proposal.checkpointSha256())
                    .append('\t').append(proposal.catalogSha256())
                    .append('\t').append(proposal.catalogVersion())
                    .append('\t').append(enc(proposal.executionRoute())).append('\n');
        }
        return b.toString();
    }
    private static Snapshot decodeManifest(String text, long expectedRevision) throws IOException {
        try {
            String[] lines = text.split("\n", -1);
            if (lines.length < 3 || !lines[0].equals(MAGIC)) throw new IOException("Unknown dataset format");
            String[] header = lines[1].split("\t", -1);
            if (header.length != 3 || !header[0].equals("REV") || Long.parseLong(header[1]) != expectedRevision)
                throw new IOException("Invalid manifest revision");
            Instant when = Instant.parse(header[2]);
            LinkedHashMap<String,Category> categories = new LinkedHashMap<>();
            LinkedHashMap<String,Sample> samples = new LinkedHashMap<>();
            LinkedHashMap<String,SourceLink> sourceLinks = new LinkedHashMap<>();
            LinkedHashMap<String,SceneLink> sceneLinks = new LinkedHashMap<>();
            LinkedHashMap<String,RegionProposal> proposals = new LinkedHashMap<>();
            LinkedHashMap<String,RegionDecision> decisions = new LinkedHashMap<>();
            for (int n=2;n<lines.length;n++) {
                if (lines[n].isEmpty()) continue;
                String[] fields = lines[n].split("\t", -1);
                switch (fields[0]) {
                    case "CAT" -> {
                        if (fields.length != 3) throw new IOException("Invalid CAT");
                        Category category = new Category(dec(fields[1]), dec(fields[2]));
                        if (categories.putIfAbsent(category.id, category) != null) throw new IOException("Duplicate category");
                    }
                    case "IMG" -> {
                        if (fields.length != 10) throw new IOException("Invalid IMG");
                        Sample sample = new Sample(dec(fields[1]), fields[2], fields[3],
                                Integer.parseInt(fields[4]), Integer.parseInt(fields[5]), dec(fields[6]), dec(fields[7]),
                                Split.valueOf(fields[8]), Review.valueOf(fields[9]), List.of());
                        if (samples.putIfAbsent(sample.id, sample) != null) throw new IOException("Duplicate image");
                    }
                    case "BOX" -> {
                        if (fields.length != 8) throw new IOException("Invalid BOX");
                        String imageId = dec(fields[1]);
                        Sample image = samples.get(imageId);
                        if (image == null) throw new IOException("BOX before/without IMG");
                        Box box = new Box(dec(fields[2]), dec(fields[3]), Double.parseDouble(fields[4]),
                                Double.parseDouble(fields[5]), Double.parseDouble(fields[6]), Double.parseDouble(fields[7]));
                        List<Box> boxes = new ArrayList<>(image.boxes);
                        boxes.add(box);
                        samples.put(imageId, new Sample(image.id,image.sha256,image.format,image.width,image.height,
                                image.originalName,image.groupId,image.split,image.review,boxes));
                    }
                    case "SRC" -> {
                        if (fields.length != 9) throw new IOException("Invalid SRC");
                        SourceLink link = new SourceLink(dec(fields[1]), dec(fields[2]), dec(fields[3]),
                                dec(fields[4]), fields[5], fields[6], Long.parseLong(fields[7]), fields[8]);
                        if (sourceLinks.putIfAbsent(link.imageId,link) != null)
                            throw new IOException("Duplicate source link");
                    }
                    case "SCN" -> {
                        if (fields.length != 7) throw new IOException("Invalid SCN");
                        SceneLink scene = new SceneLink(dec(fields[1]), Long.parseLong(fields[2]),
                                Long.parseLong(fields[3]), Integer.parseInt(fields[4]),
                                Double.parseDouble(fields[5]), fields[6], List.of());
                        // The initial SCN record may have zero objects until SOB lines are parsed.
                        if (sceneLinks.putIfAbsent(scene.sceneImageId(), scene) != null)
                            throw new IOException("Duplicate SCN");
                    }
                    case "SOB" -> {
                        if (fields.length != 16) throw new IOException("Invalid SOB");
                        String sceneId = dec(fields[1]);
                        SceneLink former = sceneLinks.get(sceneId);
                        if (former == null) throw new IOException("SOB before SCN");
                        if (!fields[11].equals("true") && !fields[11].equals("false"))
                            throw new IOException("Invalid synthetic paste flag");
                        Box box = new Box(dec(fields[6]), dec(fields[5]), Double.parseDouble(fields[7]),
                                Double.parseDouble(fields[8]), Double.parseDouble(fields[9]), Double.parseDouble(fields[10]));
                        Box originalRegion = new Box(dec(fields[4]), dec(fields[5]), Double.parseDouble(fields[12]),
                                Double.parseDouble(fields[13]), Double.parseDouble(fields[14]), Double.parseDouble(fields[15]));
                        SceneObject obj = new SceneObject(dec(fields[2]), fields[3], dec(fields[4]),
                                dec(fields[5]), originalRegion, box, Boolean.parseBoolean(fields[11]));
                        List<SceneObject> expanded = new ArrayList<>(former.objects());
                        expanded.add(obj);
                        sceneLinks.put(sceneId, new SceneLink(sceneId, former.seed(), former.sourceRevision(),
                                former.backgroundRgb(), former.maxBoundingBoxIoU(), former.opaquePolicy(), expanded));
                    }
                    case "RVD" -> {
                        if (fields.length != 25) throw new IOException("Invalid RVD");
                        RegionProposal original = new RegionProposal(dec(fields[7]), dec(fields[8]), fields[9],
                                dec(fields[10]), Integer.parseInt(fields[11]), Double.parseDouble(fields[12]),
                                Double.parseDouble(fields[13]), Double.parseDouble(fields[14]),
                                Double.parseDouble(fields[15]), Double.parseDouble(fields[16]),
                                fields[17], dec(fields[18]), dec(fields[19]), Double.parseDouble(fields[20]),
                                fields[21], fields[22], Long.parseLong(fields[23]), dec(fields[24]));
                        RegionDecision decision = new RegionDecision(dec(fields[1]), original, fields[2],
                                dec(fields[3]), dec(fields[4]), dec(fields[5]), Instant.parse(fields[6]));
                        if (decisions.putIfAbsent(decision.id(), decision) != null)
                            throw new IOException("Duplicate RVD");
                    }
                    case "PRP" -> {
                        if (fields.length != 19) throw new IOException("Invalid PRP");
                        RegionProposal proposal = new RegionProposal(dec(fields[1]), dec(fields[2]), fields[3],
                                dec(fields[4]), Integer.parseInt(fields[5]), Double.parseDouble(fields[6]),
                                Double.parseDouble(fields[7]), Double.parseDouble(fields[8]),
                                Double.parseDouble(fields[9]), Double.parseDouble(fields[10]),
                                fields[11], dec(fields[12]), dec(fields[13]), Double.parseDouble(fields[14]),
                                fields[15], fields[16], Long.parseLong(fields[17]), dec(fields[18]));
                        if (proposals.putIfAbsent(proposal.id(),proposal) != null)
                            throw new IOException("Duplicate proposal ID");
                    }
                    default -> throw new IOException("Unknown record type");
                }
            }
            validateDataset(categories,samples,sourceLinks,sceneLinks,proposals,decisions);
            return new Snapshot(expectedRevision,when,List.copyOf(categories.values()),
                    List.copyOf(samples.values()),List.copyOf(sourceLinks.values()),List.copyOf(sceneLinks.values()),
                    List.copyOf(proposals.values()),List.copyOf(decisions.values()));
        } catch (IllegalArgumentException | IllegalStateException ex) { throw new IOException("Malformed dataset manifest",ex); }
    }
    private Path manifestPath(long version) throws IOException {
        if (version <= 0) throw new IOException("Revision must be positive");
        return root.resolve("versions").resolve(versionDir(version)).resolve("manifest.tsv");
    }
    private static String versionDir(long v) { return String.format(Locale.ROOT,"v%09d",v); }
    private static long positiveLong(String field) throws IOException {
        try { long n=Long.parseLong(field); if (n <= 0) throw new NumberFormatException(); return n; }
        catch (NumberFormatException ex) { throw new IOException("Invalid revision",ex); }
    }
    private static String sha256(Path path) throws IOException {
        MessageDigest m = digest();
        try (var in = Files.newInputStream(path)) {
            byte[] buffer = new byte[65536]; int read;
            while ((read=in.read(buffer)) >= 0) { if(read>0)m.update(buffer,0,read); }
        }
        return hex(m.digest());
    }
    private static String sha256(byte[] bytes) { return hex(digest().digest(bytes)); }
    private static MessageDigest digest() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
    }
    private static String hex(byte[] bytes) {
        StringBuilder b = new StringBuilder(bytes.length*2);
        for (byte c:bytes) b.append(String.format(Locale.ROOT,"%02x",c & 0xff));
        return b.toString();
    }
    private static void move(Path from, Path to) throws IOException {
        try { Files.move(from,to,StandardCopyOption.ATOMIC_MOVE,StandardCopyOption.REPLACE_EXISTING); }
        catch (AtomicMoveNotSupportedException ex) { Files.move(from,to,StandardCopyOption.REPLACE_EXISTING); }
    }
}
