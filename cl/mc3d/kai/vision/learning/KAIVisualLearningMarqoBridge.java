package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.HashSet;
import java.util.Set;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Explicit, read-only association of original Marqo SKU catalog references to
 * pictures in the independent YOLOX learning repository. No inference, embeddings,
 * auto-bounding-boxes, training, CSF/Grid, or modification of .kaimsku.
 *
 * .kaimsku stores vectors, not the source photographs: caller MUST supply each
 * actual photograph. Import records provenance only; human-reviewed annotations
 * are managed by the learning repository in later iterations.
 */
public final class KAIVisualLearningMarqoBridge {
    public record ReferencePhoto(String sku, String marqoReferenceSampleId,
                                 Path photo, String learningImageId, String groupId) {
        public ReferencePhoto {
            Objects.requireNonNull(photo, "photo");
            Objects.requireNonNull(sku, "sku");
            Objects.requireNonNull(marqoReferenceSampleId, "marqoReferenceSampleId");
            Objects.requireNonNull(learningImageId, "learningImageId");
        }
    }
    /** Explicit checksum required for autonomous import; never inferred from a label. */
    public record VerifiedReferencePhoto(ReferencePhoto reference, String expectedSha256) {
        public VerifiedReferencePhoto {
            Objects.requireNonNull(reference, "reference");
            if (expectedSha256 == null || !expectedSha256.matches("[0-9a-f]{64}"))
                throw new IllegalArgumentException("MARQO_LEARNING_INVALID_VERIFIED_SHA256");
        }
    }
    public record ImportResult(long datasetRevision, long catalogVersion,
                               int importedImages, String catalogSha256) {}
    public enum LinkStatus { CURRENT, CATALOG_CHANGED, CHECKPOINT_MISMATCH, MODEL_MISMATCH,
                             REFERENCE_MISSING, CATALOG_VERSION_CHANGED }
    public record LinkCheck(String learningImageId, String sku, String referenceSampleId,
                            LinkStatus status) {}
    public record Verification(long datasetRevision, int linkedImages, List<LinkCheck> links) {
        public Verification { links=List.copyOf(links); }
    }

    private final KAIVisualLearningRepository repository;
    private final Path catalogFile;
    private final String checkpointSha256;
    private final KAIMarqoSkuCatalog catalog;
    private final String catalogSha256;

    public KAIVisualLearningMarqoBridge(KAIVisualLearningRepository repository,
                                        Path originalCatalog, String checkpointSha256) throws IOException {
        this.repository = Objects.requireNonNull(repository, "repository");
        this.catalogFile = Objects.requireNonNull(originalCatalog, "catalogFile").toAbsolutePath().normalize();
        if (!Files.isRegularFile(catalogFile, LinkOption.NOFOLLOW_LINKS))
            throw new IOException("MARQO_LEARNING_CATALOG_MISSING_OR_SYMLINKED");
        this.catalog = KAIMarqoSkuCatalog.open(catalogFile, checkpointSha256);
        this.checkpointSha256 = catalog.checkpointSha256();
        this.catalogSha256 = KAIMarqoSkuCatalog.fingerprintOfWeights(catalogFile);
    }
    public String catalogSha256() { return catalogSha256; }
    public String checkpointSha256() { return checkpointSha256; }
    public long catalogVersion() { return catalog.version(); }

    /** One immutable dataset snapshot for the entire batch; zero invented training labels. */
    public ImportResult importReferencePhotos(List<ReferencePhoto> entries) throws IOException {
        Objects.requireNonNull(entries, "entries");
        if (entries.isEmpty()) throw new IllegalArgumentException("Empty import batch");
        // Fail fast when a catalog was changed after this bridge instance was initialized.
        assertCatalogUnchanged();
        for (ReferencePhoto entry : entries) {
            Objects.requireNonNull(entry, "entry");
            if (findReference(entry.sku(), entry.marqoReferenceSampleId()) == null)
                throw new IllegalArgumentException("Reference not in pinned Marqo catalog: "
                        + entry.sku() + "/" + entry.marqoReferenceSampleId());
        }
        var editor = repository.edit();
        for (ReferencePhoto entry : entries) {
            editor.importImage(entry.photo(), entry.learningImageId(), entry.groupId());
            var sample = editor.sample(entry.learningImageId());
            editor.putSourceLink(new KAIVisualLearningRepository.SourceLink(
                    entry.learningImageId(), entry.sku(), entry.marqoReferenceSampleId(),
                    KAIMarqoSkuCatalog.MODEL_ID, checkpointSha256, catalogSha256,
                    catalog.version(), sample.sha256()));
        }
        assertCatalogUnchanged();
        var result = editor.commit();
        repository.verifyAssets(result);
        return new ImportResult(result.revision(), catalog.version(), entries.size(), catalogSha256);
    }

    /**
     * Secure autonomous batch import. The discovery has ALREADY verified the
     * committed sidecar and all sources. Re-pin them here and immediately before
     * committing HEAD: a changed file aborts the entire manifest revision.
     * Existing explicit manual import API is preserved unchanged.
     */
    public ImportResult importVerifiedReferencePhotos(List<VerifiedReferencePhoto> entries,
                                                       Path committedSidecar,
                                                       String expectedSidecarSha256,
                                                       long expectedRepositoryRevision) throws IOException {
        Objects.requireNonNull(entries, "entries");
        Objects.requireNonNull(committedSidecar, "committedSidecar");
        if (entries.isEmpty()) throw new IllegalArgumentException("Empty verified import batch");
        if (expectedSidecarSha256 == null || !expectedSidecarSha256.matches("[0-9a-f]{64}"))
            throw new IllegalArgumentException("MARQO_LEARNING_INVALID_MANIFEST_SHA256");
        assertCatalogUnchanged();
        assertSidecar(committedSidecar, expectedSidecarSha256);
        if (repository.current().revision() != expectedRepositoryRevision)
            throw new java.util.ConcurrentModificationException("MARQO_LEARNING_REPOSITORY_CHANGED");
        Set<String> seenReferences = new HashSet<>(), seenImages = new HashSet<>();
        for (VerifiedReferencePhoto entry : entries) {
            ReferencePhoto photo = entry.reference();
            if (!seenReferences.add(photo.sku() + "\0" + photo.marqoReferenceSampleId()) ||
                    !seenImages.add(photo.learningImageId()))
                throw new IllegalArgumentException("MARQO_LEARNING_DUPLICATE_BATCH_REFERENCE");
            if (findReference(photo.sku(), photo.marqoReferenceSampleId()) == null)
                throw new IllegalArgumentException("MARQO_LEARNING_REFERENCE_NOT_IN_CATALOG");
            assertPhoto(entry);
        }
        var editor = repository.edit();
        if (editor.baseRevision() != expectedRepositoryRevision)
            throw new java.util.ConcurrentModificationException("MARQO_LEARNING_REPOSITORY_CHANGED");
        // Preserve all existing samples/boxes/reviews, including holdout splits.
        for (VerifiedReferencePhoto entry : entries) {
            ReferencePhoto ref = entry.reference();
            editor.importImage(ref.photo(), ref.learningImageId(), ref.groupId());
            var sample = editor.sample(ref.learningImageId());
            if (!entry.expectedSha256().equals(sample.sha256()))
                throw new IOException("MARQO_LEARNING_IMAGE_CHANGED_DURING_COPY");
            editor.putSourceLink(new KAIVisualLearningRepository.SourceLink(
                    ref.learningImageId(), ref.sku(), ref.marqoReferenceSampleId(),
                    KAIMarqoSkuCatalog.MODEL_ID, checkpointSha256, catalogSha256,
                    catalog.version(), entry.expectedSha256()));
        }
        // Checks are repeated after ALL reads/copies and before publishing HEAD.
        for (VerifiedReferencePhoto entry : entries) assertPhoto(entry);
        assertSidecar(committedSidecar, expectedSidecarSha256);
        assertCatalogUnchanged();
        var snapshot = editor.commit();
        repository.verifyAssets(snapshot);
        return new ImportResult(snapshot.revision(), catalog.version(), entries.size(), catalogSha256);
    }

    private static void assertPhoto(VerifiedReferencePhoto entry) throws IOException {
        Path photo = entry.reference().photo();
        if (!Files.isRegularFile(photo, LinkOption.NOFOLLOW_LINKS) ||
                Files.size(photo) < 1 || Files.size(photo) > 40L * 1024 * 1024 ||
                !sha256File(photo).equals(entry.expectedSha256()))
            throw new IOException("MARQO_LEARNING_PHOTO_CHANGED_OR_UNAVAILABLE");
    }

    private static void assertSidecar(Path sidecar, String sha) throws IOException {
        if (!Files.isRegularFile(sidecar, LinkOption.NOFOLLOW_LINKS) ||
                Files.size(sidecar) > 8L * 1024 * 1024 || !sha256File(sidecar).equals(sha))
            throw new IOException("MARQO_LEARNING_SIDECAR_CHANGED_OR_UNAVAILABLE");
    }

    private static String sha256File(Path file) throws IOException {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            try (var in = Files.newInputStream(file)) {
                byte[] buffer = new byte[65536]; int read;
                while ((read = in.read(buffer)) != -1) if (read > 0) digest.update(buffer, 0, read);
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
    }

    public ImportResult importReferencePhoto(String sku, String marqoReferenceSampleId,
                                             Path photo, String learningImageId, String groupId) throws IOException {
        return importReferencePhotos(List.of(new ReferencePhoto(sku, marqoReferenceSampleId,
                photo, learningImageId, groupId)));
    }

    /**
     * A catalog update does not rewrite historical provenance or invent missing
     * references. It reports whether each link still agrees with this catalog.
     */
    public Verification verifyLinks(KAIVisualLearningRepository.Snapshot snapshot) throws IOException {
        Objects.requireNonNull(snapshot, "snapshot");
        repository.verifyAssets(snapshot);
        String nowSha = existingCatalogHash();
        List<LinkCheck> checks = new ArrayList<>();
        for (var link : snapshot.sourceLinks()) {
            LinkStatus status;
            if (!KAIMarqoSkuCatalog.MODEL_ID.equals(link.modelId())) status = LinkStatus.MODEL_MISMATCH;
            else if (!checkpointSha256.equals(link.checkpointSha256())) status = LinkStatus.CHECKPOINT_MISMATCH;
            else if (!nowSha.equals(link.catalogSha256())) status = LinkStatus.CATALOG_CHANGED;
            else if (catalog.version() != link.catalogVersion()) status = LinkStatus.CATALOG_VERSION_CHANGED;
            else if (findReference(link.sku(),link.referenceSampleId()) == null) status = LinkStatus.REFERENCE_MISSING;
            else status = LinkStatus.CURRENT;
            checks.add(new LinkCheck(link.imageId(),link.sku(),link.referenceSampleId(),status));
        }
        return new Verification(snapshot.revision(), checks.size(), checks);
    }

    private KAIMarqoSkuCatalog.Reference findReference(String sku, String sampleId) {
        for (var candidate: catalog.referencesForSku(sku))
            if (candidate.sampleId().equals(sampleId)) return candidate;
        return null;
    }
    private String existingCatalogHash() throws IOException {
        if (!Files.isRegularFile(catalogFile,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("MARQO_LEARNING_CATALOG_MISSING_OR_SYMLINKED");
        return KAIMarqoSkuCatalog.fingerprintOfWeights(catalogFile);
    }
    private void assertCatalogUnchanged() throws IOException {
        if (!existingCatalogHash().equals(catalogSha256))
            throw new IOException("MARQO_LEARNING_CATALOG_CHANGED_REOPEN_REQUIRED");
    }
}
