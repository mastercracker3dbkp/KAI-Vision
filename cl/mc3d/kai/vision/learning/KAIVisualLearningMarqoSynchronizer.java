package cl.mc3d.kai.vision.learning;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Imports only verified, committed NEW_SKU / NEW_REFERENCE photographs from
 * the existing Marqo catalog into KAI's independent visual-learning corpus.
 * No annotations, training, class inference, polling by default, CSF, or
 * mutations to Marqo, its images, or the Swing "Imagen..." consultation.
 *
 * A call to synchronize() represents ONE transaction: at most one new dataset
 * HEAD revision for the entire batch. Images staged before a failed commit may
 * remain as unreachable content-addressed assets; no dataset revision exposes
 * those assets and no previously approved annotations are overwritten.
 */
public final class KAIVisualLearningMarqoSynchronizer {
    private final Path catalog;
    private final Path sidecar;
    private final KAIVisualLearningRepository repository;
    private final KAIVisualLearningMarqoDiscovery discovery;
    private final String checkpoint;

    public record SyncReport(long repositoryRevision, String catalogSha256,
                             int imported, Map<KAIVisualLearningMarqoDiscovery.State, Long> discovered,
                             List<String> importedImageIds) {
        public SyncReport {
            discovered = Map.copyOf(discovered);
            importedImageIds = List.copyOf(importedImageIds);
        }
        public long count(KAIVisualLearningMarqoDiscovery.State state) {
            return discovered.getOrDefault(state, 0L);
        }
    }

    public KAIVisualLearningMarqoSynchronizer(Path catalog, String checkpointSha256,
                                             KAIVisualLearningRepository repository) {
        this.catalog = Objects.requireNonNull(catalog, "catalog").toAbsolutePath().normalize();
        this.sidecar = this.catalog.resolveSibling(this.catalog.getFileName() + ".images.tsv");
        this.repository = Objects.requireNonNull(repository, "repository");
        this.checkpoint = Objects.requireNonNull(checkpointSha256, "checkpointSha256");
        this.discovery = new KAIVisualLearningMarqoDiscovery(this.catalog, this.checkpoint, repository);
    }

    /** Safe to invoke repeatedly; imports zero on an unchanged catalog. */
    public synchronized SyncReport synchronize() throws IOException {
        String initialSidecarSha = fingerprintSidecar();
        var report = discovery.scan();
        if (!initialSidecarSha.equals(fingerprintSidecar()))
            throw new IOException("MARQO_SYNC_SIDECAR_CHANGED_DURING_DISCOVERY");
        Map<KAIVisualLearningMarqoDiscovery.State, Long> counts =
                new EnumMap<>(KAIVisualLearningMarqoDiscovery.State.class);
        for (var item : report.items()) counts.merge(item.state(), 1L, Long::sum);
        var entries = new ArrayList<KAIVisualLearningMarqoBridge.VerifiedReferencePhoto>();
        var imageIds = new ArrayList<String>();
        for (var item : report.items()) {
            if (item.state() != KAIVisualLearningMarqoDiscovery.State.NEW_SKU &&
                    item.state() != KAIVisualLearningMarqoDiscovery.State.NEW_REFERENCE)
                continue;
            // Checksum was verified by discovery; bridge verifies again before
            // import, after each copy, and immediately before committing HEAD.
            String imageId = id("mq-", item.sku() + "\0" + item.referenceSampleId(), 40);
            String groupId = id("mqg-", item.sku(), 32); // same SKU = same split group
            var photo = new KAIVisualLearningMarqoBridge.ReferencePhoto(
                    item.sku(), item.referenceSampleId(), item.photo(), imageId, groupId);
            entries.add(new KAIVisualLearningMarqoBridge.VerifiedReferencePhoto(photo, item.sha256()));
            imageIds.add(imageId);
        }
        if (entries.isEmpty())
            return new SyncReport(report.repositoryRevision(), report.catalogSha256(), 0, counts, List.of());
        if (initialSidecarSha.isEmpty())
            throw new IOException("MARQO_SYNC_MISSING_COMMITTED_MANIFEST");
        var bridge = new KAIVisualLearningMarqoBridge(repository, catalog, checkpoint);
        if (!bridge.catalogSha256().equals(report.catalogSha256()) ||
                !bridge.checkpointSha256().equals(report.checkpointSha256()) ||
                bridge.catalogVersion() != report.catalogVersion())
            throw new IOException("MARQO_SYNC_CATALOG_CHANGED_AFTER_DISCOVERY");
        var imported = bridge.importVerifiedReferencePhotos(entries, sidecar, initialSidecarSha,
                report.repositoryRevision());
        return new SyncReport(imported.datasetRevision(), report.catalogSha256(),
                imported.importedImages(), counts, imageIds);
    }

    private String fingerprintSidecar() throws IOException {
        if (!Files.exists(sidecar, LinkOption.NOFOLLOW_LINKS)) return "";
        if (!Files.isRegularFile(sidecar, LinkOption.NOFOLLOW_LINKS) || Files.size(sidecar) > 8L*1024*1024)
            throw new IOException("MARQO_SYNC_INVALID_MANIFEST_OR_SYMLINK");
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            try (var in = Files.newInputStream(sidecar)) {
                byte[] buf = new byte[65536]; int n;
                while ((n = in.read(buf)) != -1) if (n > 0) md.update(buf, 0, n);
            }
            return HexFormat.of().formatHex(md.digest());
        } catch (NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
    }

    private static String id(String prefix, String raw, int hexChars) {
        try {
            var md = MessageDigest.getInstance("SHA-256");
            return prefix + HexFormat.of().formatHex(md.digest(raw.getBytes(java.nio.charset.StandardCharsets.UTF_8)))
                    .substring(0, hexChars);
        } catch (NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
    }
}
