package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.io.BufferedReader;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Read-only, repeatable discovery of Marqo SKU/sample references for the KAI
 * visual-learning repository. Does not modify Marqo, import files, approve
 * labels, create boxes, train YOLOX, or access CSF.
 *
 * Sources: committed binary .kaimsku (authoritative for existing embeddings)
 * plus optional .kaimsku.images.tsv produced by the KAI Swing catalog editor.
 * Draft .draft.tsv is never used: a draft is NOT committed knowledge.
 * V1 sidecars lack a source image checksum and must be re-saved as V2 before
 * automatic import is allowed. The discovery report is only advisory.
 */
public final class KAIVisualLearningMarqoDiscovery {
    private static final String SIDECAR_V1 = "KAI-MARQO-CATALOG-IMAGES\t1";
    private static final String SIDECAR_V2 = "KAI-MARQO-CATALOG-IMAGES\t2";
    private static final long MAX_MANIFEST_BYTES = 8L * 1024 * 1024;
    private static final long MAX_IMAGE_BYTES = 40L * 1024 * 1024;
    private static final String ID = "[A-Za-z0-9_./:-]{1,128}";
    private static final String SHA = "[0-9a-f]{64}";

    public enum State {
        NEW_SKU, NEW_REFERENCE, IMPORTED,
        PHOTO_MISSING, PHOTO_CHANGED, PHOTO_UNVERIFIED, MANIFEST_MISSING,
        METADATA_MISMATCH, NOT_IN_CATALOG, REFERENCE_CHANGED,
        REFERENCE_REMOVED
    }
    public record Item(String sku, String referenceSampleId, String title, String barcode,
                       Path photo, String sha256, State state) {
        public Item { Objects.requireNonNull(state, "state"); }
    }
    public record Report(long catalogVersion, String catalogSha256, long repositoryRevision,
                         String checkpointSha256, List<Item> items) {
        public Report { items = List.copyOf(items); }
        public long count(State state) { return items.stream().filter(item -> item.state() == state).count(); }
        public boolean hasNewReferences() { return count(State.NEW_SKU) + count(State.NEW_REFERENCE) > 0; }
    }
    private record Source(String sku, String sample, String title, String barcode,
                          Path photo, String checksum, boolean v2) {}

    private final Path catalogPath;
    private final Path sidecarPath;
    private final String checkpointSha256;
    private final KAIVisualLearningRepository repository;

    public KAIVisualLearningMarqoDiscovery(Path catalogPath, String checkpointSha256,
                                           KAIVisualLearningRepository repository) {
        this.catalogPath = Objects.requireNonNull(catalogPath, "catalogPath").toAbsolutePath().normalize();
        this.sidecarPath = this.catalogPath.resolveSibling(this.catalogPath.getFileName() + ".images.tsv");
        this.checkpointSha256 = Objects.requireNonNull(checkpointSha256, "checkpointSha256")
                .toLowerCase(java.util.Locale.ROOT);
        if (!this.checkpointSha256.matches(SHA))
            throw new IllegalArgumentException("MARQO_DISCOVERY_INVALID_CHECKPOINT_SHA256");
        this.repository = Objects.requireNonNull(repository, "repository");
    }

    public Report scan() throws IOException {
        if (!Files.isRegularFile(catalogPath, LinkOption.NOFOLLOW_LINKS))
            throw new IOException("MARQO_DISCOVERY_CATALOG_MISSING_OR_SYMLINKED");
        String pinnedCatalogSha = KAIMarqoSkuCatalog.fingerprintOfWeights(catalogPath);
        String pinnedSidecarSha = sidecarFingerprint();
        KAIMarqoSkuCatalog catalog = KAIMarqoSkuCatalog.open(catalogPath, checkpointSha256);
        Map<String, KAIMarqoSkuCatalog.Reference> committed = new LinkedHashMap<>();
        for (var reference : catalog.references())
            committed.put(key(reference.sku(), reference.sampleId()), reference);
        Map<String, Source> sources = readCommittedSidecar();
        KAIVisualLearningRepository.Snapshot snapshot = repository.current();
        repository.verifyAssets(snapshot);
        Map<String, KAIVisualLearningRepository.SourceLink> links = new HashMap<>();
        Set<String> existingSkus = new HashSet<>();
        for (var link : snapshot.sourceLinks()) {
            links.put(key(link.sku(), link.referenceSampleId()), link);
            existingSkus.add(link.sku());
        }
        List<Item> items = new ArrayList<>();
        for (var entry : committed.entrySet()) {
            var reference = entry.getValue();
            Source src = sources.remove(entry.getKey());
            var link = links.get(entry.getKey());
            State state;
            Path photo = src == null ? null : src.photo();
            String hash = src == null ? "" : src.checksum();
            if (src == null) state = State.MANIFEST_MISSING;
            else if (!reference.title().equals(src.title()) || !reference.barcode().equals(src.barcode()))
                state = State.METADATA_MISMATCH;
            else if (!Files.isRegularFile(photo, LinkOption.NOFOLLOW_LINKS) ||
                    Files.size(photo) == 0 || Files.size(photo) > MAX_IMAGE_BYTES)
                state = State.PHOTO_MISSING;
            else if (!src.v2() || hash.isEmpty()) state = State.PHOTO_UNVERIFIED;
            else if (!hash.equals(sha256(photo))) state = State.PHOTO_CHANGED;
            else if (link != null && (!link.imageSha256().equals(hash) ||
                    !link.checkpointSha256().equals(checkpointSha256) ||
                    !link.modelId().equals(KAIMarqoSkuCatalog.MODEL_ID))) state = State.REFERENCE_CHANGED;
            else if (link != null) state = State.IMPORTED;
            else state = existingSkus.contains(reference.sku()) ? State.NEW_REFERENCE : State.NEW_SKU;
            items.add(new Item(reference.sku(), reference.sampleId(), reference.title(),
                    reference.barcode(), photo, hash, state));
        }
        // Orphan rows never become learning input, even with a readable photograph.
        for (Source src : sources.values())
            items.add(new Item(src.sku(), src.sample(), src.title(), src.barcode(),
                    src.photo(), src.checksum(), State.NOT_IN_CATALOG));
        for (var link : snapshot.sourceLinks())
            if (!committed.containsKey(key(link.sku(), link.referenceSampleId())))
                items.add(new Item(link.sku(), link.referenceSampleId(), "", "", null,
                        link.imageSha256(), State.REFERENCE_REMOVED));
        if (!pinnedCatalogSha.equals(KAIMarqoSkuCatalog.fingerprintOfWeights(catalogPath)))
            throw new IOException("MARQO_DISCOVERY_CATALOG_CHANGED_DURING_SCAN");
        if (!pinnedSidecarSha.equals(sidecarFingerprint()))
            throw new IOException("MARQO_DISCOVERY_SIDECAR_CHANGED_DURING_SCAN");
        return new Report(catalog.version(), pinnedCatalogSha, snapshot.revision(),
                catalog.checkpointSha256(), items);
    }

    private String sidecarFingerprint() throws IOException {
        if (!Files.exists(sidecarPath, LinkOption.NOFOLLOW_LINKS)) return "";
        if (!Files.isRegularFile(sidecarPath, LinkOption.NOFOLLOW_LINKS) ||
                Files.size(sidecarPath) > MAX_MANIFEST_BYTES)
            throw new IOException("MARQO_DISCOVERY_SIDECAR_INVALID_OR_SYMLINKED");
        return sha256(sidecarPath);
    }

    private Map<String, Source> readCommittedSidecar() throws IOException {
        if (!Files.exists(sidecarPath, LinkOption.NOFOLLOW_LINKS)) return new LinkedHashMap<>();
        if (!Files.isRegularFile(sidecarPath, LinkOption.NOFOLLOW_LINKS) ||
                Files.size(sidecarPath) > MAX_MANIFEST_BYTES)
            throw new IOException("MARQO_DISCOVERY_SIDECAR_INVALID_OR_SYMLINKED");
        Map<String, Source> sources = new LinkedHashMap<>();
        try (BufferedReader reader = Files.newBufferedReader(sidecarPath, StandardCharsets.UTF_8)) {
            String header = reader.readLine();
            boolean v2 = SIDECAR_V2.equals(header);
            if (!v2 && !SIDECAR_V1.equals(header))
                throw new IOException("MARQO_DISCOVERY_SIDECAR_FORMAT_UNSUPPORTED");
            if (!("SHA256\t" + checkpointSha256).equals(reader.readLine()))
                throw new IOException("MARQO_DISCOVERY_SIDECAR_CHECKPOINT_MISMATCH");
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) continue;
                String[] parts = line.split("\t", -1);
                if (parts.length != (v2 ? 6 : 5))
                    throw new IOException("MARQO_DISCOVERY_SIDECAR_INVALID_ROW");
                String sku = decode(parts[0]), sample = decode(parts[1]);
                String title = decode(parts[2]), barcode = decode(parts[3]);
                if (!sku.matches(ID) || !sample.matches(ID) || title.isBlank() || title.length() > 240 ||
                        barcode.length() > 64 || title.indexOf('\0') >= 0 || barcode.indexOf('\0') >= 0)
                    throw new IOException("MARQO_DISCOVERY_SIDECAR_INVALID_METADATA");
                String rawPath = decode(parts[4]);
                if (rawPath.isBlank() || rawPath.indexOf('\0') >= 0 || rawPath.length() > 4096)
                    throw new IOException("MARQO_DISCOVERY_SIDECAR_INVALID_PHOTO_PATH");
                Path photo;
                try { photo = Path.of(rawPath).toAbsolutePath().normalize(); }
                catch (RuntimeException ex) { throw new IOException("MARQO_DISCOVERY_SIDECAR_INVALID_PHOTO_PATH", ex); }
                String hash = v2 ? parts[5] : "";
                if (!hash.isEmpty() && !hash.matches(SHA))
                    throw new IOException("MARQO_DISCOVERY_SIDECAR_INVALID_PHOTO_SHA256");
                Source source = new Source(sku, sample, title, barcode, photo, hash, v2);
                if (sources.putIfAbsent(key(sku, sample), source) != null)
                    throw new IOException("MARQO_DISCOVERY_SIDECAR_DUPLICATE_REFERENCE");
                if (sources.size() > KAIMarqoSkuCatalog.MAX_REFERENCES)
                    throw new IOException("MARQO_DISCOVERY_SIDECAR_TOO_MANY_REFERENCES");
            }
        } catch (IllegalArgumentException ex) {
            throw new IOException("MARQO_DISCOVERY_SIDECAR_CORRUPT", ex);
        }
        return sources;
    }

    private static String decode(String encoded) throws IOException {
        try {
            var bytes = Base64.getUrlDecoder().decode(encoded);
            return StandardCharsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT).onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(bytes)).toString();
        } catch (CharacterCodingException | IllegalArgumentException ex) {
            throw new IOException("MARQO_DISCOVERY_SIDECAR_INVALID_BASE64_UTF8", ex);
        }
    }
    private static String key(String sku, String sample) { return sku + "\0" + sample; }
    private static String sha256(Path file) throws IOException {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            try (var stream = Files.newInputStream(file)) {
                byte[] buffer = new byte[64 * 1024]; int n;
                while ((n = stream.read(buffer)) >= 0)
                    if (n > 0) digest.update(buffer, 0, n);
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException ex) { throw new IllegalStateException(ex); }
    }
}
