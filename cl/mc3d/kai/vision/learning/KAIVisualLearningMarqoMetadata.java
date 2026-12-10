package cl.mc3d.kai.vision.learning;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * A read-only, provenance-aware article view for KAI agents. These are Marqo
 * catalog *claims*, NOT visually verified classifications, object boxes or
 * approved YOLOX training targets. Title can contain a make/model as text;
 * it must not be parsed into certified identity attributes here.
 */
public final class KAIVisualLearningMarqoMetadata {
    public enum ReferenceStatus { IMPORTED, PENDING, BLOCKED }
    public record ReferenceView(String sampleId, String imageId, String imageSha256,
                                String sourceCatalogSha256, long sourceCatalogVersion,
                                String sourceCheckpointSha256, ReferenceStatus status, String reason) {
        public ReferenceView {
            Objects.requireNonNull(sampleId);
            Objects.requireNonNull(status);
            imageId = imageId == null ? "" : imageId;
            imageSha256 = imageSha256 == null ? "" : imageSha256;
            sourceCatalogSha256 = sourceCatalogSha256 == null ? "" : sourceCatalogSha256;
            sourceCheckpointSha256 = sourceCheckpointSha256 == null ? "" : sourceCheckpointSha256;
            reason = reason == null ? "" : reason;
        }
    }
    public record Article(String sku, String catalogTitle, String barcode, List<ReferenceView> references,
                          int imported, int pending, int blocked, boolean metadataConsistent) {
        public Article { references = List.copyOf(references); }
        /** Labels, classes, brand and model are intentionally NOT approved here. */
        public boolean readyForProposal() { return imported > 0 && metadataConsistent; }
    }
    public record View(String checkpointSha256, String catalogSha256, long catalogVersion,
                       long repositoryRevision, List<Article> articles) {
        public View { articles = List.copyOf(articles); }
        public int importedReferences() { return articles.stream().mapToInt(Article::imported).sum(); }
        public int blockedReferences() { return articles.stream().mapToInt(Article::blocked).sum(); }
    }

    private final KAIVisualLearningMarqoDiscovery discovery;
    private final KAIVisualLearningRepository repository;

    public KAIVisualLearningMarqoMetadata(Path catalog, String checkpointSha256,
                                          KAIVisualLearningRepository repository) {
        this.repository = Objects.requireNonNull(repository, "repository");
        this.discovery = new KAIVisualLearningMarqoDiscovery(catalog, checkpointSha256, repository);
    }

    public synchronized View scan() throws IOException {
        var report = discovery.scan();
        var snapshot = repository.current();
        if (snapshot.revision() != report.repositoryRevision())
            throw new IOException("MARQO_METADATA_REPOSITORY_CHANGED");
        Map<String,KAIVisualLearningRepository.SourceLink> links = new LinkedHashMap<>();
        for (var link : snapshot.sourceLinks()) links.put(link.sku() + "\u0000" + link.referenceSampleId(), link);
        var articles = new LinkedHashMap<String,Builder>();
        for (var item : report.items()) {
            if (item.state() == KAIVisualLearningMarqoDiscovery.State.NOT_IN_CATALOG ||
                    item.state() == KAIVisualLearningMarqoDiscovery.State.REFERENCE_REMOVED)
                continue;
            Builder a = articles.computeIfAbsent(item.sku(), ignored ->
                    new Builder(item.sku(), item.title(), item.barcode()));
            if (!Objects.equals(a.title, item.title()) || !Objects.equals(a.barcode, item.barcode()))
                a.consistent = false;
            var link = links.get(item.sku() + "\u0000" + item.referenceSampleId());
            ReferenceStatus status = switch (item.state()) {
                case IMPORTED -> ReferenceStatus.IMPORTED;
                case NEW_REFERENCE, NEW_SKU -> ReferenceStatus.PENDING;
                default -> ReferenceStatus.BLOCKED;
            };
            // Imported source links may outlive catalog revisions. A matching
            // source SHA alone is insufficient to claim a CURRENT catalog pin.
            if (status == ReferenceStatus.IMPORTED && (link == null ||
                    !link.imageSha256().equals(item.sha256()))) {
                status = ReferenceStatus.BLOCKED;
            }
            String imageId = status == ReferenceStatus.IMPORTED && link != null ? link.imageId() : "";
            a.references.add(new ReferenceView(item.referenceSampleId(), imageId, item.sha256(),
                    link == null ? "" : link.catalogSha256(),
                    link == null ? -1 : link.catalogVersion(),
                    link == null ? "" : link.checkpointSha256(),
                    status, item.state().name()));
            switch(status) {
                case IMPORTED -> a.imported++;
                case PENDING -> a.pending++;
                case BLOCKED -> a.blocked++;
            }
        }
        var result = new ArrayList<Article>();
        for (var a : articles.values()) {
            a.references.sort(Comparator.comparing(ReferenceView::sampleId));
            result.add(new Article(a.sku,a.title,a.barcode,a.references,
                    a.imported,a.pending,a.blocked,a.consistent));
        }
        result.sort(Comparator.comparing(Article::sku));
        // Read-only index never assigns a category, bounding box, brand or model.
        return new View(report.checkpointSha256(), report.catalogSha256(),
                report.catalogVersion(), report.repositoryRevision(), result);
    }

    private static final class Builder {
        final String sku, title, barcode;
        final ArrayList<ReferenceView> references = new ArrayList<>();
        int imported, pending, blocked;
        boolean consistent = true;
        Builder(String sku, String title, String barcode) {
            this.sku=sku; this.title=title; this.barcode=barcode;
        }
    }
}
