package cl.mc3d.kai.vision.marqo;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Server-side SKU retrieval owned by KAI-Vision, not by Falcon CSF.
 *
 * This is a deterministic exact cosine-search baseline over already computed
 * Marqo B embeddings. It never loads the model, executes inference, makes
 * business decisions or publishes a CSF capability. Camera clients do not
 * receive this API. Any embedding producer must be certified separately.
 */
public final class KAIMarqoSkuCatalog {
    public static final int DIMENSIONS = 768;
    public static final int MAX_REFERENCES = 20_000;
    public static final String MODEL_ID = KAIMarqoModelWeights.MODEL_ID;

    /** Defensive copy, validation and L2-normalization at ingestion. */
    public record Reference(String sku, String sampleId, String title, String barcode, float[] embedding) {
        public Reference {
            sku = identifier(sku, "SKU");
            sampleId = identifier(sampleId, "SAMPLE_ID");
            title = Objects.requireNonNull(title, "title").strip();
            barcode = barcode == null ? "" : barcode.strip();
            if (title.isBlank() || title.length() > 240 || barcode.length() > 64 ||
                    title.indexOf('\0') >= 0 || barcode.indexOf('\0') >= 0)
                throw new IllegalArgumentException("MARQO_CATALOG_INVALID_METADATA");
            embedding = normalize(embedding);
        }
        @Override public float[] embedding() { return embedding.clone(); }
    }

    public record Candidate(String sku, String sampleId, String title, String barcode, double cosine) {}
    public enum RetrievalStatus { MATCH_CANDIDATE, UNKNOWN, AMBIGUOUS }
    public record Lookup(RetrievalStatus status, List<Candidate> candidates,
                         long catalogVersion, int referenceCount, double threshold, double minimumMargin) {
        public Lookup { candidates = List.copyOf(candidates); }
    }

    /** Immutable point-in-time state. Stored vectors cannot escape via public APIs. */
    static final class Snapshot {
        final long version;
        final Map<String, Reference> references;
        Snapshot(long version, Map<String, Reference> references) {
            this.version = version;
            this.references = Collections.unmodifiableMap(new LinkedHashMap<>(references));
        }
    }

    private final Path storage;
    private final String checkpointSha256;
    private volatile Snapshot state;

    /**
     * Pins one catalog to the digest of an original Marqo checkpoint. Refuses
     * to mix embeddings from different weights/preprocessing revisions.
     */
    public static KAIMarqoSkuCatalog open(Path storage, String checkpointSha256) throws IOException {
        return new KAIMarqoSkuCatalog(storage, checkpointSha256);
    }
    private KAIMarqoSkuCatalog(Path storage, String sha) throws IOException {
        this.storage = Objects.requireNonNull(storage, "storage").toAbsolutePath().normalize();
        this.checkpointSha256 = KAIMarqoSkuCatalogStore.fingerprint(sha);
        this.state = KAIMarqoSkuCatalogStore.load(this.storage, checkpointSha256);
    }

    /** Compute the identity of an original checkpoint; images alone are insufficient to identify model version. */
    public static String fingerprintOfWeights(Path originalCheckpoint) throws IOException {
        return KAIMarqoSkuCatalogStore.sha256(originalCheckpoint);
    }
    public String checkpointSha256() { return checkpointSha256; }
    public String indexKind() { return "EXACT_COSINE"; }
    public long version() { return state.version; }
    public int referenceCount() { return state.references.size(); }
    public int skuCount() {
        return (int)state.references.values().stream().map(Reference::sku).distinct().count();
    }
    /** Stable read-only enumeration for catalog discovery; embedding arrays never escape. */
    public List<Reference> references() {
        Snapshot snapshot = state;
        List<Reference> result = new ArrayList<>(snapshot.references.size());
        for (Reference ref : snapshot.references.values())
            result.add(new Reference(ref.sku(), ref.sampleId(), ref.title(), ref.barcode(), ref.embedding()));
        return List.copyOf(result);
    }

    public List<Reference> referencesForSku(String sku) {
        final String id = identifier(sku, "SKU");
        List<Reference> copy = new ArrayList<>();
        for (Reference ref : state.references.values())
            if (ref.sku().equals(id)) copy.add(new Reference(ref.sku(),ref.sampleId(),ref.title(),ref.barcode(),ref.embedding()));
        return List.copyOf(copy);
    }

    /**
     * Atomic file commit first, state publication second. A failed commit
     * leaves the previous index and catalog version unchanged. A single server
     * process must own a catalog file; distributed coordination is external.
     */
    public synchronized long upsert(Reference reference) throws IOException {
        Objects.requireNonNull(reference,"reference");
        Snapshot old = state;
        Map<String,Reference> updated = new LinkedHashMap<>(old.references);
        String key = key(reference.sku(),reference.sampleId());
        if (!updated.containsKey(key) && updated.size() >= MAX_REFERENCES)
            throw new IllegalStateException("MARQO_CATALOG_CAPACITY_EXCEEDED");
        // Public record constructor already copied and normalized the vector.
        updated.put(key, reference);
        return commit(old,updated);
    }

    /** One atomic snapshot for initial enrollment, refresh and reindexing. */
    public synchronized long replaceAll(Collection<Reference> references) throws IOException {
        Objects.requireNonNull(references,"references");
        if (references.size()>MAX_REFERENCES)
            throw new IllegalArgumentException("MARQO_CATALOG_CAPACITY_EXCEEDED");
        Map<String,Reference> replaced=new LinkedHashMap<>();
        for (Reference ref:references) {
            Objects.requireNonNull(ref,"reference");
            if (replaced.putIfAbsent(key(ref.sku(),ref.sampleId()),ref)!=null)
                throw new IllegalArgumentException("MARQO_CATALOG_DUPLICATE_REFERENCE");
        }
        return commit(state,replaced);
    }

    public synchronized int removeSku(String sku) throws IOException {
        String id=identifier(sku,"SKU");
        Map<String,Reference> updated=new LinkedHashMap<>(state.references);
        int before=updated.size();
        updated.values().removeIf(ref->ref.sku().equals(id));
        if (updated.size()!=before) commit(state,updated);
        return before-updated.size();
    }

    public synchronized boolean remove(String sku, String sampleId) throws IOException {
        Snapshot old=state;
        Map<String,Reference> updated=new LinkedHashMap<>(old.references);
        if (updated.remove(key(identifier(sku,"SKU"),identifier(sampleId,"SAMPLE_ID")))==null)
            return false;
        commit(old,updated);
        return true;
    }

    private long commit(Snapshot old, Map<String,Reference> updated) throws IOException {
        if (old.version == Long.MAX_VALUE) throw new IllegalStateException("MARQO_CATALOG_VERSION_EXHAUSTED");
        Snapshot next=new Snapshot(old.version+1,updated);
        KAIMarqoSkuCatalogStore.save(storage,checkpointSha256,next);
        state=next;
        return next.version;
    }

    /**
     * Returns candidates (NOT a confirmed SKU/business decision). An unknown
     * or near-tied top match must be validated by KAI agent using independent
     * evidence (OCR/barcode/temporal tracking in later iterations).
     */
    public Lookup search(float[] imageEmbedding, int topK, double minimumCosine, double minimumMargin) {
        if (topK < 1 || topK > 100 || !Double.isFinite(minimumCosine) ||
            minimumCosine < -1 || minimumCosine > 1 || !Double.isFinite(minimumMargin) ||
            minimumMargin < 0 || minimumMargin > 2)
            throw new IllegalArgumentException("MARQO_CATALOG_INVALID_SEARCH_POLICY");
        float[] query=normalize(imageEmbedding);
        Snapshot snapshot=state;
        Map<String,Candidate> perSku=new HashMap<>();
        for (Reference ref:snapshot.references.values()) {
            double score=cosine(query,ref.embedding);
            Candidate best=perSku.get(ref.sku());
            if (best==null || score>best.cosine() ||
                    (Double.compare(score,best.cosine())==0 && ref.sampleId().compareTo(best.sampleId())<0))
                perSku.put(ref.sku(),new Candidate(ref.sku(),ref.sampleId(),ref.title(),ref.barcode(),score));
        }
        List<Candidate> ranked = new ArrayList<>(perSku.values());
        ranked.sort(Comparator.comparingDouble(Candidate::cosine).reversed().thenComparing(Candidate::sku));
        RetrievalStatus status;
        if (ranked.isEmpty() || ranked.get(0).cosine() < minimumCosine)
            status=RetrievalStatus.UNKNOWN;
        else if (ranked.size()>1 && ranked.get(0).cosine()-ranked.get(1).cosine()<minimumMargin)
            status=RetrievalStatus.AMBIGUOUS;
        else status=RetrievalStatus.MATCH_CANDIDATE;
        List<Candidate> visible=List.copyOf(ranked.subList(0,Math.min(topK,ranked.size())));
        return new Lookup(status,visible,snapshot.version,snapshot.references.size(),minimumCosine,minimumMargin);
    }

    static float[] normalize(float[] input) {
        if (input==null || input.length!=DIMENSIONS) throw new IllegalArgumentException("MARQO_CATALOG_VECTOR_DIMENSION_768_REQUIRED");
        double square=0;
        for (float x:input) {
            if (!Float.isFinite(x)) throw new IllegalArgumentException("MARQO_CATALOG_NONFINITE_VECTOR");
            square+=(double)x*x;
        }
        if (!(square>1e-24) || !Double.isFinite(square))
            throw new IllegalArgumentException("MARQO_CATALOG_ZERO_OR_INVALID_VECTOR");
        double inv=1/Math.sqrt(square);
        float[] result=new float[DIMENSIONS];
        for (int i=0;i<input.length;i++) result[i]=(float)(input[i]*inv);
        return result;
    }
    private static double cosine(float[] left,float[] right) {
        double s=0;
        for(int i=0;i<DIMENSIONS;i++) s+=(double)left[i]*right[i];
        return Math.min(1.0,Math.max(-1.0,s));
    }
    static String identifier(String input,String name) {
        if (input==null || input.isBlank() || input.length()>128 || !input.matches("[A-Za-z0-9_./:-]{1,128}"))
            throw new IllegalArgumentException("MARQO_CATALOG_INVALID_"+name);
        return input;
    }
    static String key(String sku,String sampleId) {return sku+"\u0000"+sampleId;}
}
