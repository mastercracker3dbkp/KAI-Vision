package cl.mc3d.kai.vision;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.PriorityQueue;

/**
 * V6.32.0 persistent Vehicle Visual Index (KVIX v1 hardening).
 *
 * <p>The index is Probe-independent: it stores one normalized representative Re-ID embedding per
 * camera-local vehicle track plus source timing and sampled bounding boxes. A later Probe query
 * performs only cosine ranking over these persisted embeddings; videos do not need to be decoded
 * again.</p>
 */
public final class KAIVehicleVisualIndex {
    public static final int FORMAT_VERSION = 1;
    public static final String BUILD = KAIVehicleProductProfile.BUILD;
    private static final int MAGIC = 0x4B564958; // KVIX
    private static final int MAX_STRING = 1_000_000;
    private static final int MAX_EMBEDDING_DIMENSIONS = 65_536;
    private static final int MAX_ENTRIES = 10_000_000;
    private static final int MAX_BOXES_PER_ENTRY = 1_000_000;

    private KAIVehicleVisualIndex() { }

    public record Metadata(int formatVersion,
                           String build,
                           Instant createdAt,
                           int embeddingDimensions,
                           int indexedSources,
                           String reIdModelSha256,
                           String reIdProfile) {
        public Metadata {
            if (formatVersion != FORMAT_VERSION) throw new IllegalArgumentException("unsupported index format " + formatVersion);
            build = build == null || build.isBlank() ? BUILD : build;
            createdAt = createdAt == null ? Instant.now() : createdAt;
            if (embeddingDimensions <= 0 || embeddingDimensions > MAX_EMBEDDING_DIMENSIONS)
                throw new IllegalArgumentException("invalid embedding dimensions " + embeddingDimensions);
            indexedSources = Math.max(0, indexedSources);
            reIdModelSha256 = normalizeSha256(reIdModelSha256);
            reIdProfile = reIdProfile == null ? "" : reIdProfile;
        }
    }

    public record TimedBox(long timestampUs,
                           int x,
                           int y,
                           int width,
                           int height,
                           float detectorConfidence,
                           int classId,
                           String className) {
        public TimedBox {
            if (timestampUs < 0L) throw new IllegalArgumentException("timestampUs must be >= 0");
            if (x < 0 || y < 0 || width <= 0 || height <= 0) throw new IllegalArgumentException("invalid bbox");
            if (!Float.isFinite(detectorConfidence) || detectorConfidence < 0f || detectorConfidence > 1.0001f)
                throw new IllegalArgumentException("invalid confidence");
            className = className == null || className.isBlank() ? "class-" + classId : className;
        }
        public KAIVehicleDetection detection() {
            return new KAIVehicleDetection(x, y, width, height, detectorConfidence, classId, className);
        }
    }

    public record Entry(String zoneId,
                        String cameraId,
                        Path source,
                        long sourceSize,
                        long sourceLastModifiedMillis,
                        Instant startedAt,
                        long trackId,
                        long firstSeenUs,
                        long lastSeenUs,
                        int observationCount,
                        int classId,
                        String className,
                        float detectorConfidence,
                        float[] embedding,
                        List<TimedBox> boxes) {
        public Entry {
            zoneId = requireId(zoneId, "zoneId");
            cameraId = requireId(cameraId, "cameraId");
            source = Objects.requireNonNull(source, "source").toAbsolutePath().normalize();
            sourceSize = Math.max(-1L, sourceSize);
            sourceLastModifiedMillis = Math.max(-1L, sourceLastModifiedMillis);
            if (trackId <= 0L) throw new IllegalArgumentException("trackId must be positive");
            if (firstSeenUs < 0L || lastSeenUs < firstSeenUs) throw new IllegalArgumentException("invalid track time range");
            observationCount = Math.max(1, observationCount);
            className = className == null || className.isBlank() ? "class-" + classId : className;
            if (!Float.isFinite(detectorConfidence)) detectorConfidence = Float.NaN;
            if (embedding == null || embedding.length == 0) throw new IllegalArgumentException("embedding required");
            embedding = embedding.clone();
            normalizeInPlace(embedding);
            boxes = boxes == null ? List.of() : List.copyOf(boxes);
        }
        @Override public float[] embedding() { return embedding.clone(); }
        public String cameraTrackKey() { return zoneId + "/" + cameraId + "#" + trackId; }
        public Instant firstObservedAt() { return absolute(startedAt, firstSeenUs); }
        public Instant lastObservedAt() { return absolute(startedAt, lastSeenUs); }
        public TimedBox representativeBox() {
            TimedBox best = null;
            for (TimedBox b : boxes) {
                if (best == null || b.detectorConfidence() > best.detectorConfidence()) best = b;
            }
            return best;
        }
        public boolean intersects(KAIVehicleVideoSearchEngine.TimeRange range) {
            if (range == null || range.isFull()) return true;
            long end = range.endUs();
            return lastSeenUs >= range.startUs() && (end < 0L || firstSeenUs < end);
        }
        public boolean sourceLooksStale() {
            try {
                if (!Files.isRegularFile(source)) return true;
                if (sourceSize >= 0L && Files.size(source) != sourceSize) return true;
                return sourceLastModifiedMillis >= 0L && Files.getLastModifiedTime(source).toMillis() != sourceLastModifiedMillis;
            } catch (IOException ex) { return true; }
        }
    }

    public record Index(Metadata metadata, List<Entry> entries) {
        public Index {
            Objects.requireNonNull(metadata, "metadata");
            entries = entries == null ? List.of() : List.copyOf(entries);
            for (Entry e : entries) {
                if (e.embedding().length != metadata.embeddingDimensions())
                    throw new IllegalArgumentException("embedding dimension mismatch for " + e.cameraTrackKey());
            }
        }
    }

    public record Query(String zoneFilter,
                        KAIVehicleVideoSearchEngine.TimeRange relativeTimeRange,
                        int maxResults) {
        public Query {
            zoneFilter = zoneFilter == null ? "" : zoneFilter.trim();
            relativeTimeRange = relativeTimeRange == null ? KAIVehicleVideoSearchEngine.TimeRange.full() : relativeTimeRange;
            maxResults = Math.max(1, maxResults);
        }
        public static Query defaults() {
            return new Query(System.getProperty("kai.vehicle.index.zone", ""),
                    KAIVehicleVideoSearchEngine.TimeRange.full(),
                    Math.max(1, Integer.getInteger("kai.vehicle.index.maxResults", 1000)));
        }
    }

    public record Match(int rank,
                        float cosineSimilarity,
                        float cosineDistance,
                        Entry entry) {
        public Match { Objects.requireNonNull(entry, "entry"); }
        public String firstObservedAtText() {
            Instant v = entry.firstObservedAt(); return v == null ? "-" : v.toString();
        }
        public String lastObservedAtText() {
            Instant v = entry.lastObservedAt(); return v == null ? "-" : v.toString();
        }
    }

    public record SearchResult(int scannedEntries,
                               int filteredEntries,
                               int matchedEntries,
                               int staleSources,
                               float bestCosineSimilarity,
                               double elapsedMs,
                               Query query,
                               List<Match> matches) {
        public SearchResult {
            Objects.requireNonNull(query, "query");
            matches = matches == null ? List.of() : List.copyOf(matches);
        }
    }

    private record Candidate(float similarity, Entry entry) { }

    public static SearchResult search(Index index, float[] probeEmbedding, Query query) {
        Objects.requireNonNull(index, "index");
        Objects.requireNonNull(probeEmbedding, "probeEmbedding");
        query = query == null ? Query.defaults() : query;
        final Query cfg = query;
        if (probeEmbedding.length != index.metadata().embeddingDimensions()) {
            throw new IllegalArgumentException("Probe/index embedding dimensions differ: probe=" + probeEmbedding.length
                    + " index=" + index.metadata().embeddingDimensions());
        }
        float[] probe = probeEmbedding.clone();
        normalizeInPlace(probe);
        long t0 = System.nanoTime();
        Comparator<Candidate> weakestFirst = Comparator
                .comparingDouble(Candidate::similarity)
                .thenComparing(c -> c.entry().zoneId())
                .thenComparing(c -> c.entry().cameraId())
                .thenComparingLong(c -> c.entry().trackId());
        PriorityQueue<Candidate> top = new PriorityQueue<>(Math.min(cfg.maxResults(), 1024), weakestFirst);
        int filtered = 0;
        int stale = 0;
        for (Entry e : index.entries()) {
            if (!cfg.zoneFilter().isBlank() && !e.zoneId().equalsIgnoreCase(cfg.zoneFilter())) continue;
            if (!e.intersects(cfg.relativeTimeRange())) continue;
            filtered++;
            if (e.sourceLooksStale()) stale++;
            float sim = cosineNormalized(probe, e.embedding());
            Candidate c = new Candidate(sim, e);
            if (top.size() < cfg.maxResults()) top.add(c);
            else if (weakestFirst.compare(c, top.peek()) > 0) { top.poll(); top.add(c); }
        }
        ArrayList<Candidate> ordered = new ArrayList<>(top);
        ordered.sort(Comparator.comparingDouble(Candidate::similarity).reversed()
                .thenComparing(c -> c.entry().zoneId())
                .thenComparing(c -> c.entry().cameraId())
                .thenComparingLong(c -> c.entry().firstSeenUs()));
        ArrayList<Match> matches = new ArrayList<>(ordered.size());
        for (int i = 0; i < ordered.size(); i++) {
            Candidate c = ordered.get(i);
            matches.add(new Match(i + 1, c.similarity(), 1f - c.similarity(), c.entry()));
        }
        float best = matches.isEmpty() ? Float.NaN : matches.get(0).cosineSimilarity();
        return new SearchResult(index.entries().size(), filtered, matches.size(), stale, best,
                (System.nanoTime() - t0) / 1e6, cfg, matches);
    }

    public static void save(Path target, Index index) throws IOException {
        Objects.requireNonNull(target, "target");
        Objects.requireNonNull(index, "index");
        Path abs = target.toAbsolutePath().normalize();
        Path parent = abs.getParent();
        if (parent != null) Files.createDirectories(parent);
        Path temp = abs.resolveSibling(abs.getFileName() + ".tmp");
        try (OutputStream raw = Files.newOutputStream(temp);
             DataOutputStream out = new DataOutputStream(new BufferedOutputStream(raw))) {
            Metadata m = index.metadata();
            out.writeInt(MAGIC);
            out.writeInt(FORMAT_VERSION);
            writeString(out, m.build());
            writeInstant(out, m.createdAt());
            out.writeInt(m.embeddingDimensions());
            out.writeInt(m.indexedSources());
            writeString(out, m.reIdModelSha256());
            writeString(out, m.reIdProfile());
            out.writeInt(index.entries().size());
            for (Entry e : index.entries()) writeEntry(out, e, m.embeddingDimensions());
        }
        try {
            Files.move(temp, abs, java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE);
        } catch (java.nio.file.AtomicMoveNotSupportedException ex) {
            Files.move(temp, abs, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }
    }

    public static Index load(Path source) throws IOException {
        Objects.requireNonNull(source, "source");
        Path abs = source.toAbsolutePath().normalize();
        long maxFileBytes = Math.max(1024L, Long.getLong("kai.vehicle.index.maxFileBytes", 64L * 1024L * 1024L * 1024L));
        long fileBytes = Files.size(abs);
        if (fileBytes > maxFileBytes)
            throw new IOException("KAI Vehicle Visual Index exceeds kai.vehicle.index.maxFileBytes: size=" + fileBytes + " max=" + maxFileBytes);
        try (InputStream raw = Files.newInputStream(abs);
             DataInputStream in = new DataInputStream(new BufferedInputStream(raw))) {
            int magic = in.readInt();
            if (magic != MAGIC) throw new IOException("Not a KAI Vehicle Visual Index: " + abs);
            int version = in.readInt();
            if (version != FORMAT_VERSION) throw new IOException("Unsupported KAI Vehicle Visual Index format " + version);
            String build = readString(in);
            Instant createdAt = readInstant(in);
            int dims = checkedCount(in.readInt(), 1, MAX_EMBEDDING_DIMENSIONS, "embedding dimensions");
            int sources = checkedCount(in.readInt(), 0, MAX_ENTRIES, "indexed sources");
            String sha = readString(in);
            String profile = readString(in);
            int n = checkedCount(in.readInt(), 0, MAX_ENTRIES, "entries");
            Metadata metadata = new Metadata(version, build, createdAt, dims, sources, sha, profile);
            ArrayList<Entry> entries = new ArrayList<>(Math.min(n, 100_000));
            for (int i = 0; i < n; i++) entries.add(readEntry(in, dims));
            if (in.read() != -1) throw new IOException("Trailing bytes after KAI Vehicle Visual Index payload");
            return new Index(metadata, entries);
        } catch (EOFException ex) {
            throw new IOException("Truncated KAI Vehicle Visual Index: " + abs, ex);
        }
    }

    public static String sha256(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        MessageDigest md;
        try { md = MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException ex) { throw new IllegalStateException("SHA-256 unavailable", ex); }
        try (InputStream in = new BufferedInputStream(Files.newInputStream(path))) {
            byte[] buffer = new byte[1 << 20];
            for (int n; (n = in.read(buffer)) >= 0;) if (n > 0) md.update(buffer, 0, n);
        }
        return HexFormat.of().formatHex(md.digest());
    }

    public static void requireCompatibleModel(Index index, Path reIdModel, boolean strict) throws IOException {
        Objects.requireNonNull(index, "index");
        Objects.requireNonNull(reIdModel, "reIdModel");
        String actual = sha256(reIdModel);
        String expected = index.metadata().reIdModelSha256();
        if (!expected.equals(actual)) {
            String msg = "Vehicle Visual Index Re-ID model mismatch: index=" + expected + " current=" + actual;
            if (strict) throw new IllegalArgumentException(msg);
            System.out.println("[KAI-VEHICLE-INDEX] WARNING " + msg);
        }
    }

    private static void writeEntry(DataOutputStream out, Entry e, int dims) throws IOException {
        writeString(out, e.zoneId());
        writeString(out, e.cameraId());
        writeString(out, e.source().toString());
        out.writeLong(e.sourceSize());
        out.writeLong(e.sourceLastModifiedMillis());
        writeNullableInstant(out, e.startedAt());
        out.writeLong(e.trackId());
        out.writeLong(e.firstSeenUs());
        out.writeLong(e.lastSeenUs());
        out.writeInt(e.observationCount());
        out.writeInt(e.classId());
        writeString(out, e.className());
        out.writeFloat(e.detectorConfidence());
        float[] embedding = e.embedding();
        if (embedding.length != dims) throw new IOException("embedding dimension changed while writing " + e.cameraTrackKey());
        for (float v : embedding) out.writeFloat(v);
        out.writeInt(e.boxes().size());
        for (TimedBox b : e.boxes()) {
            out.writeLong(b.timestampUs());
            out.writeInt(b.x()); out.writeInt(b.y()); out.writeInt(b.width()); out.writeInt(b.height());
            out.writeFloat(b.detectorConfidence());
            out.writeInt(b.classId());
            writeString(out, b.className());
        }
    }

    private static Entry readEntry(DataInputStream in, int dims) throws IOException {
        String zone = readString(in);
        String camera = readString(in);
        Path source = Path.of(readString(in));
        long size = in.readLong();
        long mtime = in.readLong();
        Instant startedAt = readNullableInstant(in);
        long trackId = in.readLong();
        long first = in.readLong();
        long last = in.readLong();
        int observations = checkedCount(in.readInt(), 1, Integer.MAX_VALUE, "observationCount");
        int classId = in.readInt();
        String className = readString(in);
        float confidence = in.readFloat();
        float[] embedding = new float[dims];
        for (int i = 0; i < dims; i++) embedding[i] = in.readFloat();
        int nb = checkedCount(in.readInt(), 0, MAX_BOXES_PER_ENTRY, "boxes");
        ArrayList<TimedBox> boxes = new ArrayList<>(Math.min(nb, 10_000));
        for (int i = 0; i < nb; i++) {
            boxes.add(new TimedBox(in.readLong(), in.readInt(), in.readInt(), in.readInt(), in.readInt(),
                    in.readFloat(), in.readInt(), readString(in)));
        }
        return new Entry(zone, camera, source, size, mtime, startedAt, trackId, first, last, observations,
                classId, className, confidence, embedding, boxes);
    }

    private static void writeString(DataOutputStream out, String value) throws IOException {
        byte[] bytes = (value == null ? "" : value).getBytes(java.nio.charset.StandardCharsets.UTF_8);
        if (bytes.length > MAX_STRING) throw new IOException("string too long");
        out.writeInt(bytes.length); out.write(bytes);
    }
    private static String readString(DataInputStream in) throws IOException {
        int n = checkedCount(in.readInt(), 0, MAX_STRING, "string length");
        byte[] bytes = in.readNBytes(n);
        if (bytes.length != n) throw new EOFException("truncated string");
        return new String(bytes, java.nio.charset.StandardCharsets.UTF_8);
    }
    private static void writeInstant(DataOutputStream out, Instant value) throws IOException {
        out.writeLong(value.getEpochSecond()); out.writeInt(value.getNano());
    }
    private static Instant readInstant(DataInputStream in) throws IOException { return Instant.ofEpochSecond(in.readLong(), in.readInt()); }
    private static void writeNullableInstant(DataOutputStream out, Instant value) throws IOException {
        out.writeBoolean(value != null); if (value != null) writeInstant(out, value);
    }
    private static Instant readNullableInstant(DataInputStream in) throws IOException { return in.readBoolean() ? readInstant(in) : null; }

    private static int checkedCount(int v, int min, int max, String what) throws IOException {
        if (v < min || v > max) throw new IOException("invalid " + what + ": " + v);
        return v;
    }
    private static String requireId(String value, String name) {
        String v = value == null ? "" : value.trim();
        if (v.isEmpty()) throw new IllegalArgumentException(name + " required");
        return v;
    }
    private static String normalizeSha256(String value) {
        String v = value == null ? "" : value.trim().toLowerCase(Locale.ROOT);
        if (!v.matches("[0-9a-f]{64}")) throw new IllegalArgumentException("invalid SHA-256 fingerprint");
        return v;
    }
    private static Instant absolute(Instant startedAt, long sourceTimestampUs) {
        return startedAt == null ? null : startedAt.plusNanos(sourceTimestampUs * 1000L);
    }
    private static float cosineNormalized(float[] a, float[] b) {
        double dot = 0.0;
        for (int i = 0; i < a.length; i++) dot += (double)a[i] * b[i];
        return (float)Math.max(-1.0, Math.min(1.0, dot));
    }
    static void normalizeInPlace(float[] v) {
        double ss = 0.0;
        for (float x : v) { if (!Float.isFinite(x)) throw new IllegalArgumentException("non-finite embedding"); ss += (double)x * x; }
        double n = Math.sqrt(ss);
        if (n < 1e-12) throw new IllegalArgumentException("zero embedding");
        for (int i = 0; i < v.length; i++) v[i] /= (float)n;
    }
}
