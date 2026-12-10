package cl.mc3d.kai.vision;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * V6.32.0 persistent logical vehicle-entity store (KVEI v1).
 *
 * <p>The store sits above KVIX tracks. KVIX remains the immutable visual observation index;
 * KVEI accumulates a logical vehicle across repeated Probe searches, cameras and timestamps.
 * A plate is never inferred from Re-ID: only ANPR plate evidence supplied by
 * {@link KAIVehiclePlateAssociationEngine} is persisted.</p>
 */
public final class KAIVehicleEntityStore {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final int FORMAT_VERSION = 1;
    public static final String POLICY = "PERSISTENT_ENTITY_REID_PRIMARY_ANPR_EVIDENCE_SEPARATE";
    private static final int MAGIC = 0x4B564549; // KVEI
    private static final int MAX_STRING = 1_000_000;
    private static final int MAX_ENTITIES = 2_000_000;
    private static final int MAX_EMBEDDING_DIMENSIONS = 65_536;
    private static final Object IO_LOCK = new Object();

    private KAIVehicleEntityStore() { }

    public enum TrackRelation {
        PRIMARY,
        CONFIRMED,
        CANDIDATE;

        static TrackRelation stronger(TrackRelation a, TrackRelation b) {
            if (a == PRIMARY || b == PRIMARY) return PRIMARY;
            if (a == CONFIRMED || b == CONFIRMED) return CONFIRMED;
            return CANDIDATE;
        }
    }

    public enum MatchReason { NEW_ENTITY, PLATE, EMBEDDING }

    public record Config(boolean enabled,
                         Path storePath,
                         float relativeRankThreshold,
                         float minimumMergeCosine,
                         int maxTracksPerEntity,
                         int maxObservationsPerEntity,
                         boolean strictModel,
                         boolean allowStrongSinglePlateMerge) {
        public Config {
            storePath = Objects.requireNonNull(storePath, "storePath").toAbsolutePath().normalize();
            if (!Float.isFinite(relativeRankThreshold) || relativeRankThreshold <= 0f || relativeRankThreshold > 1f)
                throw new IllegalArgumentException("relativeRankThreshold must be within (0,1]");
            if (!Float.isFinite(minimumMergeCosine) || minimumMergeCosine < -1f || minimumMergeCosine > 1f)
                throw new IllegalArgumentException("minimumMergeCosine must be within [-1,1]");
            maxTracksPerEntity = Math.max(1, maxTracksPerEntity);
            maxObservationsPerEntity = Math.max(1, maxObservationsPerEntity);
        }

        public static Config defaults() {
            String override = System.getProperty("kai.vehicle.entity.store", "").trim();
            Path path = override.isEmpty()
                    ? cl.mc3d.kai.KAIHome.getStateHome().resolve("vehicle").resolve("vehicle-entities.kvei")
                    : Path.of(override);
            return new Config(
                    boolProp("kai.vehicle.entity.enabled", true),
                    path,
                    floatProp("kai.vehicle.entity.relativeRankThreshold", 0.90f),
                    floatProp("kai.vehicle.entity.minimumMergeCosine", 0.85f),
                    Math.max(1, Integer.getInteger("kai.vehicle.entity.maxTracks", 512)),
                    Math.max(1, Integer.getInteger("kai.vehicle.entity.maxObservations", 4096)),
                    boolProp("kai.vehicle.entity.strictModel", true),
                    boolProp("kai.vehicle.entity.allowStrongSinglePlateMerge", false));
        }
    }

    public record Metadata(int formatVersion,
                           String build,
                           Instant createdAt,
                           Instant updatedAt,
                           int embeddingDimensions,
                           String reIdModelSha256) {
        public Metadata {
            if (formatVersion != FORMAT_VERSION) throw new IllegalArgumentException("unsupported entity format " + formatVersion);
            build = build == null || build.isBlank() ? BUILD : build;
            createdAt = createdAt == null ? Instant.now() : createdAt;
            updatedAt = updatedAt == null ? createdAt : updatedAt;
            if (embeddingDimensions <= 0 || embeddingDimensions > MAX_EMBEDDING_DIMENSIONS)
                throw new IllegalArgumentException("invalid embedding dimensions " + embeddingDimensions);
            reIdModelSha256 = normalizeSha256(reIdModelSha256);
        }
    }

    public record TrackRef(String cameraTrackKey,
                           String zoneId,
                           String cameraId,
                           Path source,
                           long trackId,
                           Instant firstObservedAt,
                           Instant lastObservedAt,
                           int observationCount,
                           int classId,
                           String className,
                           float detectorConfidence,
                           float cosineSimilarity,
                           float relativeRank,
                           TrackRelation relation) {
        public TrackRef {
            cameraTrackKey = requireNonBlank(cameraTrackKey, "cameraTrackKey");
            zoneId = requireNonBlank(zoneId, "zoneId");
            cameraId = requireNonBlank(cameraId, "cameraId");
            source = Objects.requireNonNull(source, "source").toAbsolutePath().normalize();
            observationCount = Math.max(1, observationCount);
            className = className == null || className.isBlank() ? "class-" + classId : className;
            relation = relation == null ? TrackRelation.CANDIDATE : relation;
        }
    }

    public record ObservationRef(String cameraTrackKey,
                                 Path source,
                                 long timestampUs,
                                 Instant observedAt,
                                 int x,
                                 int y,
                                 int width,
                                 int height,
                                 float detectorConfidence) {
        public ObservationRef {
            cameraTrackKey = requireNonBlank(cameraTrackKey, "cameraTrackKey");
            source = Objects.requireNonNull(source, "source").toAbsolutePath().normalize();
            if (timestampUs < 0L) throw new IllegalArgumentException("timestampUs must be >= 0");
            if (x < 0 || y < 0 || width <= 0 || height <= 0) throw new IllegalArgumentException("invalid bbox");
        }
        public String key() { return cameraTrackKey + "@" + timestampUs; }
    }

    public record PlateRef(String plateText,
                           int observations,
                           int distinctTracks,
                           int distinctSources,
                           float maximumPlateConfidence,
                           float meanPlateConfidence,
                           String consensusLevel,
                           boolean selected,
                           Instant lastUpdatedAt) {
        public PlateRef {
            plateText = requireNonBlank(plateText, "plateText").toUpperCase(Locale.ROOT);
            observations = Math.max(1, observations);
            distinctTracks = Math.max(1, distinctTracks);
            distinctSources = Math.max(1, distinctSources);
            consensusLevel = consensusLevel == null ? "SINGLE" : consensusLevel;
            lastUpdatedAt = lastUpdatedAt == null ? Instant.now() : lastUpdatedAt;
        }
    }

    public record Entity(String entityId,
                         Instant createdAt,
                         Instant updatedAt,
                         Instant firstObservedAt,
                         Instant lastObservedAt,
                         String className,
                         float[] representativeEmbedding,
                         long embeddingSamples,
                         KAIVehicleVisualPrefilter.Signature colorSignature,
                         long colorSamples,
                         long queryCount,
                         List<TrackRef> tracks,
                         List<ObservationRef> observations,
                         List<PlateRef> plates) {
        public Entity {
            entityId = requireNonBlank(entityId, "entityId");
            createdAt = createdAt == null ? Instant.now() : createdAt;
            updatedAt = updatedAt == null ? createdAt : updatedAt;
            className = className == null || className.isBlank() ? "unknown" : className;
            if (representativeEmbedding == null || representativeEmbedding.length == 0)
                throw new IllegalArgumentException("representativeEmbedding required");
            representativeEmbedding = representativeEmbedding.clone();
            KAIVehicleVisualIndex.normalizeInPlace(representativeEmbedding);
            embeddingSamples = Math.max(1L, embeddingSamples);
            colorSamples = Math.max(colorSignature == null ? 0L : 1L, colorSamples);
            queryCount = Math.max(1L, queryCount);
            tracks = tracks == null ? List.of() : List.copyOf(tracks);
            observations = observations == null ? List.of() : List.copyOf(observations);
            plates = plates == null ? List.of() : List.copyOf(plates);
        }
        @Override public float[] representativeEmbedding() { return representativeEmbedding.clone(); }
        public String selectedPlateText() {
            for (PlateRef p : plates) if (p.selected()) return p.plateText();
            return "";
        }
        public int confirmedTracks() {
            int n = 0;
            for (TrackRef t : tracks) if (t.relation() != TrackRelation.CANDIDATE) n++;
            return n;
        }
    }

    public record Store(Metadata metadata, List<Entity> entities) {
        public Store {
            Objects.requireNonNull(metadata, "metadata");
            entities = entities == null ? List.of() : List.copyOf(entities);
            for (Entity e : entities) {
                if (e.representativeEmbedding().length != metadata.embeddingDimensions())
                    throw new IllegalArgumentException("entity embedding dimension mismatch for " + e.entityId());
            }
        }
    }

    public record UpdateResult(boolean enabled,
                               boolean updated,
                               boolean created,
                               MatchReason matchReason,
                               float entityMatchCosine,
                               int qualifyingTracks,
                               int confirmedTracksAdded,
                               int candidateTracksAdded,
                               Entity entity,
                               int entityCount,
                               Path storePath,
                               long storeBytes,
                               String policy) {
        public UpdateResult {
            matchReason = matchReason == null ? MatchReason.NEW_ENTITY : matchReason;
            storePath = storePath == null ? null : storePath.toAbsolutePath().normalize();
            policy = policy == null ? POLICY : policy;
        }
    }

    public static UpdateResult upsert(KAIVehicleVisualIndex.Index index,
                                      KAIVehicleVisualIndex.SearchResult search,
                                      KAIVehiclePlateAssociationEngine.Result plateAssociation,
                                      KAIVehicleVisualPrefilter.Signature probeColor) throws IOException {
        return upsert(index, search, plateAssociation, probeColor, Config.defaults());
    }

    public static UpdateResult upsert(KAIVehicleVisualIndex.Index index,
                                      KAIVehicleVisualIndex.SearchResult search,
                                      KAIVehiclePlateAssociationEngine.Result plateAssociation,
                                      KAIVehicleVisualPrefilter.Signature probeColor,
                                      Config config) throws IOException {
        Objects.requireNonNull(index, "index");
        Objects.requireNonNull(search, "search");
        config = config == null ? Config.defaults() : config;
        if (!config.enabled()) {
            return new UpdateResult(false, false, false, MatchReason.NEW_ENTITY, Float.NaN, 0, 0, 0,
                    null, 0, config.storePath(), 0L, POLICY);
        }
        if (search.matches().isEmpty() || !Float.isFinite(search.bestCosineSimilarity())) {
            Store existing = loadOrEmpty(config.storePath(), index.metadata());
            return new UpdateResult(true, false, false, MatchReason.NEW_ENTITY, Float.NaN, 0, 0, 0,
                    null, existing.entities().size(), config.storePath(), fileSize(config.storePath()), POLICY);
        }

        float best = search.bestCosineSimilarity();
        ArrayList<KAIVehicleVisualIndex.Match> qualifying = new ArrayList<>();
        for (KAIVehicleVisualIndex.Match m : search.matches()) {
            float relative = KAIVehiclePlateAssociationEngine.relativeRank(m.cosineSimilarity(), best, m.rank());
            if (relative >= config.relativeRankThreshold()) qualifying.add(m);
        }
        if (qualifying.isEmpty()) qualifying.add(search.matches().get(0));
        KAIVehicleVisualIndex.Match primary = qualifying.get(0);

        synchronized (IO_LOCK) {
            Store oldStore = loadOrEmpty(config.storePath(), index.metadata());
            validateCompatibility(oldStore.metadata(), index.metadata(), config.strictModel());
            ArrayList<Entity> entities = new ArrayList<>(oldStore.entities());

            String selectedPlate = plateAssociation != null && plateAssociation.hasSelectedPlate()
                    ? plateAssociation.selectedPlateText().trim().toUpperCase(Locale.ROOT) : "";
            boolean plateMergeEligible = isPlateMergeEligible(plateAssociation, config);
            Entity matched = null;
            MatchReason reason = MatchReason.NEW_ENTITY;
            float matchedCosine = Float.NaN;

            if (plateMergeEligible && !selectedPlate.isBlank()) {
                for (Entity e : entities) {
                    for (PlateRef p : e.plates()) {
                        if (selectedPlate.equalsIgnoreCase(p.plateText())) {
                            matched = e; reason = MatchReason.PLATE; matchedCosine = cosine(primary.entry().embedding(), e.representativeEmbedding());
                            break;
                        }
                    }
                    if (matched != null) break;
                }
            }
            if (matched == null) {
                float bestEntity = -Float.MAX_VALUE;
                for (Entity e : entities) {
                    float sim = cosine(primary.entry().embedding(), e.representativeEmbedding());
                    if (sim > bestEntity) { bestEntity = sim; matched = e; }
                }
                if (matched != null && bestEntity >= config.minimumMergeCosine()) {
                    reason = MatchReason.EMBEDDING;
                    matchedCosine = bestEntity;
                } else {
                    matched = null;
                }
            }

            boolean created = matched == null;
            Entity updated = created
                    ? createEntity(index.metadata(), primary, qualifying, plateAssociation, probeColor, config)
                    : mergeEntity(matched, primary, qualifying, plateAssociation, probeColor, config);
            if (created) entities.add(updated);
            else {
                for (int i = 0; i < entities.size(); i++) {
                    if (entities.get(i).entityId().equals(updated.entityId())) { entities.set(i, updated); break; }
                }
            }
            entities.sort(Comparator.comparing(Entity::updatedAt).reversed().thenComparing(Entity::entityId));
            Metadata meta = new Metadata(FORMAT_VERSION, BUILD, oldStore.metadata().createdAt(), Instant.now(),
                    index.metadata().embeddingDimensions(), index.metadata().reIdModelSha256());
            save(config.storePath(), new Store(meta, entities));

            int confirmedAdded = 0, candidateAdded = 0;
            Set<String> oldTrackKeys = new LinkedHashSet<>();
            if (!created) for (TrackRef t : matched.tracks()) oldTrackKeys.add(t.cameraTrackKey());
            for (TrackRef t : updated.tracks()) {
                if (!oldTrackKeys.contains(t.cameraTrackKey())) {
                    if (t.relation() == TrackRelation.CANDIDATE) candidateAdded++; else confirmedAdded++;
                }
            }
            return new UpdateResult(true, true, created, reason, matchedCosine, qualifying.size(), confirmedAdded,
                    candidateAdded, updated, entities.size(), config.storePath(), fileSize(config.storePath()), POLICY);
        }
    }

    public static Store load(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        Path abs = path.toAbsolutePath().normalize();
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(abs)))) {
            if (in.readInt() != MAGIC) throw new IOException("Not a KAI Vehicle Entity store: " + abs);
            int version = in.readInt();
            if (version != FORMAT_VERSION) throw new IOException("Unsupported KVEI format " + version);
            String build = readString(in);
            Instant created = readInstant(in);
            Instant updated = readInstant(in);
            int dims = checked(in.readInt(), 1, MAX_EMBEDDING_DIMENSIONS, "embedding dimensions");
            String sha = readString(in);
            int count = checked(in.readInt(), 0, MAX_ENTITIES, "entity count");
            Metadata meta = new Metadata(version, build, created, updated, dims, sha);
            ArrayList<Entity> entities = new ArrayList<>(Math.min(count, 100_000));
            for (int i = 0; i < count; i++) entities.add(readEntity(in, dims));
            if (in.read() != -1) throw new IOException("Trailing bytes after KVEI payload");
            return new Store(meta, entities);
        } catch (EOFException ex) {
            throw new IOException("Truncated KAI Vehicle Entity store: " + abs, ex);
        }
    }

    public static void save(Path path, Store store) throws IOException {
        Objects.requireNonNull(path, "path"); Objects.requireNonNull(store, "store");
        Path abs = path.toAbsolutePath().normalize();
        Path parent = abs.getParent(); if (parent != null) Files.createDirectories(parent);
        Path tmp = abs.resolveSibling(abs.getFileName() + ".tmp");
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(tmp)))) {
            Metadata m = store.metadata();
            out.writeInt(MAGIC); out.writeInt(FORMAT_VERSION); writeString(out, m.build());
            writeInstant(out, m.createdAt()); writeInstant(out, m.updatedAt());
            out.writeInt(m.embeddingDimensions()); writeString(out, m.reIdModelSha256());
            out.writeInt(store.entities().size());
            for (Entity e : store.entities()) writeEntity(out, e, m.embeddingDimensions());
        }
        try {
            Files.move(tmp, abs, java.nio.file.StandardCopyOption.REPLACE_EXISTING, java.nio.file.StandardCopyOption.ATOMIC_MOVE);
        } catch (java.nio.file.AtomicMoveNotSupportedException ex) {
            Files.move(tmp, abs, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static Entity createEntity(KAIVehicleVisualIndex.Metadata meta,
                                       KAIVehicleVisualIndex.Match primary,
                                       List<KAIVehicleVisualIndex.Match> qualifying,
                                       KAIVehiclePlateAssociationEngine.Result pa,
                                       KAIVehicleVisualPrefilter.Signature probeColor,
                                       Config config) {
        Instant now = Instant.now();
        String id = entityId(meta.reIdModelSha256(), primary.entry());
        return buildMerged(null, id, now, now, primary, qualifying, pa, probeColor, config);
    }

    private static Entity mergeEntity(Entity old,
                                      KAIVehicleVisualIndex.Match primary,
                                      List<KAIVehicleVisualIndex.Match> qualifying,
                                      KAIVehiclePlateAssociationEngine.Result pa,
                                      KAIVehicleVisualPrefilter.Signature probeColor,
                                      Config config) {
        return buildMerged(old, old.entityId(), old.createdAt(), Instant.now(), primary, qualifying, pa, probeColor, config);
    }

    private static Entity buildMerged(Entity old,
                                      String entityId,
                                      Instant createdAt,
                                      Instant updatedAt,
                                      KAIVehicleVisualIndex.Match primary,
                                      List<KAIVehicleVisualIndex.Match> qualifying,
                                      KAIVehiclePlateAssociationEngine.Result pa,
                                      KAIVehicleVisualPrefilter.Signature probeColor,
                                      Config config) {
        Set<String> confirmedPlateTracks = new LinkedHashSet<>();
        if (pa != null && pa.hasSelectedPlate()) {
            KAIVehiclePlateAssociationEngine.PlateCandidate selected = pa.selectedPlateCandidate();
            if (selected != null) for (var ev : selected.evidence()) confirmedPlateTracks.add(ev.cameraTrackKey());
        }

        LinkedHashMap<String, TrackRef> tracks = new LinkedHashMap<>();
        if (old != null) for (TrackRef t : old.tracks()) tracks.put(t.cameraTrackKey(), t);
        LinkedHashMap<String, ObservationRef> observations = new LinkedHashMap<>();
        if (old != null) for (ObservationRef o : old.observations()) observations.put(o.key(), o);

        float[] centroid = old == null ? new float[primary.entry().embedding().length] : old.representativeEmbedding();
        long embeddingSamples = old == null ? 0L : old.embeddingSamples();
        Set<String> preExistingTracks = new LinkedHashSet<>(tracks.keySet());
        Instant firstObserved = old == null ? null : old.firstObservedAt();
        Instant lastObserved = old == null ? null : old.lastObservedAt();

        float best = primary.cosineSimilarity();
        for (KAIVehicleVisualIndex.Match m : qualifying) {
            KAIVehicleVisualIndex.Entry e = m.entry();
            float relative = KAIVehiclePlateAssociationEngine.relativeRank(m.cosineSimilarity(), best, m.rank());
            TrackRelation relation = m.rank() == 1 ? TrackRelation.PRIMARY
                    : confirmedPlateTracks.contains(e.cameraTrackKey()) ? TrackRelation.CONFIRMED : TrackRelation.CANDIDATE;
            TrackRef incoming = new TrackRef(e.cameraTrackKey(), e.zoneId(), e.cameraId(), e.source(), e.trackId(),
                    e.firstObservedAt(), e.lastObservedAt(), e.observationCount(), e.classId(), e.className(),
                    e.detectorConfidence(), m.cosineSimilarity(), relative, relation);
            TrackRef prior = tracks.get(e.cameraTrackKey());
            if (prior == null) tracks.put(e.cameraTrackKey(), incoming);
            else tracks.put(e.cameraTrackKey(), new TrackRef(prior.cameraTrackKey(), prior.zoneId(), prior.cameraId(), prior.source(),
                    prior.trackId(), earlier(prior.firstObservedAt(), incoming.firstObservedAt()), later(prior.lastObservedAt(), incoming.lastObservedAt()),
                    Math.max(prior.observationCount(), incoming.observationCount()), incoming.classId(), incoming.className(),
                    Math.max(prior.detectorConfidence(), incoming.detectorConfidence()), Math.max(prior.cosineSimilarity(), incoming.cosineSimilarity()),
                    Math.max(prior.relativeRank(), incoming.relativeRank()), TrackRelation.stronger(prior.relation(), incoming.relation())));

            boolean contributesEmbedding = relation != TrackRelation.CANDIDATE && !preExistingTracks.contains(e.cameraTrackKey());
            if (contributesEmbedding) {
                float[] v = e.embedding();
                for (int i = 0; i < centroid.length; i++) centroid[i] = (centroid[i] * embeddingSamples + v[i]) / (embeddingSamples + 1L);
                embeddingSamples++;
                KAIVehicleVisualIndex.normalizeInPlace(centroid);
            }
            if (relation != TrackRelation.CANDIDATE) {
                firstObserved = earlier(firstObserved, e.firstObservedAt());
                lastObserved = later(lastObserved, e.lastObservedAt());
                for (KAIVehicleVisualIndex.TimedBox b : e.boxes()) {
                    ObservationRef o = new ObservationRef(e.cameraTrackKey(), e.source(), b.timestampUs(), absolute(e.startedAt(), b.timestampUs()),
                            b.x(), b.y(), b.width(), b.height(), b.detectorConfidence());
                    observations.putIfAbsent(o.key(), o);
                }
            }
        }
        if (embeddingSamples == 0L) {
            float[] v = primary.entry().embedding();
            System.arraycopy(v, 0, centroid, 0, v.length); embeddingSamples = 1L;
            firstObserved = earlier(firstObserved, primary.entry().firstObservedAt());
            lastObserved = later(lastObserved, primary.entry().lastObservedAt());
        }

        ArrayList<TrackRef> trackList = new ArrayList<>(tracks.values());
        trackList.sort(Comparator.comparing((TrackRef t) -> t.relation().ordinal())
                .thenComparing(Comparator.comparingDouble(TrackRef::relativeRank).reversed())
                .thenComparing(TrackRef::cameraTrackKey));
        if (trackList.size() > config.maxTracksPerEntity()) trackList = new ArrayList<>(trackList.subList(0, config.maxTracksPerEntity()));

        ArrayList<ObservationRef> obsList = new ArrayList<>(observations.values());
        obsList.sort(Comparator.comparing(ObservationRef::observedAt, Comparator.nullsLast(Comparator.naturalOrder()))
                .thenComparingLong(ObservationRef::timestampUs));
        if (obsList.size() > config.maxObservationsPerEntity()) {
            obsList = new ArrayList<>(obsList.subList(obsList.size() - config.maxObservationsPerEntity(), obsList.size()));
        }

        List<PlateRef> plates = mergePlates(old == null ? List.of() : old.plates(), pa, updatedAt);
        KAIVehicleVisualPrefilter.Signature color = combineColor(old == null ? null : old.colorSignature(), old == null ? 0L : old.colorSamples(), probeColor);
        long colorSamples = old == null ? (probeColor == null ? 0L : 1L) : old.colorSamples() + (probeColor == null ? 0L : 1L);
        long queryCount = old == null ? 1L : old.queryCount() + 1L;
        String className = primary.entry().className();
        return new Entity(entityId, createdAt, updatedAt, firstObserved, lastObserved, className, centroid, embeddingSamples,
                color, colorSamples, queryCount, trackList, obsList, plates);
    }

    private static List<PlateRef> mergePlates(List<PlateRef> old,
                                              KAIVehiclePlateAssociationEngine.Result pa,
                                              Instant now) {
        LinkedHashMap<String, PlateRef> map = new LinkedHashMap<>();
        for (PlateRef p : old) map.put(p.plateText(), p);
        if (pa != null) {
            String selected = pa.hasSelectedPlate() ? pa.selectedPlateText().toUpperCase(Locale.ROOT) : "";
            for (var c : pa.plateCandidates()) {
                if (c.plateText().isBlank()) continue;
                String text = c.plateText().toUpperCase(Locale.ROOT);
                PlateRef prior = map.get(text);
                boolean isSelected = selected.equals(text);
                PlateRef next = new PlateRef(text,
                        prior == null ? c.observations() : Math.max(prior.observations(), c.observations()),
                        prior == null ? c.distinctTracks() : Math.max(prior.distinctTracks(), c.distinctTracks()),
                        prior == null ? c.distinctSources() : Math.max(prior.distinctSources(), c.distinctSources()),
                        prior == null ? c.maximumPlateConfidence() : Math.max(prior.maximumPlateConfidence(), c.maximumPlateConfidence()),
                        prior == null ? c.meanPlateConfidence() : Math.max(prior.meanPlateConfidence(), c.meanPlateConfidence()),
                        c.consensusLevel().name(), isSelected || (prior != null && prior.selected()), now);
                map.put(text, next);
            }
            if (!selected.isBlank()) {
                for (Map.Entry<String, PlateRef> e : new ArrayList<>(map.entrySet())) {
                    PlateRef p = e.getValue();
                    if (!p.plateText().equals(selected) && p.selected())
                        map.put(e.getKey(), new PlateRef(p.plateText(), p.observations(), p.distinctTracks(), p.distinctSources(),
                                p.maximumPlateConfidence(), p.meanPlateConfidence(), p.consensusLevel(), false, p.lastUpdatedAt()));
                }
            }
        }
        ArrayList<PlateRef> out = new ArrayList<>(map.values());
        out.sort(Comparator.comparingInt((PlateRef p) -> p.selected() ? 0 : 1)
                .thenComparing(Comparator.comparingInt(PlateRef::distinctTracks).reversed())
                .thenComparing(Comparator.comparingDouble(PlateRef::maximumPlateConfidence).reversed())
                .thenComparing(PlateRef::plateText));
        return List.copyOf(out);
    }

    private static KAIVehicleVisualPrefilter.Signature combineColor(KAIVehicleVisualPrefilter.Signature old,
                                                                    long oldSamples,
                                                                    KAIVehicleVisualPrefilter.Signature incoming) {
        if (incoming == null) return old;
        if (old == null || oldSamples <= 0L) return incoming;
        float[] a = old.hueHistogram(), b = incoming.hueHistogram();
        float[] h = new float[a.length];
        double denom = oldSamples + 1.0;
        double norm = 0.0;
        for (int i = 0; i < h.length; i++) { h[i] = (float) ((a[i] * oldSamples + b[i]) / denom); norm += h[i] * h[i]; }
        norm = Math.sqrt(norm); if (norm > 1e-12) for (int i = 0; i < h.length; i++) h[i] /= (float) norm;
        return new KAIVehicleVisualPrefilter.Signature(h,
                avg(old.blackFraction(), incoming.blackFraction(), oldSamples),
                avg(old.grayFraction(), incoming.grayFraction(), oldSamples),
                avg(old.whiteFraction(), incoming.whiteFraction(), oldSamples),
                avg(old.chromaticFraction(), incoming.chromaticFraction(), oldSamples),
                avg(old.meanSaturation(), incoming.meanSaturation(), oldSamples),
                avg(old.meanValue(), incoming.meanValue(), oldSamples),
                avg(old.reliability(), incoming.reliability(), oldSamples),
                safeAdd(old.sampledPixels(), incoming.sampledPixels()));
    }

    private static float avg(float a, float b, long n) { return (float) ((a * n + b) / (n + 1.0)); }
    private static long safeAdd(long a, long b) { if (Long.MAX_VALUE - a < b) return Long.MAX_VALUE; return a + b; }

    private static boolean isPlateMergeEligible(KAIVehiclePlateAssociationEngine.Result pa, Config config) {
        if (pa == null || !pa.hasSelectedPlate()) return false;
        return switch (pa.decision()) {
            case CONFIRMED_MULTI_TRACK, CONSISTENT_MULTI_OBSERVATION -> true;
            case STRONG_SINGLE_OBSERVATION -> config.allowStrongSinglePlateMerge();
            default -> false;
        };
    }

    private static Store loadOrEmpty(Path path, KAIVehicleVisualIndex.Metadata indexMeta) throws IOException {
        if (!Files.isRegularFile(path)) {
            Instant now = Instant.now();
            return new Store(new Metadata(FORMAT_VERSION, BUILD, now, now, indexMeta.embeddingDimensions(), indexMeta.reIdModelSha256()), List.of());
        }
        return load(path);
    }

    private static void validateCompatibility(Metadata store, KAIVehicleVisualIndex.Metadata index, boolean strict) {
        boolean dims = store.embeddingDimensions() == index.embeddingDimensions();
        boolean model = store.reIdModelSha256().equals(index.reIdModelSha256());
        if (dims && model) return;
        String msg = "KVEI/KVIX compatibility mismatch: entityDims=" + store.embeddingDimensions()
                + " indexDims=" + index.embeddingDimensions() + " entityModel=" + store.reIdModelSha256()
                + " indexModel=" + index.reIdModelSha256();
        if (strict) throw new IllegalArgumentException(msg);
        System.out.println("[KAI-VEHICLE-ENTITY] WARNING " + msg);
    }

    private static String entityId(String reIdSha, KAIVehicleVisualIndex.Entry e) {
        String seed = reIdSha + "|" + e.cameraTrackKey() + "|" + e.firstSeenUs();
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            return "veh-" + HexFormat.of().formatHex(md.digest(seed.getBytes(StandardCharsets.UTF_8))).substring(0, 20);
        } catch (NoSuchAlgorithmException ex) { throw new IllegalStateException(ex); }
    }

    private static float cosine(float[] a, float[] b) {
        if (a.length != b.length) return Float.NaN;
        double dot = 0, aa = 0, bb = 0;
        for (int i = 0; i < a.length; i++) { dot += (double) a[i] * b[i]; aa += (double) a[i] * a[i]; bb += (double) b[i] * b[i]; }
        if (!(aa > 0.0) || !(bb > 0.0)) return 0f;
        return (float) Math.max(-1.0, Math.min(1.0, dot / Math.sqrt(aa * bb)));
    }

    private static Instant absolute(Instant startedAt, long timestampUs) {
        return startedAt == null ? null : startedAt.plusNanos(timestampUs * 1000L);
    }
    private static Instant earlier(Instant a, Instant b) { if (a == null) return b; if (b == null) return a; return a.isBefore(b) ? a : b; }
    private static Instant later(Instant a, Instant b) { if (a == null) return b; if (b == null) return a; return a.isAfter(b) ? a : b; }
    private static long fileSize(Path p) { try { return Files.isRegularFile(p) ? Files.size(p) : 0L; } catch (IOException ex) { return 0L; } }

    private static void writeEntity(DataOutputStream out, Entity e, int dims) throws IOException {
        writeString(out, e.entityId()); writeInstant(out, e.createdAt()); writeInstant(out, e.updatedAt());
        writeNullableInstant(out, e.firstObservedAt()); writeNullableInstant(out, e.lastObservedAt()); writeString(out, e.className());
        float[] emb = e.representativeEmbedding(); if (emb.length != dims) throw new IOException("entity embedding dimension mismatch");
        for (float v : emb) out.writeFloat(v); out.writeLong(e.embeddingSamples());
        out.writeBoolean(e.colorSignature() != null); if (e.colorSignature() != null) writeColor(out, e.colorSignature());
        out.writeLong(e.colorSamples()); out.writeLong(e.queryCount());
        out.writeInt(e.tracks().size()); for (TrackRef t : e.tracks()) writeTrack(out, t);
        out.writeInt(e.observations().size()); for (ObservationRef o : e.observations()) writeObservation(out, o);
        out.writeInt(e.plates().size()); for (PlateRef p : e.plates()) writePlate(out, p);
    }

    private static Entity readEntity(DataInputStream in, int dims) throws IOException {
        String id = readString(in); Instant created = readInstant(in), updated = readInstant(in);
        Instant first = readNullableInstant(in), last = readNullableInstant(in); String cls = readString(in);
        float[] emb = new float[dims]; for (int i = 0; i < dims; i++) emb[i] = in.readFloat(); long embSamples = in.readLong();
        KAIVehicleVisualPrefilter.Signature color = in.readBoolean() ? readColor(in) : null;
        long colorSamples = in.readLong(), queries = in.readLong();
        int tn = checked(in.readInt(), 0, 1_000_000, "track refs"); ArrayList<TrackRef> tracks = new ArrayList<>(tn); for (int i=0;i<tn;i++) tracks.add(readTrack(in));
        int on = checked(in.readInt(), 0, 10_000_000, "observations"); ArrayList<ObservationRef> obs = new ArrayList<>(on); for (int i=0;i<on;i++) obs.add(readObservation(in));
        int pn = checked(in.readInt(), 0, 100_000, "plates"); ArrayList<PlateRef> plates = new ArrayList<>(pn); for (int i=0;i<pn;i++) plates.add(readPlate(in));
        return new Entity(id, created, updated, first, last, cls, emb, embSamples, color, colorSamples, queries, tracks, obs, plates);
    }

    private static void writeTrack(DataOutputStream out, TrackRef t) throws IOException {
        writeString(out,t.cameraTrackKey()); writeString(out,t.zoneId()); writeString(out,t.cameraId()); writeString(out,t.source().toString()); out.writeLong(t.trackId());
        writeNullableInstant(out,t.firstObservedAt()); writeNullableInstant(out,t.lastObservedAt()); out.writeInt(t.observationCount()); out.writeInt(t.classId()); writeString(out,t.className());
        out.writeFloat(t.detectorConfidence()); out.writeFloat(t.cosineSimilarity()); out.writeFloat(t.relativeRank()); out.writeByte(t.relation().ordinal());
    }
    private static TrackRef readTrack(DataInputStream in) throws IOException {
        String key=readString(in), zone=readString(in), cam=readString(in); Path source=Path.of(readString(in)); long tid=in.readLong(); Instant first=readNullableInstant(in), last=readNullableInstant(in);
        int obs=in.readInt(), cid=in.readInt(); String cls=readString(in); float dc=in.readFloat(), cos=in.readFloat(), rel=in.readFloat(); int ro=in.readUnsignedByte();
        TrackRelation relation=TrackRelation.values()[Math.min(ro, TrackRelation.values().length-1)];
        return new TrackRef(key,zone,cam,source,tid,first,last,obs,cid,cls,dc,cos,rel,relation);
    }
    private static void writeObservation(DataOutputStream out, ObservationRef o) throws IOException {
        writeString(out,o.cameraTrackKey()); writeString(out,o.source().toString()); out.writeLong(o.timestampUs()); writeNullableInstant(out,o.observedAt());
        out.writeInt(o.x()); out.writeInt(o.y()); out.writeInt(o.width()); out.writeInt(o.height()); out.writeFloat(o.detectorConfidence());
    }
    private static ObservationRef readObservation(DataInputStream in) throws IOException {
        return new ObservationRef(readString(in),Path.of(readString(in)),in.readLong(),readNullableInstant(in),in.readInt(),in.readInt(),in.readInt(),in.readInt(),in.readFloat());
    }
    private static void writePlate(DataOutputStream out, PlateRef p) throws IOException {
        writeString(out,p.plateText()); out.writeInt(p.observations()); out.writeInt(p.distinctTracks()); out.writeInt(p.distinctSources()); out.writeFloat(p.maximumPlateConfidence()); out.writeFloat(p.meanPlateConfidence());
        writeString(out,p.consensusLevel()); out.writeBoolean(p.selected()); writeInstant(out,p.lastUpdatedAt());
    }
    private static PlateRef readPlate(DataInputStream in) throws IOException {
        return new PlateRef(readString(in),in.readInt(),in.readInt(),in.readInt(),in.readFloat(),in.readFloat(),readString(in),in.readBoolean(),readInstant(in));
    }
    private static void writeColor(DataOutputStream out, KAIVehicleVisualPrefilter.Signature s) throws IOException {
        float[] h=s.hueHistogram(); out.writeInt(h.length); for(float v:h)out.writeFloat(v); out.writeFloat(s.blackFraction()); out.writeFloat(s.grayFraction()); out.writeFloat(s.whiteFraction()); out.writeFloat(s.chromaticFraction()); out.writeFloat(s.meanSaturation()); out.writeFloat(s.meanValue()); out.writeFloat(s.reliability()); out.writeLong(s.sampledPixels());
    }
    private static KAIVehicleVisualPrefilter.Signature readColor(DataInputStream in) throws IOException {
        int n=checked(in.readInt(),24,24,"hue bins"); float[] h=new float[n]; for(int i=0;i<n;i++)h[i]=in.readFloat();
        return new KAIVehicleVisualPrefilter.Signature(h,in.readFloat(),in.readFloat(),in.readFloat(),in.readFloat(),in.readFloat(),in.readFloat(),in.readFloat(),in.readLong());
    }

    private static void writeString(DataOutputStream out, String s) throws IOException { byte[] b=(s==null?"":s).getBytes(StandardCharsets.UTF_8); if(b.length>MAX_STRING)throw new IOException("string too long"); out.writeInt(b.length); out.write(b); }
    private static String readString(DataInputStream in) throws IOException { int n=checked(in.readInt(),0,MAX_STRING,"string bytes"); byte[] b=in.readNBytes(n); if(b.length!=n)throw new EOFException(); return new String(b,StandardCharsets.UTF_8); }
    private static void writeInstant(DataOutputStream out, Instant v) throws IOException { out.writeLong(v.getEpochSecond()); out.writeInt(v.getNano()); }
    private static Instant readInstant(DataInputStream in) throws IOException { return Instant.ofEpochSecond(in.readLong(),in.readInt()); }
    private static void writeNullableInstant(DataOutputStream out, Instant v) throws IOException { out.writeBoolean(v!=null); if(v!=null)writeInstant(out,v); }
    private static Instant readNullableInstant(DataInputStream in) throws IOException { return in.readBoolean()?readInstant(in):null; }
    private static int checked(int value,int min,int max,String what) throws IOException { if(value<min||value>max)throw new IOException("invalid "+what+": "+value); return value; }
    private static String requireNonBlank(String s,String what){ if(s==null||s.isBlank())throw new IllegalArgumentException(what+" required"); return s; }
    private static String normalizeSha256(String s){ String v=s==null?"":s.trim().toLowerCase(Locale.ROOT); if(!v.matches("[0-9a-f]{64}"))throw new IllegalArgumentException("invalid SHA-256"); return v; }
    private static boolean boolProp(String name, boolean def){ String v=System.getProperty(name); if(v==null||v.isBlank())return def; return switch(v.trim().toLowerCase(Locale.ROOT)){case"true","1","yes","on"->true;case"false","0","no","off"->false;default->def;}; }
    private static float floatProp(String name,float def){ String v=System.getProperty(name); if(v==null||v.isBlank())return def; try{return Float.parseFloat(v.trim());}catch(NumberFormatException ex){return def;} }
}
