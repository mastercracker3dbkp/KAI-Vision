package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIVideoFrameDecoder;
import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Properties;
import java.util.concurrent.ConcurrentHashMap;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * V6.32.0 associates high-ranked Vehicle Re-ID tracks with plate text
 * actually read from source-video pixels and consolidates independent ANPR
 * evidence without turning Re-ID/OCR scores into a synthetic probability.
 *
 * <p>Vehicle Re-ID and ANPR remain independent evidence domains. Re-ID only
 * selects which historical observations are worth reopening. A plate candidate
 * is emitted only when {@link KAIVehiclePlateRecognizer} reads characters from
 * a decoded observation. No plate is inferred from visual similarity.</p>
 */
public final class KAIVehiclePlateAssociationEngine {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final String POLICY = "REID_SELECTS_OBSERVATIONS_BEST_FRAME_GEOMETRY_ANPR_CONSENSUS_PERF_V3";
    private static final String CACHE_FORMAT = "KAI_VEHICLE_ANPR_CACHE_V3";
    private static final ConcurrentHashMap<String, CachedAnpr> ANPR_CACHE = new ConcurrentHashMap<>();
    private static final Object PERSISTENT_CACHE_LOCK = new Object();
    private static volatile boolean persistentCacheLoaded = false;

    public enum ConsensusLevel {
        MULTI_TRACK,
        MULTI_OBSERVATION,
        STRONG_SINGLE,
        SINGLE
    }

    public enum Decision {
        NO_READABLE_PLATE,
        CONFIRMED_MULTI_TRACK,
        CONSISTENT_MULTI_OBSERVATION,
        STRONG_SINGLE_OBSERVATION,
        UNCONFIRMED_SINGLE_OBSERVATION,
        CONFLICTING_PLATE_READINGS
    }

    public record Config(float relativeRankThreshold,
                         int maxTracks,
                         int maxObservationsPerTrack,
                         long seekBeforeUs,
                         long seekAfterUs,
                         int maxDecodedFramesPerObservation,
                         int minConsensusObservations,
                         int minConsensusTracks,
                         float strongSinglePlateConfidence,
                         float conflictConfidenceDelta,
                         long minObservationSpacingUs,
                         long decodeEarlyStopDeltaUs,
                         boolean cacheEnabled,
                         boolean persistentCacheEnabled,
                         boolean cacheNegativeReads,
                         boolean earlyStopEnabled) {
        public Config {
            if (!Float.isFinite(relativeRankThreshold) || relativeRankThreshold <= 0f || relativeRankThreshold > 1f)
                throw new IllegalArgumentException("relativeRankThreshold must be within (0,1]");
            maxTracks = Math.max(1, maxTracks);
            maxObservationsPerTrack = Math.max(1, maxObservationsPerTrack);
            seekBeforeUs = Math.max(0L, seekBeforeUs);
            seekAfterUs = Math.max(1_000L, seekAfterUs);
            maxDecodedFramesPerObservation = Math.max(1, maxDecodedFramesPerObservation);
            minConsensusObservations = Math.max(2, minConsensusObservations);
            minConsensusTracks = Math.max(2, minConsensusTracks);
            if (!Float.isFinite(strongSinglePlateConfidence) || strongSinglePlateConfidence < 0f || strongSinglePlateConfidence > 1f)
                throw new IllegalArgumentException("strongSinglePlateConfidence must be within [0,1]");
            if (!Float.isFinite(conflictConfidenceDelta) || conflictConfidenceDelta < 0f || conflictConfidenceDelta > 1f)
                throw new IllegalArgumentException("conflictConfidenceDelta must be within [0,1]");
            minObservationSpacingUs = Math.max(0L, minObservationSpacingUs);
            decodeEarlyStopDeltaUs = Math.max(0L, decodeEarlyStopDeltaUs);
        }

        /** V6.32.0-compatible constructor. */
        public Config(float relativeRankThreshold,
                      int maxTracks,
                      int maxObservationsPerTrack,
                      long seekBeforeUs,
                      long seekAfterUs,
                      int maxDecodedFramesPerObservation,
                      int minConsensusObservations,
                      int minConsensusTracks,
                      float strongSinglePlateConfidence,
                      float conflictConfidenceDelta) {
            this(relativeRankThreshold, maxTracks, maxObservationsPerTrack, seekBeforeUs, seekAfterUs,
                    maxDecodedFramesPerObservation, minConsensusObservations, minConsensusTracks,
                    strongSinglePlateConfidence, conflictConfidenceDelta,
                    250_000L, 20_000L, true, false, true, true);
        }

        /** V6.32.0-compatible constructor. */
        public Config(float relativeRankThreshold,
                      int maxTracks,
                      int maxObservationsPerTrack,
                      long seekBeforeUs,
                      long seekAfterUs,
                      int maxDecodedFramesPerObservation) {
            this(relativeRankThreshold, maxTracks, maxObservationsPerTrack, seekBeforeUs, seekAfterUs,
                    maxDecodedFramesPerObservation, 2, 2, 0.95f, 0.05f);
        }

        public static Config defaults() {
            return new Config(
                    floatProp("kai.vehicle.index.anpr.relativeRankThreshold", 0.90f),
                    Math.max(1, Integer.getInteger("kai.vehicle.index.anpr.maxTracks", 8)),
                    Math.max(1, Integer.getInteger("kai.vehicle.index.anpr.maxObservationsPerTrack", 6)),
                    Math.max(0L, Long.getLong("kai.vehicle.index.anpr.seekBeforeUs", 50_000L)),
                    Math.max(1_000L, Long.getLong("kai.vehicle.index.anpr.seekAfterUs", 100_000L)),
                    Math.max(1, Integer.getInteger("kai.vehicle.index.anpr.maxDecodedFramesPerObservation", 4)),
                    Math.max(2, Integer.getInteger("kai.vehicle.index.anpr.consensus.minObservations", 2)),
                    Math.max(2, Integer.getInteger("kai.vehicle.index.anpr.consensus.minTracks", 2)),
                    floatProp("kai.vehicle.index.anpr.consensus.strongSingleConfidence", 0.95f),
                    floatProp("kai.vehicle.index.anpr.consensus.conflictConfidenceDelta", 0.05f),
                    Math.max(0L, Long.getLong("kai.vehicle.index.anpr.minObservationSpacingUs", 250_000L)),
                    Math.max(0L, Long.getLong("kai.vehicle.index.anpr.decodeEarlyStopDeltaUs", 20_000L)),
                    boolProp("kai.vehicle.index.anpr.cache.enabled", true),
                    boolProp("kai.vehicle.index.anpr.cache.persistent", true),
                    boolProp("kai.vehicle.index.anpr.cache.negative", true),
                    boolProp("kai.vehicle.index.anpr.earlyStop.enabled", true));
        }

        private static float floatProp(String name, float def) {
            String raw = System.getProperty(name);
            if (raw == null || raw.isBlank()) return def;
            try { return Float.parseFloat(raw.trim()); }
            catch (NumberFormatException ex) { return def; }
        }

        private static boolean boolProp(String name, boolean def) {
            String raw = System.getProperty(name);
            if (raw == null || raw.isBlank()) return def;
            return switch (raw.trim().toLowerCase(Locale.ROOT)) {
                case "true", "1", "yes", "on" -> true;
                case "false", "0", "no", "off" -> false;
                default -> def;
            };
        }
    }

    public record Evidence(int vehicleRank,
                           float vehicleCosineSimilarity,
                           float vehicleRelativeRank,
                           String cameraTrackKey,
                           Path source,
                           long requestedTimestampUs,
                           long decodedTimestampUs,
                           int vehicleX,
                           int vehicleY,
                           int vehicleWidth,
                           int vehicleHeight,
                           int plateX,
                           int plateY,
                           int plateWidth,
                           int plateHeight,
                           float plateDetectorScore,
                           String rawOcrText,
                           String plateText,
                           float plateConfidence,
                           String anprBackend) {
        public Evidence {
            cameraTrackKey = Objects.requireNonNull(cameraTrackKey, "cameraTrackKey");
            source = Objects.requireNonNull(source, "source").toAbsolutePath().normalize();
            rawOcrText = rawOcrText == null ? "" : rawOcrText;
            plateText = plateText == null ? "" : plateText;
            anprBackend = anprBackend == null ? "" : anprBackend;
        }
    }

    public record PlateCandidate(int rank,
                                 String plateText,
                                 int observations,
                                 int distinctTracks,
                                 int distinctSources,
                                 float maximumPlateConfidence,
                                 float meanPlateConfidence,
                                 float bestVehicleRelativeRank,
                                 float bestVehicleCosineSimilarity,
                                 long firstEvidenceTimestampUs,
                                 long lastEvidenceTimestampUs,
                                 ConsensusLevel consensusLevel,
                                 List<Evidence> evidence) {
        public PlateCandidate {
            plateText = plateText == null ? "" : plateText;
            consensusLevel = consensusLevel == null ? ConsensusLevel.SINGLE : consensusLevel;
            evidence = evidence == null ? List.of() : List.copyOf(evidence);
        }
    }

    public record Result(int inputMatches,
                         int qualifyingMatches,
                         int tracksScanned,
                         int staleOrMissingSources,
                         int observationsAttempted,
                         int observationsSkippedBySpacing,
                         int decoderInvocations,
                         int framesDecoded,
                         int cacheHits,
                         int cacheMisses,
                         int negativeCacheHits,
                         int readableEvidence,
                         boolean earlyStopped,
                         float bestVehicleCosineSimilarity,
                         Config config,
                         List<PlateCandidate> plateCandidates,
                         String selectedPlateText,
                         String runnerUpPlateText,
                         Decision decision,
                         boolean conflictingCandidates,
                         double elapsedMs,
                         String decoderBackend,
                         String anprBackend,
                         String policy) {
        public Result {
            Objects.requireNonNull(config, "config");
            plateCandidates = plateCandidates == null ? List.of() : List.copyOf(plateCandidates);
            selectedPlateText = selectedPlateText == null ? "" : selectedPlateText;
            runnerUpPlateText = runnerUpPlateText == null ? "" : runnerUpPlateText;
            decision = decision == null ? Decision.NO_READABLE_PLATE : decision;
            decoderBackend = decoderBackend == null ? "" : decoderBackend;
            anprBackend = anprBackend == null ? "" : anprBackend;
            policy = policy == null || policy.isBlank() ? POLICY : policy;
        }
        public PlateCandidate bestPlateCandidate() {
            return plateCandidates.isEmpty() ? null : plateCandidates.get(0);
        }
        public PlateCandidate selectedPlateCandidate() {
            if (selectedPlateText.isBlank()) return null;
            for (PlateCandidate c : plateCandidates) if (selectedPlateText.equals(c.plateText())) return c;
            return null;
        }
        public boolean hasSelectedPlate() { return !selectedPlateText.isBlank(); }
        public int sourceOpensAvoided() { return cacheHits; }
    }

    private record Decoded(long timestampUs, BufferedImage image, int decodedFrames, double frameQuality, long deltaUs) { }
    private record WeightedBox(KAIVehicleVisualIndex.TimedBox box, double quality) { }
    private record ObservationSelection(List<KAIVehicleVisualIndex.TimedBox> boxes, int skippedBySpacing) { }
    private record CachedAnpr(boolean readable,
                              long decodedTimestampUs,
                              int vehicleX, int vehicleY, int vehicleWidth, int vehicleHeight,
                              int plateX, int plateY, int plateWidth, int plateHeight,
                              float plateDetectorScore, String rawOcrText, String plateText,
                              float plateConfidence, String backend) {
        CachedAnpr {
            rawOcrText = rawOcrText == null ? "" : rawOcrText;
            plateText = plateText == null ? "" : plateText;
            backend = backend == null ? "" : backend;
        }
    }
    private record Consolidation(List<PlateCandidate> candidates,
                                 String selectedPlate,
                                 String runnerUpPlate,
                                 Decision decision,
                                 boolean conflict) { }

    private final KAIVideoFrameDecoder decoder;
    private final KAIVehiclePlateRecognizer recognizer;
    private final Config config;

    public KAIVehiclePlateAssociationEngine(KAIVideoFrameDecoder decoder,
                                             KAIVehiclePlateRecognizer recognizer) {
        this(decoder, recognizer, Config.defaults());
    }

    public KAIVehiclePlateAssociationEngine(KAIVideoFrameDecoder decoder,
                                             KAIVehiclePlateRecognizer recognizer,
                                             Config config) {
        this.decoder = Objects.requireNonNull(decoder, "decoder");
        this.recognizer = Objects.requireNonNull(recognizer, "recognizer");
        this.config = Objects.requireNonNull(config, "config");
    }

    public Config config() { return config; }

    public Result associate(KAIVehicleVisualIndex.SearchResult search) throws Exception {
        Objects.requireNonNull(search, "search");
        long t0 = System.nanoTime();
        if (config.cacheEnabled() && config.persistentCacheEnabled()) ensurePersistentCacheLoaded();

        List<KAIVehicleVisualIndex.Match> matches = search.matches();
        float best = search.bestCosineSimilarity();
        if (matches.isEmpty() || !Float.isFinite(best)) {
            return new Result(matches.size(), 0, 0, 0, 0, 0, 0, 0,
                    0, 0, 0, 0, false, best, config,
                    List.of(), "", "", Decision.NO_READABLE_PLATE, false,
                    (System.nanoTime() - t0) / 1e6,
                    decoder.backendId(), recognizer.backendId(), POLICY);
        }

        ArrayList<KAIVehicleVisualIndex.Match> qualifying = new ArrayList<>();
        for (KAIVehicleVisualIndex.Match m : matches) {
            float relative = relativeRank(m.cosineSimilarity(), best, m.rank());
            if (relative >= config.relativeRankThreshold()) qualifying.add(m);
            if (qualifying.size() >= config.maxTracks()) break;
        }

        int stale = 0;
        int tracksScanned = 0;
        int attempted = 0;
        int skippedBySpacing = 0;
        int decoderInvocations = 0;
        int framesDecoded = 0;
        int cacheHits = 0;
        int cacheMisses = 0;
        int negativeCacheHits = 0;
        boolean earlyStopped = false;
        ArrayList<Evidence> readable = new ArrayList<>();
        LinkedHashMap<String, CachedAnpr> dirtyCache = new LinkedHashMap<>();

        scan:
        for (KAIVehicleVisualIndex.Match match : qualifying) {
            KAIVehicleVisualIndex.Entry entry = match.entry();
            Path source = entry.source();
            if (!Files.isRegularFile(source) || entry.sourceLooksStale()) {
                stale++;
                continue;
            }
            tracksScanned++;
            float relative = relativeRank(match.cosineSimilarity(), best, match.rank());
            ObservationSelection selection = selectObservations(entry.boxes(), config.maxObservationsPerTrack(), config.minObservationSpacingUs());
            skippedBySpacing += selection.skippedBySpacing();

            for (KAIVehicleVisualIndex.TimedBox box : selection.boxes()) {
                attempted++;
                String cacheKey = null;
                CachedAnpr cached = null;
                if (config.cacheEnabled()) {
                    cacheKey = cacheKey(source, box);
                    cached = ANPR_CACHE.get(cacheKey);
                    if (cached != null) {
                        cacheHits++;
                        if (!cached.readable()) negativeCacheHits++;
                    } else {
                        cacheMisses++;
                    }
                }

                if (cached != null) {
                    if (cached.readable()) {
                        readable.add(evidenceFromCached(match, relative, entry.cameraTrackKey(), source, box.timestampUs(), cached));
                        if (shouldEarlyStop(readable, config)) {
                            earlyStopped = true;
                            break scan;
                        }
                    }
                    continue;
                }

                decoderInvocations++;
                Decoded decoded = decodeBest(source, box.timestampUs(), box);
                if (decoded == null || decoded.image() == null) {
                    if (config.cacheEnabled() && config.cacheNegativeReads()) {
                        CachedAnpr negative = negativeCached(box);
                        ANPR_CACHE.put(cacheKey, negative);
                        dirtyCache.put(cacheKey, negative);
                    }
                    continue;
                }
                framesDecoded += decoded.decodedFrames();
                BufferedImage frame = decoded.image();
                int x1 = clamp(box.x(), 0, Math.max(0, frame.getWidth() - 1));
                int y1 = clamp(box.y(), 0, Math.max(0, frame.getHeight() - 1));
                int x2 = clamp(box.x() + box.width(), x1 + 1, frame.getWidth());
                int y2 = clamp(box.y() + box.height(), y1 + 1, frame.getHeight());
                BufferedImage vehicleCrop = copyCrop(frame, x1, y1, x2 - x1, y2 - y1);
                KAIVehiclePlateRecognizer.Result anpr = recognizer.recognizeVehicle(vehicleCrop);
                KAIVehiclePlateRecognizer.Observation o = anpr.bestReadable();

                CachedAnpr computed;
                if (o != null && o.textRead()) {
                    computed = new CachedAnpr(true, decoded.timestampUs(),
                            x1, y1, x2 - x1, y2 - y1,
                            x1 + o.x(), y1 + o.y(), o.width(), o.height(),
                            o.plateDetectorScore(), o.rawOcrText(), o.plateText(), o.plateConfidence(), o.backend());
                    readable.add(evidenceFromCached(match, relative, entry.cameraTrackKey(), source, box.timestampUs(), computed));
                } else {
                    computed = new CachedAnpr(false, decoded.timestampUs(),
                            x1, y1, x2 - x1, y2 - y1,
                            0, 0, 0, 0, 0f, "", "", 0f, recognizer.backendId());
                }

                if (config.cacheEnabled() && (computed.readable() || config.cacheNegativeReads())) {
                    ANPR_CACHE.put(cacheKey, computed);
                    dirtyCache.put(cacheKey, computed);
                }

                if (computed.readable() && shouldEarlyStop(readable, config)) {
                    earlyStopped = true;
                    break scan;
                }
            }
        }

        if (config.cacheEnabled() && config.persistentCacheEnabled() && !dirtyCache.isEmpty()) {
            flushPersistentCache();
        }

        Consolidation consolidation = consolidate(readable, config);
        return new Result(matches.size(), qualifying.size(), tracksScanned, stale, attempted,
                skippedBySpacing, decoderInvocations, framesDecoded, cacheHits, cacheMisses,
                negativeCacheHits, readable.size(), earlyStopped, best, config, consolidation.candidates(),
                consolidation.selectedPlate(), consolidation.runnerUpPlate(), consolidation.decision(),
                consolidation.conflict(), (System.nanoTime() - t0) / 1e6,
                decoder.backendId(), recognizer.backendId(), POLICY);
    }

    private Decoded decodeBest(Path source, long targetUs, KAIVehicleVisualIndex.TimedBox box) throws Exception {
        long start = Math.max(0L, targetUs - config.seekBeforeUs());
        long end = targetUs + config.seekAfterUs();
        final BufferedImage[] bestImage = {null};
        final long[] bestTimestamp = {-1L};
        final long[] bestDelta = {Long.MAX_VALUE};
        final double[] bestQuality = {-1.0};
        final double[] bestScore = {-Double.MAX_VALUE};
        final int[] decoded = {0};
        final boolean qualityEnabled = boolSystemProp("kai.vehicle.index.anpr.bestFrame.enabled", true);
        final double temporalWeight = doubleSystemProp("kai.vehicle.index.anpr.bestFrame.temporalWeight", 0.22, 0.0, 1.0);
        final double earlyQuality = doubleSystemProp("kai.vehicle.index.anpr.bestFrame.earlyStopQuality", 0.72, 0.0, 1.0);
        final long temporalScale = Math.max(1L, Math.max(config.seekBeforeUs(), config.seekAfterUs()));
        KAIVideoFrameDecoder.DecodeRequest request = new KAIVideoFrameDecoder.DecodeRequest(
                1_000L, config.maxDecodedFramesPerObservation(), start, end);
        decoder.decode(source, request, frame -> {
            decoded[0]++;
            long delta = Math.abs(frame.timestampUs() - targetUs);
            double frameQuality = 0.0;
            if (qualityEnabled) {
                BufferedImage img = frame.image();
                int x1 = clamp(box.x(), 0, Math.max(0, img.getWidth() - 1));
                int y1 = clamp(box.y(), 0, Math.max(0, img.getHeight() - 1));
                int x2 = clamp(box.x() + box.width(), x1 + 1, img.getWidth());
                int y2 = clamp(box.y() + box.height(), y1 + 1, img.getHeight());
                frameQuality = KAIPlateGeometryNormalizer.visualQuality(copyCrop(img, x1, y1, x2 - x1, y2 - y1));
            }
            double temporal = 1.0 - Math.min(1.0, delta / (double) temporalScale);
            double score = qualityEnabled
                    ? (1.0 - temporalWeight) * frameQuality + temporalWeight * temporal
                    : temporal;
            if (score > bestScore[0] || (score == bestScore[0] && delta < bestDelta[0])) {
                bestScore[0] = score;
                bestDelta[0] = delta;
                bestTimestamp[0] = frame.timestampUs();
                bestImage[0] = frame.image();
                bestQuality[0] = frameQuality;
            }
            // Time proximity alone is not enough when quality selection is enabled.
            // Stop early only when the frame is both close to the indexed timestamp
            // and visually sharp/contrasted enough for plate OCR.
            boolean closeEnough = delta <= config.decodeEarlyStopDeltaUs();
            boolean goodEnough = !qualityEnabled || frameQuality >= earlyQuality;
            return !(closeEnough && goodEnough);
        });
        return bestImage[0] == null ? null
                : new Decoded(bestTimestamp[0], bestImage[0], decoded[0], Math.max(0.0, bestQuality[0]), bestDelta[0]);
    }

    private static ObservationSelection selectObservations(List<KAIVehicleVisualIndex.TimedBox> boxes,
                                                            int limit,
                                                            long minSpacingUs) {
        if (boxes == null || boxes.isEmpty()) return new ObservationSelection(List.of(), 0);
        ArrayList<WeightedBox> weighted = new ArrayList<>(boxes.size());
        for (KAIVehicleVisualIndex.TimedBox b : boxes) {
            double area = (double) b.width() * b.height();
            double conf = Float.isFinite(b.detectorConfidence()) ? Math.max(0.05, b.detectorConfidence()) : 0.05;
            weighted.add(new WeightedBox(b, area * conf));
        }
        weighted.sort(Comparator.comparingDouble(WeightedBox::quality).reversed()
                .thenComparingLong(w -> w.box().timestampUs()));
        ArrayList<KAIVehicleVisualIndex.TimedBox> selected = new ArrayList<>(Math.min(limit, weighted.size()));
        Set<Long> seen = new LinkedHashSet<>();
        int skipped = 0;
        for (WeightedBox wb : weighted) {
            long ts = wb.box().timestampUs();
            if (!seen.add(ts)) { skipped++; continue; }
            boolean tooClose = false;
            if (minSpacingUs > 0L) {
                for (KAIVehicleVisualIndex.TimedBox chosen : selected) {
                    long delta = absDiff(ts, chosen.timestampUs());
                    if (delta < minSpacingUs) { tooClose = true; break; }
                }
            }
            if (tooClose) { skipped++; continue; }
            selected.add(wb.box());
            if (selected.size() >= limit) break;
        }
        return new ObservationSelection(List.copyOf(selected), skipped);
    }

    private static long absDiff(long a, long b) {
        if (a >= b) return a - b;
        return b - a;
    }

    private static boolean shouldEarlyStop(List<Evidence> readable, Config config) {
        if (!config.earlyStopEnabled() || readable.size() < config.minConsensusTracks()) return false;
        Consolidation c = consolidate(readable, config);
        return c.decision() == Decision.CONFIRMED_MULTI_TRACK && !c.conflict();
    }

    private Evidence evidenceFromCached(KAIVehicleVisualIndex.Match match,
                                        float relative,
                                        String cameraTrackKey,
                                        Path source,
                                        long requestedTimestampUs,
                                        CachedAnpr c) {
        return new Evidence(match.rank(), match.cosineSimilarity(), relative,
                cameraTrackKey, source, requestedTimestampUs, c.decodedTimestampUs(),
                c.vehicleX(), c.vehicleY(), c.vehicleWidth(), c.vehicleHeight(),
                c.plateX(), c.plateY(), c.plateWidth(), c.plateHeight(),
                c.plateDetectorScore(), c.rawOcrText(), c.plateText(), c.plateConfidence(), c.backend());
    }

    private CachedAnpr negativeCached(KAIVehicleVisualIndex.TimedBox box) {
        return new CachedAnpr(false, -1L, box.x(), box.y(), box.width(), box.height(),
                0, 0, 0, 0, 0f, "", "", 0f, recognizer.backendId());
    }

    private String cacheKey(Path source, KAIVehicleVisualIndex.TimedBox box) {
        try {
            Path normalized = source.toAbsolutePath().normalize();
            long size = Files.size(normalized);
            long mtime = Files.getLastModifiedTime(normalized).toMillis();
            String material = CACHE_FORMAT + "|" + normalized + "|" + size + "|" + mtime
                    + "|" + box.timestampUs() + "|" + box.x() + "|" + box.y() + "|" + box.width() + "|" + box.height()
                    + "|" + recognizer.cacheIdentity();
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            return HexFormat.of().formatHex(digest.digest(material.getBytes(StandardCharsets.UTF_8)));
        } catch (Exception ex) {
            // Cache failures must never make the inference path fail.
            String fallback = source.toAbsolutePath().normalize() + "|" + box.timestampUs() + "|"
                    + box.x() + "|" + box.y() + "|" + box.width() + "|" + box.height() + "|" + recognizer.cacheIdentity();
            return Integer.toHexString(fallback.hashCode());
        }
    }

    private static Path persistentCachePath() {
        String configured = System.getProperty("kai.vehicle.index.anpr.cache.path");
        if (configured != null && !configured.isBlank()) return Path.of(configured.trim()).toAbsolutePath().normalize();
        return cl.mc3d.kai.KAIHome.getCacheHome().resolve("vehicle-anpr-v3.properties")
                .toAbsolutePath().normalize();
    }

    private static void ensurePersistentCacheLoaded() {
        if (persistentCacheLoaded) return;
        synchronized (PERSISTENT_CACHE_LOCK) {
            if (persistentCacheLoaded) return;
            Path file = persistentCachePath();
            if (Files.isRegularFile(file)) {
                Properties props = new Properties();
                try (var in = Files.newInputStream(file)) {
                    props.load(in);
                    if (CACHE_FORMAT.equals(props.getProperty("format"))) {
                        for (String name : props.stringPropertyNames()) {
                            if (!name.startsWith("entry.")) continue;
                            CachedAnpr c = decodeCacheValue(props.getProperty(name));
                            if (c != null) ANPR_CACHE.put(name.substring("entry.".length()), c);
                        }
                    }
                } catch (Exception ignored) {
                    // Corrupt/stale cache is an optimization miss, never an inference failure.
                }
            }
            persistentCacheLoaded = true;
        }
    }

    private static void flushPersistentCache() {
        synchronized (PERSISTENT_CACHE_LOCK) {
            Path file = persistentCachePath();
            try {
                Path parent = file.getParent();
                if (parent != null) Files.createDirectories(parent);
                Properties props = new Properties();
                props.setProperty("format", CACHE_FORMAT);
                for (Map.Entry<String, CachedAnpr> e : ANPR_CACHE.entrySet()) {
                    props.setProperty("entry." + e.getKey(), encodeCacheValue(e.getValue()));
                }
                Path tmp = file.resolveSibling(file.getFileName() + ".tmp");
                try (var out = Files.newOutputStream(tmp, StandardOpenOption.CREATE,
                        StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE)) {
                    props.store(out, "Phoenix/KAI vehicle ANPR observation cache");
                }
                try {
                    Files.move(tmp, file, java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                            java.nio.file.StandardCopyOption.ATOMIC_MOVE);
                } catch (java.nio.file.AtomicMoveNotSupportedException ex) {
                    Files.move(tmp, file, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                }
            } catch (Exception ignored) {
                // Persistent caching is optional. Keep the in-memory cache.
            }
        }
    }

    private static String encodeCacheValue(CachedAnpr c) {
        return (c.readable() ? "1" : "0") + "\t" + c.decodedTimestampUs()
                + "\t" + c.vehicleX() + "\t" + c.vehicleY() + "\t" + c.vehicleWidth() + "\t" + c.vehicleHeight()
                + "\t" + c.plateX() + "\t" + c.plateY() + "\t" + c.plateWidth() + "\t" + c.plateHeight()
                + "\t" + c.plateDetectorScore() + "\t" + b64(c.rawOcrText()) + "\t" + b64(c.plateText())
                + "\t" + c.plateConfidence() + "\t" + b64(c.backend());
    }

    private static CachedAnpr decodeCacheValue(String value) {
        if (value == null) return null;
        try {
            String[] p = value.split("\\t", -1);
            if (p.length != 15) return null;
            return new CachedAnpr("1".equals(p[0]), Long.parseLong(p[1]),
                    Integer.parseInt(p[2]), Integer.parseInt(p[3]), Integer.parseInt(p[4]), Integer.parseInt(p[5]),
                    Integer.parseInt(p[6]), Integer.parseInt(p[7]), Integer.parseInt(p[8]), Integer.parseInt(p[9]),
                    Float.parseFloat(p[10]), unb64(p[11]), unb64(p[12]), Float.parseFloat(p[13]), unb64(p[14]));
        } catch (Exception ex) {
            return null;
        }
    }

    private static String b64(String s) {
        return java.util.Base64.getUrlEncoder().withoutPadding()
                .encodeToString((s == null ? "" : s).getBytes(StandardCharsets.UTF_8));
    }

    private static String unb64(String s) {
        if (s == null || s.isEmpty()) return "";
        return new String(java.util.Base64.getUrlDecoder().decode(s), StandardCharsets.UTF_8);
    }

    private static Consolidation consolidate(List<Evidence> rawEvidence, Config config) {
        if (rawEvidence.isEmpty())
            return new Consolidation(List.of(), "", "", Decision.NO_READABLE_PLATE, false);

        // Do not count the same decoded frame twice if multiple stored timestamps reopen it.
        LinkedHashMap<String, Evidence> unique = new LinkedHashMap<>();
        for (Evidence e : rawEvidence) {
            String key = e.plateText() + "|" + e.source() + "|" + e.decodedTimestampUs();
            Evidence old = unique.get(key);
            if (old == null || e.plateConfidence() > old.plateConfidence()) unique.put(key, e);
        }

        Map<String, ArrayList<Evidence>> byPlate = new LinkedHashMap<>();
        for (Evidence e : unique.values()) byPlate.computeIfAbsent(e.plateText(), k -> new ArrayList<>()).add(e);
        ArrayList<PlateCandidate> out = new ArrayList<>(byPlate.size());
        for (Map.Entry<String, ArrayList<Evidence>> group : byPlate.entrySet()) {
            ArrayList<Evidence> ev = group.getValue();
            ev.sort(Comparator.comparingDouble(Evidence::plateConfidence).reversed()
                    .thenComparing(Comparator.comparingDouble(Evidence::vehicleRelativeRank).reversed())
                    .thenComparingInt(Evidence::vehicleRank));
            Set<String> tracks = new LinkedHashSet<>();
            Set<Path> sources = new LinkedHashSet<>();
            float maxPlate = 0f, sumPlate = 0f, bestRelative = 0f, bestCosine = -Float.MAX_VALUE;
            long firstTs = Long.MAX_VALUE, lastTs = Long.MIN_VALUE;
            for (Evidence e : ev) {
                tracks.add(e.cameraTrackKey());
                sources.add(e.source());
                maxPlate = Math.max(maxPlate, e.plateConfidence());
                sumPlate += e.plateConfidence();
                bestRelative = Math.max(bestRelative, e.vehicleRelativeRank());
                bestCosine = Math.max(bestCosine, e.vehicleCosineSimilarity());
                firstTs = Math.min(firstTs, e.decodedTimestampUs());
                lastTs = Math.max(lastTs, e.decodedTimestampUs());
            }
            ConsensusLevel level = consensusLevel(ev.size(), tracks.size(), maxPlate, config);
            out.add(new PlateCandidate(0, group.getKey(), ev.size(), tracks.size(), sources.size(), maxPlate,
                    sumPlate / ev.size(), bestRelative, bestCosine,
                    firstTs == Long.MAX_VALUE ? -1L : firstTs,
                    lastTs == Long.MIN_VALUE ? -1L : lastTs,
                    level, ev));
        }
        out.sort(Comparator.comparingInt((PlateCandidate c) -> consensusWeight(c.consensusLevel())).reversed()
                .thenComparing(Comparator.comparingInt(PlateCandidate::distinctTracks).reversed())
                .thenComparing(Comparator.comparingInt(PlateCandidate::observations).reversed())
                .thenComparing(Comparator.comparingInt(PlateCandidate::distinctSources).reversed())
                .thenComparing(Comparator.comparingDouble(PlateCandidate::maximumPlateConfidence).reversed())
                .thenComparing(Comparator.comparingDouble(PlateCandidate::meanPlateConfidence).reversed())
                .thenComparing(Comparator.comparingDouble(PlateCandidate::bestVehicleRelativeRank).reversed())
                .thenComparing(PlateCandidate::plateText));

        ArrayList<PlateCandidate> ranked = new ArrayList<>(out.size());
        for (int i = 0; i < out.size(); i++) {
            PlateCandidate c = out.get(i);
            ranked.add(new PlateCandidate(i + 1, c.plateText(), c.observations(), c.distinctTracks(),
                    c.distinctSources(), c.maximumPlateConfidence(), c.meanPlateConfidence(),
                    c.bestVehicleRelativeRank(), c.bestVehicleCosineSimilarity(),
                    c.firstEvidenceTimestampUs(), c.lastEvidenceTimestampUs(), c.consensusLevel(), c.evidence()));
        }
        List<PlateCandidate> candidates = List.copyOf(ranked);
        PlateCandidate top = candidates.get(0);
        PlateCandidate runner = candidates.size() > 1 ? candidates.get(1) : null;
        boolean conflict = runner != null && isMaterialConflict(top, runner, config);
        Decision decision;
        String selected = "";
        if (conflict) {
            decision = Decision.CONFLICTING_PLATE_READINGS;
        } else {
            switch (top.consensusLevel()) {
                case MULTI_TRACK -> { decision = Decision.CONFIRMED_MULTI_TRACK; selected = top.plateText(); }
                case MULTI_OBSERVATION -> { decision = Decision.CONSISTENT_MULTI_OBSERVATION; selected = top.plateText(); }
                case STRONG_SINGLE -> { decision = Decision.STRONG_SINGLE_OBSERVATION; selected = top.plateText(); }
                default -> decision = Decision.UNCONFIRMED_SINGLE_OBSERVATION;
            }
        }
        return new Consolidation(candidates, selected, runner == null ? "" : runner.plateText(), decision, conflict);
    }

    private static ConsensusLevel consensusLevel(int observations, int distinctTracks, float maxConfidence, Config config) {
        if (observations >= config.minConsensusObservations() && distinctTracks >= config.minConsensusTracks())
            return ConsensusLevel.MULTI_TRACK;
        if (observations >= config.minConsensusObservations()) return ConsensusLevel.MULTI_OBSERVATION;
        if (maxConfidence >= config.strongSinglePlateConfidence()) return ConsensusLevel.STRONG_SINGLE;
        return ConsensusLevel.SINGLE;
    }

    private static int consensusWeight(ConsensusLevel level) {
        return switch (level) {
            case MULTI_TRACK -> 4;
            case MULTI_OBSERVATION -> 3;
            case STRONG_SINGLE -> 2;
            case SINGLE -> 1;
        };
    }

    private static boolean isMaterialConflict(PlateCandidate top, PlateCandidate runner, Config config) {
        if (top.plateText().equals(runner.plateText())) return false;
        // Two independently repeated but contradictory plate readings are always a conflict.
        if (runner.observations() >= config.minConsensusObservations()) return true;
        // For single-observation candidates, only flag a conflict when support is comparable.
        if (top.observations() == 1 && runner.observations() == 1) {
            return Math.abs(top.maximumPlateConfidence() - runner.maximumPlateConfidence())
                    <= config.conflictConfidenceDelta();
        }
        return false;
    }

    public static float relativeRank(float similarity, float bestSimilarity, int rank) {
        if (rank == 1) return 1f;
        if (!Float.isFinite(similarity) || !Float.isFinite(bestSimilarity) || bestSimilarity <= 0f) return 0f;
        float v = similarity / bestSimilarity;
        return Math.max(0f, Math.min(1f, v));
    }


    private static boolean boolSystemProp(String name, boolean def) {
        String raw = System.getProperty(name);
        if (raw == null || raw.isBlank()) return def;
        return switch (raw.trim().toLowerCase(Locale.ROOT)) {
            case "true", "1", "yes", "on" -> true;
            case "false", "0", "no", "off" -> false;
            default -> def;
        };
    }

    private static double doubleSystemProp(String name, double def, double lo, double hi) {
        try {
            double v = Double.parseDouble(System.getProperty(name, Double.toString(def)).trim());
            return Double.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : def;
        } catch (Exception ex) {
            return def;
        }
    }
    private static BufferedImage copyCrop(BufferedImage source, int x, int y, int width, int height) {
        BufferedImage crop = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        java.awt.Graphics2D g = crop.createGraphics();
        try { g.drawImage(source, 0, 0, width, height, x, y, x + width, y + height, null); }
        finally { g.dispose(); }
        return crop;
    }

    private static int clamp(int v, int lo, int hi) {
        if (hi < lo) return lo;
        return Math.max(lo, Math.min(hi, v));
    }
}
