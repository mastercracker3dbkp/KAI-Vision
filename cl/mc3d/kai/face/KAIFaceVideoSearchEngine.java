package cl.mc3d.kai.face;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * V6.32.0 one-or-more-reference video face search with timestamp-preserving decode,
 * adaptive frame sampling and stable multi-object face tracking.
 *
 * <p>The detector still runs on every analyzed frame. SFace is only invoked for
 * new, drifted or periodically revalidated tracks; cached biometric evidence is
 * reused between validations and is always tagged as reused evidence.</p>
 */
public final class KAIFaceVideoSearchEngine {

    public record Config(int decoderIntervalMs,
                         int idleAnalysisIntervalMs,
                         int activeAnalysisIntervalMs,
                         int activeHoldMs,
                         int maxDecodedFrames,
                         int maxStoredHits,
                         boolean trackingEnabled,
                         KAIFaceTracker.Config trackerConfig,
                         KAIFaceTemporalFusion.Config fusionConfig) {
        public Config {
            decoderIntervalMs = Math.max(20, decoderIntervalMs);
            activeAnalysisIntervalMs = Math.max(decoderIntervalMs, activeAnalysisIntervalMs);
            idleAnalysisIntervalMs = Math.max(activeAnalysisIntervalMs, idleAnalysisIntervalMs);
            activeHoldMs = Math.max(0, activeHoldMs);
            maxDecodedFrames = Math.max(0, maxDecodedFrames);
            maxStoredHits = Math.max(0, maxStoredHits);
            trackerConfig = trackerConfig == null ? KAIFaceTracker.Config.defaults() : trackerConfig;
            fusionConfig = fusionConfig == null ? KAIFaceTemporalFusion.Config.defaults() : fusionConfig;
        }

        /** V6.32.0/V6.32.0 compatibility helper for the pre-fusion config. */
        public Config(int decoderIntervalMs,
                      int idleAnalysisIntervalMs,
                      int activeAnalysisIntervalMs,
                      int activeHoldMs,
                      int maxDecodedFrames,
                      int maxStoredHits,
                      boolean trackingEnabled,
                      KAIFaceTracker.Config trackerConfig) {
            this(decoderIntervalMs, idleAnalysisIntervalMs, activeAnalysisIntervalMs, activeHoldMs,
                    maxDecodedFrames, maxStoredHits, trackingEnabled, trackerConfig, KAIFaceTemporalFusion.Config.defaults());
        }

        /** V6.32.0 source/binary compatibility helper for callers using the old six-value config. */
        public Config(int decoderIntervalMs,
                      int idleAnalysisIntervalMs,
                      int activeAnalysisIntervalMs,
                      int activeHoldMs,
                      int maxDecodedFrames,
                      int maxStoredHits) {
            this(decoderIntervalMs, idleAnalysisIntervalMs, activeAnalysisIntervalMs, activeHoldMs,
                    maxDecodedFrames, maxStoredHits, true, KAIFaceTracker.Config.defaults(), KAIFaceTemporalFusion.Config.defaults());
        }

        public static Config defaults() {
            int decoder = Math.max(20, Integer.getInteger("kai.face.video.decoderIntervalMs", 100));
            int active = Math.max(decoder, Integer.getInteger("kai.face.video.activeIntervalMs", 100));
            int idle = Math.max(active, Integer.getInteger("kai.face.video.idleIntervalMs", 500));
            int hold = Math.max(0, Integer.getInteger("kai.face.video.activeHoldMs", 2000));
            int maxFrames = Math.max(0, Integer.getInteger("kai.face.video.maxDecodedFrames", 0));
            int maxHits = Math.max(0, Integer.getInteger("kai.face.video.maxStoredHits", 1000));
            boolean tracking = Boolean.parseBoolean(System.getProperty("kai.face.video.tracking", "true"));
            return new Config(decoder, idle, active, hold, maxFrames, maxHits, tracking, KAIFaceTracker.Config.defaults(), KAIFaceTemporalFusion.Config.defaults());
        }
    }

    public record VideoHit(long timestampUs,
                           long evidenceTimestampUs,
                           long decodedSequence,
                           long trackId,
                           boolean reusedEvidence,
                           boolean currentFrameQualityAccepted,
                           String currentFrameQualityReasons,
                           KAIFaceSearchEngine.Hit hit) {
        public VideoHit {
            if (hit == null) throw new IllegalArgumentException("hit required");
            currentFrameQualityReasons = currentFrameQualityReasons == null || currentFrameQualityReasons.isBlank()
                    ? "OK" : currentFrameQualityReasons;
        }

        /** V6.32.0 compatibility constructor. */
        public VideoHit(long timestampUs, long evidenceTimestampUs, long decodedSequence, long trackId,
                        boolean reusedEvidence, KAIFaceSearchEngine.Hit hit) {
            this(timestampUs, evidenceTimestampUs, decodedSequence, trackId, reusedEvidence, true, "OK", hit);
        }

        /** V6.32.0 compatibility constructor. */
        public VideoHit(long timestampUs, long decodedSequence, KAIFaceSearchEngine.Hit hit) {
            this(timestampUs, timestampUs, decodedSequence, -1L, false, true, "OK", hit);
        }

        public String timestampText() { return formatTimestamp(timestampUs); }
        public String evidenceTimestampText() { return formatTimestamp(evidenceTimestampUs); }
    }

    public record VideoResult(Path source,
                              KAIVideoFrameDecoder.VideoInfo info,
                              KAIVideoFrameDecoder.DecodeStats decodeStats,
                              int analyzedFrames,
                              int skippedByAdaptiveSampler,
                              int framesWithMatches,
                              int matchedFaces,
                              int storedHits,
                              int truncatedHits,
                              double bestCosineDistance,
                              long bestTimestampUs,
                              Config config,
                              double elapsedMs,
                              int detectedFaces,
                              int embeddedFaces,
                              int reusedTrackObservations,
                              int createdTracks,
                              int peakActiveTracks,
                              int uniqueMatchedTracks,
                              int trackValidations,
                              int qualityRejectedObservations,
                              int qualityBlockedRevalidations,
                              Map<String,Integer> qualityRejections,
                              List<VideoHit> hits,
                              List<KAIFaceTemporalFusion.Sighting> sightings) {
        public VideoResult {
            hits = List.copyOf(hits);
            qualityRejections = qualityRejections == null ? Map.of() : Map.copyOf(qualityRejections);
            sightings = sightings == null ? List.of() : List.copyOf(sightings);
        }

        public int sightingCount() { return sightings.size(); }
    }

    private record TrackEvidence(KAIFaceSearchEngine.Hit hit, long timestampUs) { }

    private static final class State {
        long nextAnalyzeUs = Long.MIN_VALUE;
        long activeUntilUs = Long.MIN_VALUE;
        int analyzed;
        int skipped;
        int framesWithMatches;
        int matchedFaces;
        int totalHits;
        int detectedFaces;
        int embeddedFaces;
        int reusedTrackObservations;
        int createdTracks;
        int peakActiveTracks;
        int trackValidations;
        int qualityRejectedObservations;
        int qualityBlockedRevalidations;
        final Map<String,Integer> qualityRejections = new HashMap<>();
        double bestDistance = Double.POSITIVE_INFINITY;
        long bestTimestampUs = -1L;
        final Set<Long> uniqueMatchedTracks = new HashSet<>();
        final List<VideoHit> hits = new ArrayList<>();
        final Map<Long, TrackEvidence> evidence = new HashMap<>();
        final KAIFaceTemporalFusion.Accumulator fusion;

        State(Config config) {
            this.fusion = new KAIFaceTemporalFusion.Accumulator(config.fusionConfig());
        }
    }

    private final KAIFaceSearchEngine searchEngine;
    private final KAIVideoFrameDecoder decoder;

    public KAIFaceVideoSearchEngine(KAIFaceSearchEngine searchEngine, KAIVideoFrameDecoder decoder) {
        if (searchEngine == null) throw new IllegalArgumentException("face search engine required");
        if (decoder == null) throw new IllegalArgumentException("video decoder required");
        this.searchEngine = searchEngine;
        this.decoder = decoder;
    }

    public VideoResult search(KAIFaceSearchEngine.Probe probe, Path video) throws Exception {
        return search(KAIFaceProbeGallery.singleton(probe), video, Config.defaults());
    }

    public VideoResult search(KAIFaceProbeGallery gallery, Path video) throws Exception {
        return search(gallery, video, Config.defaults());
    }

    public VideoResult search(KAIFaceSearchEngine.Probe probe, Path video, Config config) throws Exception {
        return search(KAIFaceProbeGallery.singleton(probe), video, config);
    }

    public VideoResult search(KAIFaceProbeGallery gallery, Path video, Config config) throws Exception {
        if (gallery == null) throw new IllegalArgumentException("gallery required");
        if (video == null) throw new IllegalArgumentException("video required");
        if (config == null) config = Config.defaults();
        final Config cfg = config;
        final State s = new State(cfg);
        final KAIFaceTracker tracker = cfg.trackingEnabled() ? new KAIFaceTracker(cfg.trackerConfig()) : null;
        long begin = System.nanoTime();

        KAIVideoFrameDecoder.DecodeStats decode = decoder.decode(video,
                new KAIVideoFrameDecoder.DecodeRequest(cfg.decoderIntervalMs() * 1000L, cfg.maxDecodedFrames()),
                frame -> {
                    long ts = frame.timestampUs();
                    if (s.nextAnalyzeUs != Long.MIN_VALUE && ts < s.nextAnalyzeUs) {
                        s.skipped++;
                        return true;
                    }
                    s.analyzed++;

                    boolean matchedFrame;
                    if (tracker == null) {
                        KAIFaceSearchEngine.SearchResult result = searchEngine.searchFrame(gallery, frame.image());
                        s.detectedFaces += result.detectedFaces();
                        s.embeddedFaces += result.embeddedFaces();
                        s.qualityRejectedObservations += result.qualityRejectedFaces();
                        s.qualityBlockedRevalidations += result.qualityRejectedFaces();
                        mergeReasons(s.qualityRejections, result.qualityRejections());
                        matchedFrame = result.matchedFaces() > 0;
                        if (matchedFrame) {
                            s.framesWithMatches++;
                            s.matchedFaces += result.matchedFaces();
                            s.activeUntilUs = Math.max(s.activeUntilUs, ts + cfg.activeHoldMs() * 1000L);
                        }
                        for (KAIFaceSearchEngine.Hit hit : result.hits()) {
                            if (!hit.matched()) continue;
                            storeHit(s, cfg, new VideoHit(ts, ts, frame.sequence(), -1L, false, hit));
                        }
                    } else {
                        matchedFrame = processTrackedFrame(gallery, cfg, s, tracker, frame);
                    }

                    boolean active = matchedFrame || ts <= s.activeUntilUs;
                    int intervalMs = active ? cfg.activeAnalysisIntervalMs() : cfg.idleAnalysisIntervalMs();
                    s.nextAnalyzeUs = ts + intervalMs * 1000L;
                    return true;
                });

        s.hits.sort(Comparator.comparingLong(VideoHit::timestampUs)
                .thenComparingLong(VideoHit::trackId)
                .thenComparingDouble(h -> h.hit().cosineDistance()));
        List<KAIFaceTemporalFusion.Sighting> sightings = s.fusion.snapshot();
        int truncated = Math.max(0, s.totalHits - s.hits.size());
        double elapsedMs = (System.nanoTime() - begin) / 1e6;
        double best = Double.isInfinite(s.bestDistance) ? Double.NaN : s.bestDistance;
        String trackerText = tracker == null ? "OFF" : "ON";
        System.out.printf(Locale.ROOT,
                "[KAI-FACE-VIDEO] source=%s backend=%s decoded=%d analyzed=%d adaptiveSkipped=%d framesWithMatches=%d matchedFaces=%d storedHits=%d truncatedHits=%d detectedFaces=%d embeddedFaces=%d reusedTrackObservations=%d createdTracks=%d peakActiveTracks=%d uniqueMatchedTracks=%d trackValidations=%d qualityRejectedObservations=%d qualityBlockedRevalidations=%d qualityReasons=%s sightings=%d fusionMaxGapMs=%d tracking=%s references=%d bestDistance=%s bestTimestamp=%s decoderIntervalMs=%d idleIntervalMs=%d activeIntervalMs=%d activeHoldMs=%d elapsed.ms=%.3f version=V6.32.0%n",
                video.toAbsolutePath().normalize(), decoder.backendId(), decode.emittedFrames(), s.analyzed, s.skipped,
                s.framesWithMatches, s.matchedFaces, s.hits.size(), truncated, s.detectedFaces, s.embeddedFaces,
                s.reusedTrackObservations, s.createdTracks, s.peakActiveTracks, s.uniqueMatchedTracks.size(),
                s.trackValidations, s.qualityRejectedObservations, s.qualityBlockedRevalidations, s.qualityRejections, sightings.size(), cfg.fusionConfig().maximumObservationGapUs()/1000L, trackerText, gallery.size(),
                Double.isNaN(best) ? "NaN" : String.format(Locale.ROOT, "%.9f", best),
                s.bestTimestampUs < 0 ? "-" : formatTimestamp(s.bestTimestampUs),
                cfg.decoderIntervalMs(), cfg.idleAnalysisIntervalMs(), cfg.activeAnalysisIntervalMs(), cfg.activeHoldMs(), elapsedMs);
        return new VideoResult(video.toAbsolutePath().normalize(), decode.info(), decode, s.analyzed, s.skipped,
                s.framesWithMatches, s.matchedFaces, s.hits.size(), truncated, best, s.bestTimestampUs,
                cfg, elapsedMs, s.detectedFaces, s.embeddedFaces, s.reusedTrackObservations, s.createdTracks,
                s.peakActiveTracks, s.uniqueMatchedTracks.size(), s.trackValidations, s.qualityRejectedObservations,
                s.qualityBlockedRevalidations, s.qualityRejections, s.hits, sightings);
    }

    private boolean processTrackedFrame(KAIFaceProbeGallery gallery,
                                        Config cfg,
                                        State s,
                                        KAIFaceTracker tracker,
                                        KAIVideoFrameDecoder.Frame frame) {
        long ts = frame.timestampUs();
        KAIFaceSearchEngine.DetectionFrame detection = searchEngine.detectFrame(frame.image());
        s.detectedFaces += detection.faces().size();
        KAIFaceTracker.Update update = tracker.update(ts, detection.faces());
        s.createdTracks += update.createdTracks();
        s.peakActiveTracks = Math.max(s.peakActiveTracks, update.activeTracks());
        for (Long expired : update.expiredTrackIds()) s.evidence.remove(expired);

        List<KAIFaceDetection> verifyFaces = new ArrayList<>();
        IdentityHashMap<KAIFaceDetection, KAIFaceTracker.Observation> byFace = new IdentityHashMap<>();
        IdentityHashMap<KAIFaceDetection, KAIFaceQualityGate.Assessment> qualityByFace = new IdentityHashMap<>();
        for (KAIFaceTracker.Observation observation : update.observations()) {
            byFace.put(observation.face(), observation);
            KAIFaceQualityGate.Assessment quality = searchEngine.assessQuality(frame.image(), observation.face());
            qualityByFace.put(observation.face(), quality);
            if (!quality.accepted()) {
                s.qualityRejectedObservations++;
                addReasons(s.qualityRejections, quality);
                if (observation.requiresRevalidation()) s.qualityBlockedRevalidations++;
            }
            if (observation.requiresRevalidation() && quality.accepted()) verifyFaces.add(observation.face());
        }

        Set<Long> validatedThisFrame = new HashSet<>();
        if (!verifyFaces.isEmpty()) {
            KAIFaceSearchEngine.SearchResult validation = searchEngine.searchDetectedFaces(gallery, frame.image(), detection, verifyFaces);
            s.embeddedFaces += validation.embeddedFaces();
            s.trackValidations += validation.embeddedFaces();
            if (validation.qualityRejectedFaces() > 0) {
                s.qualityRejectedObservations += validation.qualityRejectedFaces();
                s.qualityBlockedRevalidations += validation.qualityRejectedFaces();
                mergeReasons(s.qualityRejections, validation.qualityRejections());
            }
            for (KAIFaceSearchEngine.Hit hit : validation.hits()) {
                KAIFaceTracker.Observation observation = byFace.get(hit.face());
                if (observation == null) continue;
                tracker.markValidated(observation.trackId(), ts, observation.face());
                s.evidence.put(observation.trackId(), new TrackEvidence(hit, ts));
                validatedThisFrame.add(observation.trackId());
            }
        }

        boolean matchedFrame = false;
        int matchesInFrame = 0;
        for (KAIFaceTracker.Observation observation : update.observations()) {
            TrackEvidence evidence = s.evidence.get(observation.trackId());
            if (evidence == null) continue;
            boolean reused = !validatedThisFrame.contains(observation.trackId());
            if (reused) s.reusedTrackObservations++;
            KAIFaceSearchEngine.Hit current = transplantEvidence(evidence.hit(), observation.face(), reused);
            if (!current.matched()) continue;
            matchedFrame = true;
            matchesInFrame++;
            s.uniqueMatchedTracks.add(observation.trackId());
            KAIFaceQualityGate.Assessment currentQuality = qualityByFace.get(observation.face());
            boolean qualityAccepted = currentQuality == null || currentQuality.accepted();
            String qualityReasons = currentQuality == null ? "UNKNOWN" : currentQuality.reasonText();
            storeHit(s, cfg, new VideoHit(ts, evidence.timestampUs(), frame.sequence(), observation.trackId(), reused,
                    qualityAccepted, qualityReasons, current));
        }
        if (matchedFrame) {
            s.framesWithMatches++;
            s.matchedFaces += matchesInFrame;
            s.activeUntilUs = Math.max(s.activeUntilUs, ts + cfg.activeHoldMs() * 1000L);
        }
        return matchedFrame;
    }

    private static void addReasons(Map<String,Integer> target, KAIFaceQualityGate.Assessment assessment) {
        for (KAIFaceQualityGate.Reason reason : assessment.reasons()) target.merge(reason.name(), 1, Integer::sum);
    }

    private static void mergeReasons(Map<String,Integer> target, Map<String,Integer> source) {
        if (source == null) return;
        source.forEach((key, value) -> target.merge(key, value == null ? 0 : value, Integer::sum));
    }

    private static KAIFaceSearchEngine.Hit transplantEvidence(KAIFaceSearchEngine.Hit source,
                                                               KAIFaceDetection currentFace,
                                                               boolean reused) {
        return new KAIFaceSearchEngine.Hit(source.rank(), currentFace, source.preprocessMode(), source.eyeAligned(),
                source.cosineSimilarity(), source.cosineDistance(), source.threshold(), source.matched(),
                reused ? 0.0 : source.embeddingMs(), source.bestReferenceIndex(), source.referenceCount());
    }

    private static void storeHit(State s, Config cfg, VideoHit hit) {
        s.totalHits++;
        s.fusion.accept(hit);
        if (hit.hit().cosineDistance() < s.bestDistance) {
            s.bestDistance = hit.hit().cosineDistance();
            s.bestTimestampUs = hit.evidenceTimestampUs();
        }
        if (cfg.maxStoredHits() == 0 || s.hits.size() < cfg.maxStoredHits()) s.hits.add(hit);
    }

    public static String formatTimestamp(long timestampUs) {
        boolean negative = timestampUs < 0;
        long ms = Math.abs(timestampUs / 1000L);
        long hours = ms / 3_600_000L; ms %= 3_600_000L;
        long minutes = ms / 60_000L; ms %= 60_000L;
        long seconds = ms / 1000L; ms %= 1000L;
        return (negative ? "-" : "") + String.format(Locale.ROOT, "%02d:%02d:%02d.%03d", hours, minutes, seconds, ms);
    }
}
