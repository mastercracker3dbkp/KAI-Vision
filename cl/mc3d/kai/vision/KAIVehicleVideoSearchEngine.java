package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIVideoFrameDecoder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.PriorityQueue;

/**
 * V6.32.0 Vehicle Probe -> timestamped video timeslot -> YOLOX -> Vehicle Re-ID -> tracking.
 *
 * <p>Tracking is geometry-based and independent from Probe similarity. Every analyzed bbox can
 * be associated to a stable trackId; Re-ID evidence is then aggregated per track. No identity
 * threshold is imposed yet: observations and tracks remain ranked candidates only.</p>
 */
public final class KAIVehicleVideoSearchEngine {

    public record Config(int decoderIntervalMs,
                         int maxDecodedFrames,
                         int maxStoredHits,
                         boolean trackingEnabled,
                         KAIVehicleTracker.Config trackerConfig,
                         int maxTrackBoxes) {
        public Config {
            decoderIntervalMs = Math.max(20, decoderIntervalMs);
            maxDecodedFrames = Math.max(0, maxDecodedFrames);
            maxStoredHits = Math.max(1, maxStoredHits);
            trackerConfig = trackerConfig == null ? KAIVehicleTracker.Config.defaults() : trackerConfig;
            maxTrackBoxes = Math.max(1, maxTrackBoxes);
        }

        /** V6.32.0 compatibility constructor. */
        public Config(int decoderIntervalMs, int maxDecodedFrames, int maxStoredHits) {
            this(decoderIntervalMs, maxDecodedFrames, maxStoredHits, true,
                    KAIVehicleTracker.Config.defaults(),
                    Math.max(1, Integer.getInteger("kai.vehicle.video.maxTrackBoxes", 1000)));
        }

        public static Config defaults() {
            return new Config(
                    Math.max(20, Integer.getInteger("kai.vehicle.video.decoderIntervalMs", 250)),
                    Math.max(0, Integer.getInteger("kai.vehicle.video.maxDecodedFrames", 0)),
                    Math.max(1, Integer.getInteger("kai.vehicle.video.maxStoredHits", 1000)),
                    Boolean.parseBoolean(System.getProperty("kai.vehicle.video.tracking", "true")),
                    KAIVehicleTracker.Config.defaults(),
                    Math.max(1, Integer.getInteger("kai.vehicle.video.maxTrackBoxes", 1000)));
        }
    }


    /**
     * Half-open source-video timeslot [startUs,endUs). endUs=-1 means until EOF.
     * Timestamps always refer to the original video timeline, not to a rebased clip.
     */
    public record TimeRange(long startUs, long endUs) {
        public TimeRange {
            startUs = Math.max(0L, startUs);
            if (endUs >= 0L && endUs <= startUs) {
                throw new IllegalArgumentException("timeslot end must be greater than start");
            }
        }

        public static TimeRange full() { return new TimeRange(0L, -1L); }
        public boolean hasStart() { return startUs > 0L; }
        public boolean hasEnd() { return endUs >= 0L; }
        public boolean isFull() { return startUs == 0L && endUs < 0L; }
        public long durationUs() { return endUs < 0L ? -1L : endUs - startUs; }
        public String startText() { return formatTimestamp(startUs); }
        public String endText() { return endUs < 0L ? "EOF" : formatTimestamp(endUs); }

        public TimeRange clampTo(long videoDurationUs) {
            if (videoDurationUs <= 0L) return this;
            if (startUs >= videoDurationUs) {
                throw new IllegalArgumentException("timeslot start " + formatTimestamp(startUs)
                        + " is outside video duration " + formatTimestamp(videoDurationUs));
            }
            long effectiveEnd = endUs < 0L ? videoDurationUs : Math.min(endUs, videoDurationUs);
            if (effectiveEnd <= startUs) {
                throw new IllegalArgumentException("timeslot does not intersect video");
            }
            return new TimeRange(startUs, effectiveEnd);
        }
    }

    /** Parse blank/full or HH:MM:SS.mmm / MM:SS.mmm / seconds. */
    public static TimeRange parseTimeRange(String fromText, String toText) {
        long from = fromText == null || fromText.isBlank() ? 0L : parseTimestampUs(fromText);
        long to = toText == null || toText.isBlank() ? -1L : parseTimestampUs(toText);
        return new TimeRange(from, to);
    }

    public record VideoHit(int rank,
                           long timestampUs,
                           long estimatedSourceFrame,
                           long decodedSequence,
                           long trackId,
                           KAIVehicleImageSearchEngine.Hit hit) {
        public VideoHit {
            Objects.requireNonNull(hit, "hit");
        }
        /** V6.32.0 compatibility constructor. */
        public VideoHit(int rank, long timestampUs, long estimatedSourceFrame, long decodedSequence,
                        KAIVehicleImageSearchEngine.Hit hit) {
            this(rank, timestampUs, estimatedSourceFrame, decodedSequence, -1L, hit);
        }
        public String timestampText() { return formatTimestamp(timestampUs); }
    }

    public record TimedBoundingBox(long timestampUs,
                                   long estimatedSourceFrame,
                                   long decodedSequence,
                                   KAIVehicleDetection detection,
                                   float cosineSimilarity,
                                   float cosineDistance) {
        public TimedBoundingBox {
            Objects.requireNonNull(detection, "detection");
        }
        public String timestampText() { return formatTimestamp(timestampUs); }
    }

    public record TrackSummary(int rank,
                               long trackId,
                               long firstSeenUs,
                               long lastSeenUs,
                               int observationCount,
                               int storedBoxes,
                               int truncatedBoxes,
                               float bestCosineSimilarity,
                               float bestCosineDistance,
                               long bestTimestampUs,
                               String bestClassName,
                               int bestClassId,
                               float bestDetectorConfidence,
                               List<TimedBoundingBox> boxes) {
        public TrackSummary {
            if (trackId <= 0) throw new IllegalArgumentException("trackId must be positive");
            bestClassName = bestClassName == null || bestClassName.isBlank() ? "unknown" : bestClassName;
            boxes = boxes == null ? List.of() : List.copyOf(boxes);
        }
        public String firstSeenText() { return formatTimestamp(firstSeenUs); }
        public String lastSeenText() { return formatTimestamp(lastSeenUs); }
        public String bestTimestampText() { return formatTimestamp(bestTimestampUs); }
    }

    public record VideoResult(Path source,
                              KAIVideoFrameDecoder.VideoInfo info,
                              KAIVideoFrameDecoder.DecodeStats decodeStats,
                              int analyzedFrames,
                              int framesWithVehicles,
                              int detectedVehicles,
                              int embeddedVehicles,
                              long candidateObservations,
                              int storedHits,
                              long truncatedHits,
                              float bestCosineSimilarity,
                              float bestCosineDistance,
                              long bestTimestampUs,
                              double detectorMs,
                              double reIdMs,
                              Config config,
                              TimeRange timeRange,
                              double elapsedMs,
                              int createdTracks,
                              int peakActiveTracks,
                              int uniqueTracks,
                              long trackBoxObservations,
                              long storedTrackBoxes,
                              long truncatedTrackBoxes,
                              List<VideoHit> hits,
                              List<TrackSummary> tracks) {
        public VideoResult {
            Objects.requireNonNull(source, "source");
            Objects.requireNonNull(info, "info");
            Objects.requireNonNull(decodeStats, "decodeStats");
            Objects.requireNonNull(config, "config");
            timeRange = timeRange == null ? TimeRange.full() : timeRange;
            hits = hits == null ? List.of() : List.copyOf(hits);
            tracks = tracks == null ? List.of() : List.copyOf(tracks);
        }
    }

    private record RawHit(long timestampUs,
                          long decodedSequence,
                          long trackId,
                          KAIVehicleImageSearchEngine.Hit hit) { }

    private static final class TrackAccumulator {
        final long trackId;
        long firstSeenUs = Long.MAX_VALUE;
        long lastSeenUs = Long.MIN_VALUE;
        int observations;
        int truncatedBoxes;
        float bestSimilarity = -Float.MAX_VALUE;
        float bestDistance = Float.POSITIVE_INFINITY;
        long bestTimestampUs = -1L;
        String bestClassName = "unknown";
        int bestClassId = -1;
        float bestDetectorConfidence = Float.NaN;
        final ArrayList<TimedBoundingBox> boxes = new ArrayList<>();

        TrackAccumulator(long trackId) { this.trackId = trackId; }

        void accept(long timestampUs,
                    long estimatedSourceFrame,
                    long decodedSequence,
                    KAIVehicleImageSearchEngine.Hit hit,
                    int maxTrackBoxes) {
            observations++;
            firstSeenUs = Math.min(firstSeenUs, timestampUs);
            lastSeenUs = Math.max(lastSeenUs, timestampUs);
            KAIVehicleDetection d = hit.detection();
            if (hit.cosineSimilarity() > bestSimilarity
                    || (hit.cosineSimilarity() == bestSimilarity && d.confidence() > bestDetectorConfidence)) {
                bestSimilarity = hit.cosineSimilarity();
                bestDistance = hit.cosineDistance();
                bestTimestampUs = timestampUs;
                bestClassName = d.className();
                bestClassId = d.classId();
                bestDetectorConfidence = d.confidence();
            }
            TimedBoundingBox box = new TimedBoundingBox(timestampUs, estimatedSourceFrame, decodedSequence,
                    d, hit.cosineSimilarity(), hit.cosineDistance());
            if (boxes.size() < maxTrackBoxes) {
                boxes.add(box);
            } else {
                // Preserve the very first observation and the most recent trajectory tail.
                int removeIndex = boxes.size() > 1 ? 1 : 0;
                boxes.remove(removeIndex);
                boxes.add(box);
                truncatedBoxes++;
            }
        }
    }

    private final KAIVehicleImageSearchEngine imageSearch;
    private final KAIVideoFrameDecoder decoder;

    public KAIVehicleVideoSearchEngine(KAIVehicleImageSearchEngine imageSearch, KAIVideoFrameDecoder decoder) {
        this.imageSearch = Objects.requireNonNull(imageSearch, "imageSearch");
        this.decoder = Objects.requireNonNull(decoder, "decoder");
    }

    public VideoResult search(KAIVehicleImageSearchEngine.Probe probe, Path source, Config config) throws Exception {
        return search(probe, source, config, TimeRange.full());
    }

    public VideoResult search(KAIVehicleImageSearchEngine.Probe probe, Path source, Config config,
                              TimeRange requestedRange) throws Exception {
        Objects.requireNonNull(probe, "probe");
        Objects.requireNonNull(source, "source");
        config = config == null ? Config.defaults() : config;
        requestedRange = requestedRange == null ? TimeRange.full() : requestedRange;
        final Config cfg = config;
        final long all0 = System.nanoTime();
        final KAIVideoFrameDecoder.VideoInfo info = decoder.probe(source);
        final TimeRange range = requestedRange.clampTo(info.durationUs());
        final KAIVehicleTracker tracker = cfg.trackingEnabled() ? new KAIVehicleTracker(cfg.trackerConfig()) : null;
        final Map<Long, TrackAccumulator> trackState = new LinkedHashMap<>();

        final PriorityQueue<RawHit> retained = new PriorityQueue<>(Math.min(cfg.maxStoredHits(), 1024), Comparator
                .comparingDouble((RawHit h) -> h.hit().cosineSimilarity())
                .thenComparingDouble(h -> h.hit().detection().confidence())
                .thenComparing(Comparator.comparingLong(RawHit::timestampUs).reversed()));
        final long[] candidateObservations = {0L};
        final int[] analyzedFrames = {0};
        final int[] framesWithVehicles = {0};
        final int[] detectedVehicles = {0};
        final int[] embeddedVehicles = {0};
        final double[] detectorMs = {0.0};
        final double[] reIdMs = {0.0};
        final int[] createdTracks = {0};
        final int[] peakActiveTracks = {0};

        KAIVideoFrameDecoder.DecodeStats stats = decoder.decode(
                source,
                new KAIVideoFrameDecoder.DecodeRequest(cfg.decoderIntervalMs() * 1000L, cfg.maxDecodedFrames(),
                        range.startUs(), range.endUs()),
                frame -> {
                    // Decoder backends should honor the range; this guard makes the
                    // engine correct even for custom/test decoders that do not.
                    if (frame.timestampUs() < range.startUs()) return true;
                    if (range.hasEnd() && frame.timestampUs() >= range.endUs()) return false;
                    analyzedFrames[0]++;
                    KAIVehicleImageSearchEngine.Result r = imageSearch.search(probe, frame.image());
                    detectorMs[0] += r.detectorResult().totalMs();
                    reIdMs[0] += r.reIdMs();
                    int detected = r.detectorResult().detections().size();
                    int n = r.hits().size();
                    detectedVehicles[0] += detected;
                    embeddedVehicles[0] += n;
                    if (detected > 0) framesWithVehicles[0]++;

                    IdentityHashMap<KAIVehicleDetection, KAIVehicleTracker.Observation> byDetection = new IdentityHashMap<>();
                    if (tracker != null) {
                        KAIVehicleTracker.Update update = tracker.update(frame.timestampUs(), r.detectorResult().detections());
                        createdTracks[0] += update.createdTracks();
                        peakActiveTracks[0] = Math.max(peakActiveTracks[0], update.activeTracks());
                        for (KAIVehicleTracker.Observation o : update.observations()) byDetection.put(o.detection(), o);
                    }

                    for (KAIVehicleImageSearchEngine.Hit h : r.hits()) {
                        candidateObservations[0]++;
                        KAIVehicleTracker.Observation observation = byDetection.get(h.detection());
                        long trackId = observation == null ? -1L : observation.trackId();
                        RawHit raw = new RawHit(frame.timestampUs(), frame.sequence(), trackId, h);
                        if (retained.size() < cfg.maxStoredHits()) {
                            retained.add(raw);
                        } else {
                            RawHit weakest = retained.peek();
                            Comparator<? super RawHit> cmp = retained.comparator();
                            if (weakest != null && cmp.compare(raw, weakest) > 0) {
                                retained.poll();
                                retained.add(raw);
                            }
                        }

                        if (trackId > 0) {
                            long estimatedFrame = estimateFrame(info, frame.timestampUs());
                            trackState.computeIfAbsent(trackId, TrackAccumulator::new)
                                    .accept(frame.timestampUs(), estimatedFrame, frame.sequence(), h, cfg.maxTrackBoxes());
                        }
                    }
                    return true;
                });

        ArrayList<RawHit> sorted = new ArrayList<>(retained);
        sorted.sort(Comparator
                .comparingDouble((RawHit h) -> h.hit().cosineSimilarity()).reversed()
                .thenComparing(Comparator.comparingDouble((RawHit h) -> h.hit().detection().confidence()).reversed())
                .thenComparingLong(RawHit::timestampUs)
                .thenComparingLong(RawHit::decodedSequence));

        ArrayList<VideoHit> ranked = new ArrayList<>(sorted.size());
        for (int i = 0; i < sorted.size(); i++) {
            RawHit h = sorted.get(i);
            ranked.add(new VideoHit(i + 1, h.timestampUs(), estimateFrame(info, h.timestampUs()),
                    h.decodedSequence(), h.trackId(), h.hit()));
        }

        ArrayList<TrackAccumulator> trackOrder = new ArrayList<>(trackState.values());
        trackOrder.sort(Comparator
                .comparingDouble((TrackAccumulator t) -> t.bestSimilarity).reversed()
                .thenComparingLong(t -> t.firstSeenUs)
                .thenComparingLong(t -> t.trackId));
        ArrayList<TrackSummary> trackSummaries = new ArrayList<>(trackOrder.size());
        long trackBoxObservations = 0L, storedTrackBoxes = 0L, truncatedTrackBoxes = 0L;
        for (int i = 0; i < trackOrder.size(); i++) {
            TrackAccumulator t = trackOrder.get(i);
            trackBoxObservations += t.observations;
            storedTrackBoxes += t.boxes.size();
            truncatedTrackBoxes += t.truncatedBoxes;
            trackSummaries.add(new TrackSummary(i + 1, t.trackId, t.firstSeenUs, t.lastSeenUs,
                    t.observations, t.boxes.size(), t.truncatedBoxes,
                    t.bestSimilarity, t.bestDistance, t.bestTimestampUs,
                    t.bestClassName, t.bestClassId, t.bestDetectorConfidence, t.boxes));
        }

        float bestSim = ranked.isEmpty() ? Float.NaN : ranked.get(0).hit().cosineSimilarity();
        float bestDistance = ranked.isEmpty() ? Float.NaN : ranked.get(0).hit().cosineDistance();
        long bestTimestamp = ranked.isEmpty() ? -1L : ranked.get(0).timestampUs();
        long truncated = Math.max(0L, candidateObservations[0] - ranked.size());

        return new VideoResult(
                source.toAbsolutePath().normalize(), info, stats,
                analyzedFrames[0], framesWithVehicles[0], detectedVehicles[0], embeddedVehicles[0],
                candidateObservations[0], ranked.size(), truncated,
                bestSim, bestDistance, bestTimestamp,
                detectorMs[0], reIdMs[0], cfg, range,
                (System.nanoTime() - all0) / 1e6,
                createdTracks[0], peakActiveTracks[0], trackSummaries.size(),
                trackBoxObservations, storedTrackBoxes, truncatedTrackBoxes,
                ranked, trackSummaries);
    }

    private static long estimateFrame(KAIVideoFrameDecoder.VideoInfo info, long timestampUs) {
        return info.averageFps() > 0.0
                ? Math.max(0L, Math.round((timestampUs / 1_000_000.0) * info.averageFps()))
                : -1L;
    }

    public static long parseTimestampUs(String text) {
        if (text == null || text.isBlank()) throw new IllegalArgumentException("timestamp required");
        String t = text.trim();
        try {
            String[] parts = t.split(":");
            double seconds;
            long hours = 0L;
            long minutes = 0L;
            if (parts.length == 1) {
                seconds = Double.parseDouble(parts[0]);
            } else if (parts.length == 2) {
                minutes = Long.parseLong(parts[0]);
                seconds = Double.parseDouble(parts[1]);
            } else if (parts.length == 3) {
                hours = Long.parseLong(parts[0]);
                minutes = Long.parseLong(parts[1]);
                seconds = Double.parseDouble(parts[2]);
            } else {
                throw new IllegalArgumentException("invalid timestamp: " + text);
            }
            if (hours < 0L || minutes < 0L || seconds < 0.0 || !Double.isFinite(seconds)) {
                throw new IllegalArgumentException("negative/invalid timestamp: " + text);
            }
            if (parts.length == 3 && minutes >= 60L) throw new IllegalArgumentException("minutes must be < 60: " + text);
            if (parts.length >= 2 && seconds >= 60.0) throw new IllegalArgumentException("seconds must be < 60: " + text);
            double total = hours * 3600.0 + minutes * 60.0 + seconds;
            if (total > Long.MAX_VALUE / 1_000_000.0) throw new IllegalArgumentException("timestamp too large: " + text);
            return Math.round(total * 1_000_000.0);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("invalid timestamp: " + text, e);
        }
    }

    public static String formatTimestamp(long timestampUs) {
        if (timestampUs < 0) return "-";
        long ms = timestampUs / 1000L;
        long hours = ms / 3_600_000L;
        ms %= 3_600_000L;
        long minutes = ms / 60_000L;
        ms %= 60_000L;
        long seconds = ms / 1000L;
        long millis = ms % 1000L;
        return String.format(java.util.Locale.ROOT, "%02d:%02d:%02d.%03d", hours, minutes, seconds, millis);
    }
}
