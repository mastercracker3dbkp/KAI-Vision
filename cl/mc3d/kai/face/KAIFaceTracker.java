package cl.mc3d.kai.face;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * V6.32.0 lightweight multi-object face tracker.
 *
 * <p>This tracker is deliberately appearance-neutral: it associates detector boxes across
 * analyzed frames using overlap, normalized center motion and scale consistency. Identity
 * evidence remains owned by SFace in {@link KAIFaceVideoSearchEngine}. This separation lets
 * the video pipeline skip redundant embeddings while still periodically revalidating tracks.</p>
 */
public final class KAIFaceTracker {

    public record Config(double minimumIou,
                         double maximumCenterDistance,
                         double maximumScaleRatio,
                         long maximumGapUs,
                         long revalidateIntervalUs,
                         double revalidateMinimumIou) {
        public Config {
            minimumIou = clamp(minimumIou, 0.0, 1.0);
            maximumCenterDistance = Math.max(0.05, maximumCenterDistance);
            maximumScaleRatio = Math.max(1.01, maximumScaleRatio);
            maximumGapUs = Math.max(1_000L, maximumGapUs);
            revalidateIntervalUs = Math.max(0L, revalidateIntervalUs);
            revalidateMinimumIou = clamp(revalidateMinimumIou, 0.0, 1.0);
        }

        public static Config defaults() {
            return new Config(
                    doubleProperty("kai.face.track.minIou", 0.10),
                    doubleProperty("kai.face.track.maxCenterDistance", 1.25),
                    doubleProperty("kai.face.track.maxScaleRatio", 2.50),
                    Math.max(100_000L, Long.getLong("kai.face.track.maxGapMs", 1500L) * 1000L),
                    Math.max(0L, Long.getLong("kai.face.track.revalidateMs", 750L) * 1000L),
                    doubleProperty("kai.face.track.revalidateMinIou", 0.45));
        }
    }

    public record Observation(long trackId,
                              KAIFaceDetection face,
                              boolean newTrack,
                              boolean requiresRevalidation,
                              long firstSeenUs,
                              long lastSeenUs,
                              long lastValidatedUs) {
        public Observation {
            if (trackId <= 0) throw new IllegalArgumentException("trackId must be positive");
            if (face == null) throw new IllegalArgumentException("face required");
        }
    }

    public record Update(List<Observation> observations,
                         List<Long> expiredTrackIds,
                         int activeTracks,
                         int createdTracks,
                         int reusedTracks,
                         int revalidationRequests) {
        public Update {
            observations = List.copyOf(observations);
            expiredTrackIds = List.copyOf(expiredTrackIds);
        }
    }

    private static final class Track {
        final long id;
        final long firstSeenUs;
        KAIFaceDetection lastFace;
        long lastSeenUs;
        long lastValidatedUs = Long.MIN_VALUE;
        KAIFaceDetection validatedFace;

        Track(long id, long timestampUs, KAIFaceDetection face) {
            this.id = id;
            this.firstSeenUs = timestampUs;
            this.lastSeenUs = timestampUs;
            this.lastFace = face;
        }
    }

    private record Candidate(long trackId, int detectionIndex, double cost) { }

    private final Config config;
    private final Map<Long, Track> tracks = new HashMap<>();
    private long nextTrackId = 1L;

    public KAIFaceTracker() { this(Config.defaults()); }

    public KAIFaceTracker(Config config) {
        if (config == null) throw new IllegalArgumentException("tracker config required");
        this.config = config;
    }

    public Config config() { return config; }

    public int activeTrackCount() { return tracks.size(); }

    public Update update(long timestampUs, List<KAIFaceDetection> detections) {
        if (detections == null) throw new IllegalArgumentException("detections required");

        List<Long> expired = expire(timestampUs);
        List<Candidate> candidates = new ArrayList<>();
        for (Track track : tracks.values()) {
            for (int i = 0; i < detections.size(); i++) {
                KAIFaceDetection detection = detections.get(i);
                double iou = iou(track.lastFace, detection);
                double center = normalizedCenterDistance(track.lastFace, detection);
                double scale = scaleRatio(track.lastFace, detection);
                if (scale > config.maximumScaleRatio()) continue;
                if (iou < config.minimumIou() && center > config.maximumCenterDistance()) continue;
                double scalePenalty = Math.abs(Math.log(Math.max(1e-9, area(detection) / area(track.lastFace))));
                double cost = (1.0 - iou) * 0.65 + Math.min(center, 3.0) * 0.25 + Math.min(scalePenalty, 3.0) * 0.10;
                candidates.add(new Candidate(track.id, i, cost));
            }
        }
        candidates.sort(Comparator.comparingDouble(Candidate::cost)
                .thenComparingLong(Candidate::trackId)
                .thenComparingInt(Candidate::detectionIndex));

        Map<Integer, Long> assignedDetection = new HashMap<>();
        Set<Long> assignedTracks = new HashSet<>();
        for (Candidate candidate : candidates) {
            if (assignedTracks.contains(candidate.trackId()) || assignedDetection.containsKey(candidate.detectionIndex())) continue;
            assignedTracks.add(candidate.trackId());
            assignedDetection.put(candidate.detectionIndex(), candidate.trackId());
        }

        int created = 0;
        int reused = 0;
        int revalidate = 0;
        List<Observation> observations = new ArrayList<>(detections.size());
        for (int i = 0; i < detections.size(); i++) {
            KAIFaceDetection face = detections.get(i);
            Long existingId = assignedDetection.get(i);
            final Track track;
            final boolean isNew;
            if (existingId == null) {
                long id = nextTrackId++;
                track = new Track(id, timestampUs, face);
                tracks.put(id, track);
                created++;
                isNew = true;
            } else {
                track = tracks.get(existingId);
                track.lastFace = face;
                track.lastSeenUs = timestampUs;
                reused++;
                isNew = false;
            }
            boolean needs = needsRevalidation(track, timestampUs, face, isNew);
            if (needs) revalidate++;
            observations.add(new Observation(track.id, face, isNew, needs,
                    track.firstSeenUs, track.lastSeenUs, track.lastValidatedUs));
        }
        observations.sort(Comparator.comparingLong(Observation::trackId));
        return new Update(observations, expired, tracks.size(), created, reused, revalidate);
    }

    /** Marks one track as having fresh biometric evidence at this timestamp. */
    public void markValidated(long trackId, long timestampUs, KAIFaceDetection face) {
        Track track = tracks.get(trackId);
        if (track == null) return;
        track.lastValidatedUs = timestampUs;
        track.validatedFace = face == null ? track.lastFace : face;
    }

    public void clear() {
        tracks.clear();
        nextTrackId = 1L;
    }

    private boolean needsRevalidation(Track track, long timestampUs, KAIFaceDetection current, boolean isNew) {
        if (isNew || track.lastValidatedUs == Long.MIN_VALUE || track.validatedFace == null) return true;
        if (config.revalidateIntervalUs() == 0L || timestampUs - track.lastValidatedUs >= config.revalidateIntervalUs()) return true;
        double overlap = iou(track.validatedFace, current);
        double center = normalizedCenterDistance(track.validatedFace, current);
        double scale = scaleRatio(track.validatedFace, current);
        return overlap < config.revalidateMinimumIou()
                || center > config.maximumCenterDistance() * 0.75
                || scale > Math.sqrt(config.maximumScaleRatio());
    }

    private List<Long> expire(long timestampUs) {
        List<Long> expired = new ArrayList<>();
        for (Track track : new ArrayList<>(tracks.values())) {
            if (timestampUs - track.lastSeenUs > config.maximumGapUs()) {
                tracks.remove(track.id);
                expired.add(track.id);
            }
        }
        expired.sort(Long::compareTo);
        return expired;
    }

    static double iou(KAIFaceDetection a, KAIFaceDetection b) {
        double x1 = Math.max(a.x(), b.x());
        double y1 = Math.max(a.y(), b.y());
        double x2 = Math.min(a.x() + a.width(), b.x() + b.width());
        double y2 = Math.min(a.y() + a.height(), b.y() + b.height());
        double iw = Math.max(0.0, x2 - x1);
        double ih = Math.max(0.0, y2 - y1);
        double inter = iw * ih;
        if (inter <= 0.0) return 0.0;
        double union = area(a) + area(b) - inter;
        return union <= 0.0 ? 0.0 : inter / union;
    }

    static double normalizedCenterDistance(KAIFaceDetection a, KAIFaceDetection b) {
        double dx = a.centerX() - b.centerX();
        double dy = a.centerY() - b.centerY();
        double distance = Math.hypot(dx, dy);
        double scale = Math.max(1.0, 0.5 * (Math.hypot(a.width(), a.height()) + Math.hypot(b.width(), b.height())));
        return distance / scale;
    }

    static double scaleRatio(KAIFaceDetection a, KAIFaceDetection b) {
        double aa = area(a), bb = area(b);
        if (aa <= 0.0 || bb <= 0.0) return Double.POSITIVE_INFINITY;
        return Math.max(aa, bb) / Math.min(aa, bb);
    }

    private static double area(KAIFaceDetection d) { return (double) d.width() * d.height(); }

    private static double clamp(double v, double lo, double hi) { return Math.max(lo, Math.min(hi, v)); }

    private static double doubleProperty(String key, double fallback) {
        String raw = System.getProperty(key);
        if (raw == null || raw.isBlank()) return fallback;
        try { return Double.parseDouble(raw.trim()); }
        catch (NumberFormatException ignored) { return fallback; }
    }
}
