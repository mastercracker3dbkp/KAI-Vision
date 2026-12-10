package cl.mc3d.kai.vision;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * V6.32.0 lightweight geometry-based multi-vehicle tracker.
 *
 * <p>Association is deliberately independent from the Probe/Re-ID score: tracks are formed
 * from bounding-box continuity (IoU, normalized center motion and scale consistency). Re-ID
 * remains independent evidence attached by {@link KAIVehicleVideoSearchEngine}.</p>
 */
public final class KAIVehicleTracker {

    public record Config(double minimumIou,
                         double maximumCenterDistance,
                         double maximumScaleRatio,
                         double classMismatchPenalty,
                         long maximumGapUs) {
        public Config {
            minimumIou = clamp(minimumIou, 0.0, 1.0);
            maximumCenterDistance = Math.max(0.05, maximumCenterDistance);
            maximumScaleRatio = Math.max(1.01, maximumScaleRatio);
            classMismatchPenalty = Math.max(0.0, classMismatchPenalty);
            maximumGapUs = Math.max(1_000L, maximumGapUs);
        }

        public static Config defaults() {
            return new Config(
                    doubleProperty("kai.vehicle.track.minIou", 0.05),
                    doubleProperty("kai.vehicle.track.maxCenterDistance", 1.75),
                    doubleProperty("kai.vehicle.track.maxScaleRatio", 3.00),
                    doubleProperty("kai.vehicle.track.classMismatchPenalty", 0.15),
                    Math.max(100_000L, Long.getLong("kai.vehicle.track.maxGapMs", 1500L) * 1000L));
        }
    }

    public record Observation(long trackId,
                              KAIVehicleDetection detection,
                              boolean newTrack,
                              long firstSeenUs,
                              long lastSeenUs) {
        public Observation {
            if (trackId <= 0) throw new IllegalArgumentException("trackId must be positive");
            if (detection == null) throw new IllegalArgumentException("detection required");
        }
    }

    public record Update(List<Observation> observations,
                         List<Long> expiredTrackIds,
                         int activeTracks,
                         int createdTracks,
                         int reusedTracks) {
        public Update {
            observations = observations == null ? List.of() : List.copyOf(observations);
            expiredTrackIds = expiredTrackIds == null ? List.of() : List.copyOf(expiredTrackIds);
        }
    }

    private static final class Track {
        final long id;
        final long firstSeenUs;
        KAIVehicleDetection lastDetection;
        long lastSeenUs;

        Track(long id, long timestampUs, KAIVehicleDetection detection) {
            this.id = id;
            this.firstSeenUs = timestampUs;
            this.lastSeenUs = timestampUs;
            this.lastDetection = detection;
        }
    }

    private record Candidate(long trackId, int detectionIndex, double cost) { }

    private final Config config;
    private final Map<Long, Track> tracks = new HashMap<>();
    private long nextTrackId = 1L;

    public KAIVehicleTracker() { this(Config.defaults()); }

    public KAIVehicleTracker(Config config) {
        if (config == null) throw new IllegalArgumentException("tracker config required");
        this.config = config;
    }

    public Config config() { return config; }
    public int activeTrackCount() { return tracks.size(); }

    public Update update(long timestampUs, List<KAIVehicleDetection> detections) {
        if (detections == null) throw new IllegalArgumentException("detections required");
        List<Long> expired = expire(timestampUs);

        List<Candidate> candidates = new ArrayList<>();
        for (Track track : tracks.values()) {
            for (int i = 0; i < detections.size(); i++) {
                KAIVehicleDetection d = detections.get(i);
                double iou = iou(track.lastDetection, d);
                double center = normalizedCenterDistance(track.lastDetection, d);
                double scale = scaleRatio(track.lastDetection, d);
                if (scale > config.maximumScaleRatio()) continue;
                if (iou < config.minimumIou() && center > config.maximumCenterDistance()) continue;
                double scalePenalty = Math.abs(Math.log(Math.max(1e-9, area(d) / area(track.lastDetection))));
                double classPenalty = track.lastDetection.classId() == d.classId() ? 0.0 : config.classMismatchPenalty();
                double cost = (1.0 - iou) * 0.60
                        + Math.min(center, 4.0) * 0.25
                        + Math.min(scalePenalty, 4.0) * 0.10
                        + classPenalty;
                candidates.add(new Candidate(track.id, i, cost));
            }
        }
        candidates.sort(Comparator.comparingDouble(Candidate::cost)
                .thenComparingLong(Candidate::trackId)
                .thenComparingInt(Candidate::detectionIndex));

        Map<Integer, Long> assignedDetection = new HashMap<>();
        Set<Long> assignedTracks = new HashSet<>();
        for (Candidate c : candidates) {
            if (assignedTracks.contains(c.trackId()) || assignedDetection.containsKey(c.detectionIndex())) continue;
            assignedTracks.add(c.trackId());
            assignedDetection.put(c.detectionIndex(), c.trackId());
        }

        int created = 0;
        int reused = 0;
        List<Observation> observations = new ArrayList<>(detections.size());
        for (int i = 0; i < detections.size(); i++) {
            KAIVehicleDetection d = detections.get(i);
            Long existing = assignedDetection.get(i);
            Track track;
            boolean isNew;
            if (existing == null) {
                long id = nextTrackId++;
                track = new Track(id, timestampUs, d);
                tracks.put(id, track);
                created++;
                isNew = true;
            } else {
                track = tracks.get(existing);
                track.lastDetection = d;
                track.lastSeenUs = timestampUs;
                reused++;
                isNew = false;
            }
            observations.add(new Observation(track.id, d, isNew, track.firstSeenUs, track.lastSeenUs));
        }
        observations.sort(Comparator.comparingLong(Observation::trackId));
        return new Update(observations, expired, tracks.size(), created, reused);
    }

    public void clear() {
        tracks.clear();
        nextTrackId = 1L;
    }

    private List<Long> expire(long timestampUs) {
        List<Long> expired = new ArrayList<>();
        for (Track t : new ArrayList<>(tracks.values())) {
            if (timestampUs - t.lastSeenUs > config.maximumGapUs()) {
                tracks.remove(t.id);
                expired.add(t.id);
            }
        }
        expired.sort(Long::compareTo);
        return expired;
    }

    static double iou(KAIVehicleDetection a, KAIVehicleDetection b) {
        double x1 = Math.max(a.x(), b.x());
        double y1 = Math.max(a.y(), b.y());
        double x2 = Math.min(a.x2(), b.x2());
        double y2 = Math.min(a.y2(), b.y2());
        double iw = Math.max(0.0, x2 - x1);
        double ih = Math.max(0.0, y2 - y1);
        double inter = iw * ih;
        if (inter <= 0.0) return 0.0;
        double union = area(a) + area(b) - inter;
        return union <= 0.0 ? 0.0 : inter / union;
    }

    static double normalizedCenterDistance(KAIVehicleDetection a, KAIVehicleDetection b) {
        double acx = a.x() + a.width() * 0.5;
        double acy = a.y() + a.height() * 0.5;
        double bcx = b.x() + b.width() * 0.5;
        double bcy = b.y() + b.height() * 0.5;
        double distance = Math.hypot(acx - bcx, acy - bcy);
        double scale = Math.max(1.0, 0.5 * (Math.hypot(a.width(), a.height()) + Math.hypot(b.width(), b.height())));
        return distance / scale;
    }

    static double scaleRatio(KAIVehicleDetection a, KAIVehicleDetection b) {
        double aa = area(a), bb = area(b);
        if (aa <= 0.0 || bb <= 0.0) return Double.POSITIVE_INFINITY;
        return Math.max(aa, bb) / Math.min(aa, bb);
    }

    private static double area(KAIVehicleDetection d) { return (double) d.width() * d.height(); }

    private static double clamp(double v, double lo, double hi) { return Math.max(lo, Math.min(hi, v)); }

    private static double doubleProperty(String key, double fallback) {
        try { return Double.parseDouble(System.getProperty(key, Double.toString(fallback))); }
        catch (RuntimeException ex) { return fallback; }
    }
}
