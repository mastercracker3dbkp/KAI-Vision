package cl.mc3d.kai.face;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * V6.32.0 temporal evidence fusion for video face search.
 *
 * <p>Repeated matched observations from one stable track are collapsed into one
 * sighting interval. A configurable temporal gap splits a track into a new
 * sighting if matched evidence disappears for long enough. The accumulator is
 * streaming and keeps only bounded supporting hits, so fusion remains independent
 * from KAIFaceVideoSearchEngine's raw-hit storage limit.</p>
 */
public final class KAIFaceTemporalFusion {
    private KAIFaceTemporalFusion() { }

    public record Config(long maximumObservationGapUs,
                         int maximumSupportingHits) {
        public Config {
            maximumObservationGapUs = Math.max(1_000L, maximumObservationGapUs);
            maximumSupportingHits = Math.max(0, maximumSupportingHits);
        }

        public static Config defaults() {
            long gapMs = Math.max(1L, Long.getLong("kai.face.video.fusion.maxGapMs", 2000L));
            int support = Math.max(0, Integer.getInteger("kai.face.video.fusion.maxSupportingHits", 32));
            return new Config(gapMs * 1000L, support);
        }
    }

    public record Sighting(long trackId,
                           long startTimestampUs,
                           long endTimestampUs,
                           long bestObservationTimestampUs,
                           long bestEvidenceTimestampUs,
                           long firstDecodedSequence,
                           long lastDecodedSequence,
                           int observations,
                           int freshEvidenceObservations,
                           int reusedEvidenceObservations,
                           int qualityAcceptedObservations,
                           int qualityRejectedObservations,
                           double bestCosineDistance,
                           double bestCosineSimilarity,
                           double threshold,
                           KAIFaceSearchEngine.Hit bestHit,
                           List<KAIFaceVideoSearchEngine.VideoHit> supportingHits) {
        public Sighting {
            if (bestHit == null) throw new IllegalArgumentException("best hit required");
            supportingHits = supportingHits == null ? List.of() : List.copyOf(supportingHits);
            observations = Math.max(1, observations);
            freshEvidenceObservations = Math.max(0, freshEvidenceObservations);
            reusedEvidenceObservations = Math.max(0, reusedEvidenceObservations);
            qualityAcceptedObservations = Math.max(0, qualityAcceptedObservations);
            qualityRejectedObservations = Math.max(0, qualityRejectedObservations);
        }

        public long durationUs() { return Math.max(0L, endTimestampUs - startTimestampUs); }
        public String startText() { return KAIFaceVideoSearchEngine.formatTimestamp(startTimestampUs); }
        public String endText() { return KAIFaceVideoSearchEngine.formatTimestamp(endTimestampUs); }
        public String bestObservationText() { return KAIFaceVideoSearchEngine.formatTimestamp(bestObservationTimestampUs); }
        public String bestEvidenceText() { return KAIFaceVideoSearchEngine.formatTimestamp(bestEvidenceTimestampUs); }
    }

    public static final class Accumulator {
        private final Config config;
        private final Map<Long, Builder> openByTrack = new HashMap<>();
        private final List<Sighting> completed = new ArrayList<>();
        private long anonymousSequence;

        public Accumulator(Config config) {
            if (config == null) throw new IllegalArgumentException("fusion config required");
            this.config = config;
        }

        public Config config() { return config; }

        public void accept(KAIFaceVideoSearchEngine.VideoHit hit) {
            if (hit == null || !hit.hit().matched()) return;
            long trackId = hit.trackId();
            if (trackId <= 0L) {
                // Tracking disabled means no stable cross-frame identity. Never merge
                // unrelated detections merely because they all use trackId=-1.
                Builder one = new Builder(--anonymousSequence, config.maximumSupportingHits(), hit);
                completed.add(one.finish());
                return;
            }

            Builder current = openByTrack.get(trackId);
            if (current == null) {
                openByTrack.put(trackId, new Builder(trackId, config.maximumSupportingHits(), hit));
                return;
            }
            long gap = Math.max(0L, hit.timestampUs() - current.endTimestampUs);
            if (gap > config.maximumObservationGapUs()) {
                completed.add(current.finish());
                openByTrack.put(trackId, new Builder(trackId, config.maximumSupportingHits(), hit));
            } else {
                current.add(hit);
            }
        }

        public List<Sighting> snapshot() {
            List<Sighting> out = new ArrayList<>(completed.size() + openByTrack.size());
            out.addAll(completed);
            for (Builder b : openByTrack.values()) out.add(b.finish());
            out.sort(Comparator.comparingLong(Sighting::startTimestampUs)
                    .thenComparingLong(Sighting::trackId)
                    .thenComparingDouble(Sighting::bestCosineDistance));
            return List.copyOf(out);
        }
    }

    private static final class Builder {
        final long trackId;
        final int maximumSupportingHits;
        long startTimestampUs;
        long endTimestampUs;
        long firstDecodedSequence;
        long lastDecodedSequence;
        int observations;
        int freshEvidenceObservations;
        int reusedEvidenceObservations;
        int qualityAcceptedObservations;
        int qualityRejectedObservations;
        KAIFaceVideoSearchEngine.VideoHit best;
        final List<KAIFaceVideoSearchEngine.VideoHit> supportingHits = new ArrayList<>();

        Builder(long trackId, int maximumSupportingHits, KAIFaceVideoSearchEngine.VideoHit first) {
            this.trackId = trackId;
            this.maximumSupportingHits = maximumSupportingHits;
            this.startTimestampUs = first.timestampUs();
            this.endTimestampUs = first.timestampUs();
            this.firstDecodedSequence = first.decodedSequence();
            this.lastDecodedSequence = first.decodedSequence();
            add(first);
        }

        void add(KAIFaceVideoSearchEngine.VideoHit hit) {
            if (observations > 0) {
                endTimestampUs = Math.max(endTimestampUs, hit.timestampUs());
                lastDecodedSequence = hit.decodedSequence();
            }
            observations++;
            if (hit.reusedEvidence()) reusedEvidenceObservations++;
            else freshEvidenceObservations++;
            if (hit.currentFrameQualityAccepted()) qualityAcceptedObservations++;
            else qualityRejectedObservations++;
            if (best == null || better(hit, best)) best = hit;
            if (maximumSupportingHits == 0 || supportingHits.size() < maximumSupportingHits) supportingHits.add(hit);
        }

        Sighting finish() {
            return new Sighting(trackId, startTimestampUs, endTimestampUs,
                    best.timestampUs(), best.evidenceTimestampUs(), firstDecodedSequence, lastDecodedSequence,
                    observations, freshEvidenceObservations, reusedEvidenceObservations,
                    qualityAcceptedObservations, qualityRejectedObservations,
                    best.hit().cosineDistance(), best.hit().cosineSimilarity(), best.hit().threshold(),
                    best.hit(), supportingHits);
        }

        private static boolean better(KAIFaceVideoSearchEngine.VideoHit a,
                                      KAIFaceVideoSearchEngine.VideoHit b) {
            int distance = Float.compare(a.hit().cosineDistance(), b.hit().cosineDistance());
            if (distance != 0) return distance < 0;
            // Prefer fresh biometric evidence over a cached copy of the same score.
            if (a.reusedEvidence() != b.reusedEvidence()) return !a.reusedEvidence();
            if (a.currentFrameQualityAccepted() != b.currentFrameQualityAccepted()) return a.currentFrameQualityAccepted();
            return a.timestampUs() < b.timestampUs();
        }
    }
}
