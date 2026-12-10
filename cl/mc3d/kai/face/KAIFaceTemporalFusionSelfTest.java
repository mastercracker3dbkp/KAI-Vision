package cl.mc3d.kai.face;

import java.util.List;

/** V6.32.0 streaming temporal-fusion regression test. */
public final class KAIFaceTemporalFusionSelfTest {
    private KAIFaceTemporalFusionSelfTest() { }

    public static void main(String[] args) {
        KAIFaceTemporalFusion.Accumulator fusion = new KAIFaceTemporalFusion.Accumulator(
                new KAIFaceTemporalFusion.Config(500_000L, 2));

        fusion.accept(hit(1_000_000L, 1L, false, true, 0.31f));
        fusion.accept(hit(1_100_000L, 1L, true, true, 0.31f));
        fusion.accept(hit(1_200_000L, 2L, false, true, 0.20f));
        fusion.accept(hit(1_300_000L, 1L, false, true, 0.18f));
        fusion.accept(hit(1_400_000L, 1L, true, false, 0.18f));
        // Same track but a long match gap: must be a distinct sighting.
        fusion.accept(hit(2_100_000L, 1L, false, true, 0.25f));

        List<KAIFaceTemporalFusion.Sighting> sightings = fusion.snapshot();
        if (sightings.size() != 3) throw new AssertionError("expected 3 sightings, got " + sightings.size());
        KAIFaceTemporalFusion.Sighting first = sightings.get(0);
        if (first.trackId() != 1L || first.startTimestampUs() != 1_000_000L || first.endTimestampUs() != 1_400_000L)
            throw new AssertionError("bad first interval " + first);
        if (first.observations() != 4 || first.freshEvidenceObservations() != 2 || first.reusedEvidenceObservations() != 2)
            throw new AssertionError("bad evidence counters " + first);
        if (first.qualityRejectedObservations() != 1) throw new AssertionError("low-quality observation not counted " + first);
        if (Math.abs(first.bestCosineDistance() - 0.18) > 1e-6 || first.bestEvidenceTimestampUs() != 1_300_000L)
            throw new AssertionError("wrong best evidence " + first);
        if (first.supportingHits().size() != 2) throw new AssertionError("supporting-hit bound ignored");
        KAIFaceTemporalFusion.Sighting second = sightings.get(1);
        if (second.trackId() != 2L || second.observations() != 1) throw new AssertionError("interleaved track fusion failed " + second);
        KAIFaceTemporalFusion.Sighting third = sightings.get(2);
        if (third.trackId() != 1L || third.startTimestampUs() != 2_100_000L) throw new AssertionError("gap split failed " + third);

        KAIFaceTemporalFusion.Accumulator anonymous = new KAIFaceTemporalFusion.Accumulator(new KAIFaceTemporalFusion.Config(500_000L, 4));
        anonymous.accept(hit(0L, -1L, false, true, 0.2f));
        anonymous.accept(hit(100_000L, -1L, false, true, 0.2f));
        if (anonymous.snapshot().size() != 2) throw new AssertionError("tracking-off hits must not be fused together");

        System.out.println("[KAI-FACE-TEMPORAL-FUSION-SELFTEST] PASS sightings=" + sightings.size()
                + " firstObservations=" + first.observations() + " bestDistance=" + first.bestCosineDistance()
                + " supportStored=" + first.supportingHits().size() + " version=V6.32.0");
    }

    private static KAIFaceVideoSearchEngine.VideoHit hit(long timestampUs,
                                                          long trackId,
                                                          boolean reused,
                                                          boolean quality,
                                                          float distance) {
        KAIFaceDetection face = new KAIFaceDetection(10, 10, 50, 50, 5, 0.9, null);
        KAIFaceSearchEngine.Hit h = new KAIFaceSearchEngine.Hit(1, face,
                KAIFaceImagePreparation.Mode.HAAR_FACE_DETECTED_NO_EYE_ALIGNMENT, false,
                1.0f - distance, distance, 0.593f, true, reused ? 0.0 : 1.0);
        long evidenceTs = reused ? Math.max(0L, timestampUs - 100_000L) : timestampUs;
        return new KAIFaceVideoSearchEngine.VideoHit(timestampUs, evidenceTs, timestampUs / 100_000L,
                trackId, reused, quality, quality ? "OK" : "FACE_TOO_BLURRY", h);
    }
}
