package cl.mc3d.kai.face;

import java.util.List;

/** V6.32.0 geometry/re-entry/revalidation tracker regression test. */
public final class KAIFaceTrackerSelfTest {
    private KAIFaceTrackerSelfTest() { }

    public static void main(String[] args) {
        KAIFaceTracker tracker = new KAIFaceTracker(new KAIFaceTracker.Config(0.05, 1.25, 2.5,
                1_500_000L, 750_000L, 0.40));
        KAIFaceDetection a0 = face(10, 10), b0 = face(80, 12);
        KAIFaceTracker.Update u0 = tracker.update(0L, List.of(a0, b0));
        if (u0.createdTracks() != 2 || u0.revalidationRequests() != 2) throw new AssertionError("initial tracks " + u0);
        long idA = u0.observations().get(0).trackId();
        long idB = u0.observations().get(1).trackId();
        tracker.markValidated(idA, 0L, a0);
        tracker.markValidated(idB, 0L, b0);

        // Detection order intentionally reversed: IDs must follow geometry, not list order.
        KAIFaceDetection b1 = face(76, 13), a1 = face(14, 11);
        KAIFaceTracker.Update u1 = tracker.update(200_000L, List.of(b1, a1));
        KAIFaceTracker.Observation oa = u1.observations().stream().filter(o -> o.face().x() < 40).findFirst().orElseThrow();
        KAIFaceTracker.Observation ob = u1.observations().stream().filter(o -> o.face().x() > 40).findFirst().orElseThrow();
        if (oa.trackId() != idA || ob.trackId() != idB) throw new AssertionError("track IDs changed after order reversal");
        if (oa.requiresRevalidation() || ob.requiresRevalidation()) throw new AssertionError("premature revalidation");

        // One face disappears, then re-enters within maxGap: preserve ID and request time-based refresh.
        KAIFaceTracker.Update u2 = tracker.update(900_000L, List.of(face(18, 12)));
        if (u2.observations().get(0).trackId() != idA || !u2.observations().get(0).requiresRevalidation())
            throw new AssertionError("expected A revalidation");
        tracker.markValidated(idA, 900_000L, u2.observations().get(0).face());
        KAIFaceTracker.Update u3 = tracker.update(1_100_000L, List.of(face(72, 14), face(20, 13)));
        KAIFaceTracker.Observation rb = u3.observations().stream().filter(o -> o.face().x() > 40).findFirst().orElseThrow();
        if (rb.trackId() != idB) throw new AssertionError("re-entry did not preserve B id");

        // After a long gap every old track expires and the new observation gets a fresh ID.
        KAIFaceTracker.Update u4 = tracker.update(3_000_001L, List.of(face(20, 13)));
        if (u4.expiredTrackIds().isEmpty()) throw new AssertionError("expected expiration");
        if (u4.observations().get(0).trackId() == idA) throw new AssertionError("expired track reused");

        System.out.println("[KAI-FACE-TRACKER-SELFTEST] PASS initialIds=" + idA + "," + idB
                + " reentryId=" + rb.trackId() + " newAfterExpiry=" + u4.observations().get(0).trackId()
                + " version=V6.32.0");
    }

    private static KAIFaceDetection face(int x, int y) {
        return new KAIFaceDetection(x, y, 24, 24, 4, 0.95, "TRACK_TEST");
    }
}
