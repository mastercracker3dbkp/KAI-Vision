package cl.mc3d.kai.vision;

import java.util.List;

/** Deterministic V6.32.0 geometry association test. */
public final class KAIVehicleTrackerSelfTest {
    private KAIVehicleTrackerSelfTest() { }

    public static void main(String[] args) {
        KAIVehicleTracker tracker = new KAIVehicleTracker(new KAIVehicleTracker.Config(0.02, 1.75, 3.0, 0.15, 1_500_000L));
        KAIVehicleDetection a0 = car(10, 20, 50, 30);
        KAIVehicleDetection b0 = truck(100, 22, 56, 34);
        var u0 = tracker.update(0L, List.of(a0, b0));
        if (u0.createdTracks() != 2) throw new AssertionError("created=" + u0.createdTracks());
        long idA = u0.observations().stream().filter(o -> o.detection().x() < 60).findFirst().orElseThrow().trackId();
        long idB = u0.observations().stream().filter(o -> o.detection().x() > 60).findFirst().orElseThrow().trackId();

        // Reverse detector order and move both vehicles: geometry must preserve IDs.
        var u1 = tracker.update(250_000L, List.of(truck(94, 23, 57, 34), car(16, 21, 51, 30)));
        long a1 = u1.observations().stream().filter(o -> o.detection().x() < 60).findFirst().orElseThrow().trackId();
        long b1 = u1.observations().stream().filter(o -> o.detection().x() > 60).findFirst().orElseThrow().trackId();
        if (a1 != idA || b1 != idB) throw new AssertionError("IDs changed " + a1 + "," + b1);

        // Allow a temporary detector class flip without destroying the track.
        var u2 = tracker.update(500_000L, List.of(truck(22, 22, 52, 31)));
        if (u2.observations().get(0).trackId() != idA) throw new AssertionError("class flip broke track");

        // After max gap the old track must expire and a fresh ID is assigned.
        var u3 = tracker.update(2_100_001L, List.of(car(24, 23, 52, 31)));
        if (u3.expiredTrackIds().isEmpty()) throw new AssertionError("expected expiration");
        if (u3.observations().get(0).trackId() == idA) throw new AssertionError("expired track reused");

        System.out.println("[KAI-VEHICLE-TRACKER-SELFTEST] PASS initialIds=" + idA + "," + idB
                + " preservedAfterReverse=" + a1 + "," + b1
                + " classFlipId=" + u2.observations().get(0).trackId()
                + " newAfterExpiry=" + u3.observations().get(0).trackId()
                + " version=V6.32.0");
    }

    private static KAIVehicleDetection car(int x, int y, int w, int h) {
        return new KAIVehicleDetection(x, y, w, h, 0.92f, 2, "car");
    }
    private static KAIVehicleDetection truck(int x, int y, int w, int h) {
        return new KAIVehicleDetection(x, y, w, h, 0.90f, 7, "truck");
    }
}
