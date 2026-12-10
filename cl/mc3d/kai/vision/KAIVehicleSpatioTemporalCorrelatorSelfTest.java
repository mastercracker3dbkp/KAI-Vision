package cl.mc3d.kai.vision;

import java.nio.file.Path;
import java.time.Instant;
import java.util.List;

/** Deterministic V6.32.0 route-correlation regression. */
public final class KAIVehicleSpatioTemporalCorrelatorSelfTest {
    private KAIVehicleSpatioTemporalCorrelatorSelfTest() { }

    public static void main(String[] args) {
        Instant base = Instant.parse("2026-09-17T21:00:00Z");
        float[] e = new float[]{1f, 0f, 0f, 0f};
        var a = entry("ZONE-A", "CAM-01", 1, base, 0, 2_000_000L, e);
        var b = entry("ZONE-A", "CAM-02", 2, base, 60_000_000L, 62_000_000L, e);
        var c = entry("ZONE-A", "CAM-03", 3, base, 120_000_000L, 122_000_000L, e);
        var impossible = entry("ZONE-A", "CAM-FAR", 4, base, 61_000_000L, 63_000_000L, e);
        var noLocation = entry("ZONE-A", "CAM-NOLOC", 5, base, 180_000_000L, 182_000_000L, e);

        List<KAIVehicleVisualIndex.Match> matches = List.of(
                new KAIVehicleVisualIndex.Match(1, 0.98f, 0.02f, a),
                new KAIVehicleVisualIndex.Match(2, 0.97f, 0.03f, b),
                new KAIVehicleVisualIndex.Match(3, 0.96f, 0.04f, c),
                new KAIVehicleVisualIndex.Match(4, 0.95f, 0.05f, impossible),
                new KAIVehicleVisualIndex.Match(5, 0.94f, 0.06f, noLocation));
        var query = new KAIVehicleVisualIndex.Query("ZONE-A", KAIVehicleVideoSearchEngine.TimeRange.full(), 100);
        var visual = new KAIVehicleVisualIndex.SearchResult(5, 5, 5, 0, 0.98f, 0.1, query, matches);

        List<KAIVehicleZoneSearchEngine.CameraSource> cameras = List.of(
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A", "CAM-01", Path.of("cam1.mp4"), base, -33.4500, -70.6600),
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A", "CAM-02", Path.of("cam2.mp4"), base, -33.4495, -70.6550),
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A", "CAM-03", Path.of("cam3.mp4"), base, -33.4490, -70.6500),
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A", "CAM-FAR", Path.of("far.mp4"), base, -33.0000, -70.0000),
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A", "CAM-NOLOC", Path.of("noloc.mp4"), base));

        var cfg = new KAIVehicleSpatioTemporalCorrelator.Config(20, 10, 50, 5, 180.0, 600, 0.75, 0.25, true);
        var result = KAIVehicleSpatioTemporalCorrelator.correlate(visual, cameras, cfg);
        check(result.candidateNodes() == 4, "candidate nodes");
        check(result.missingCameraLocation() == 1, "missing location count");
        check(result.rejectedBySpeed() > 0, "far transition must be rejected by speed");
        check(!result.routes().isEmpty(), "routes expected");
        var top = result.routes().get(0);
        check(top.hops().size() >= 3, "top route should chain 3 cameras");
        check(top.hops().get(0).entry().cameraId().equals("CAM-01"), "route starts CAM-01");
        check(top.hops().get(1).entry().cameraId().equals("CAM-02"), "route continues CAM-02");
        check(top.hops().get(2).entry().cameraId().equals("CAM-03"), "route continues CAM-03");
        check(top.transitions().get(0).fromHop() == 1 && top.transitions().get(0).toHop() == 2, "transition hop numbering");
        check(top.transitions().get(1).fromHop() == 2 && top.transitions().get(1).toHop() == 3, "second transition hop numbering");
        check(top.totalStraightLineMeters() > 800 && top.totalStraightLineMeters() < 1200, "distance range");
        System.out.printf(java.util.Locale.ROOT,
                "[KAI-VEHICLE-SPATIOTEMPORAL-SELFTEST] PASS routes=%d topHops=%d topScore=%.6f distanceM=%.1f rejectedSpeed=%d missingLocation=%d version=V6.32.0%n",
                result.routesReturned(), top.hops().size(), top.combinedScore(), top.totalStraightLineMeters(),
                result.rejectedBySpeed(), result.missingCameraLocation());
    }

    private static KAIVehicleVisualIndex.Entry entry(String zone, String camera, long trackId,
                                                       Instant startedAt, long firstUs, long lastUs, float[] embedding) {
        return new KAIVehicleVisualIndex.Entry(zone, camera, Path.of(camera + ".mp4"), -1, -1, startedAt,
                trackId, firstUs, lastUs, 4, 2, "car", 0.9f, embedding,
                List.of(new KAIVehicleVisualIndex.TimedBox(firstUs, 10, 20, 100, 60, 0.9f, 2, "car")));
    }

    private static void check(boolean ok, String what) {
        if (!ok) throw new AssertionError(what);
    }
}
