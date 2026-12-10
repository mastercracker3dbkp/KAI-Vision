package cl.mc3d.kai.vision;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.List;

/** Deterministic V6.32.0 product preflight regression. */
public final class KAIVehicleProductReadinessSelfTest {
    private KAIVehicleProductReadinessSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path dir = Files.createTempDirectory("kai-vehicle-product-selftest-");
        Path detector = dir.resolve("yolox_s.onnx");
        Path reid = dir.resolve("vehicle_reid.onnx");
        Path probe = dir.resolve("probe.png");
        Path target = dir.resolve("target.png");
        Path cam1 = dir.resolve("cam1.mp4");
        Path cam2 = dir.resolve("cam2.mp4");
        for (Path p : List.of(detector, reid, probe, target, cam1, cam2)) Files.write(p, new byte[]{1,2,3,4});

        Path manifest = dir.resolve("zone.csv");
        Files.writeString(manifest,
                "zoneId,cameraId,video,startedAt,latitude,longitude\n" +
                "ZONE-A,CAM-01,cam1.mp4,2026-09-17T18:00:00-03:00,-33.4500,-70.6600\n" +
                "ZONE-A,CAM-02,cam2.mp4,2026-09-17T18:00:00-03:00,-33.4490,-70.6500\n");

        String sha = KAIVehicleVisualIndex.sha256(reid);
        KAIVehicleVisualIndex.Entry entry = new KAIVehicleVisualIndex.Entry(
                "ZONE-A", "CAM-01", cam1, Files.size(cam1), Files.getLastModifiedTime(cam1).toMillis(),
                Instant.parse("2026-09-17T21:00:00Z"), 1L, 0L, 250_000L, 2,
                2, "car", 0.90f, new float[]{1f, 0f},
                List.of(new KAIVehicleVisualIndex.TimedBox(0L, 10, 20, 100, 60, 0.90f, 2, "car")));
        KAIVehicleVisualIndex.Index index = new KAIVehicleVisualIndex.Index(
                new KAIVehicleVisualIndex.Metadata(KAIVehicleVisualIndex.FORMAT_VERSION,
                        KAIVehicleProductProfile.BUILD, Instant.now(), 2, 2, sha, "selftest"),
                List.of(entry));
        Path kvix = dir.resolve("vehicles.kaivix");
        KAIVehicleVisualIndex.save(kvix, index);

        var report = KAIVehicleProductReadiness.inspect(
                new KAIVehicleProductReadiness.Inputs(detector, reid, probe, target, manifest, kvix),
                Boolean.TRUE);

        require(report.configurationErrors() == 0, "configuration errors=" + report.errors());
        require(report.readyCapabilities() == 8, "ready capabilities=" + report.readyCapabilities() + " caps=" + report.capabilities());
        require(report.errorCapabilities() == 0, "error capabilities=" + report.errorCapabilities() + " errors=" + report.errors());
        require(report.manifestSources() == 2, "manifestSources");
        require(report.manifestGeoLocatedCameras() == 2, "geo cameras");
        require(report.manifestMissingVideoSources() == 0, "missing videos");
        require(report.indexEntries() == 1, "index entries");
        require(report.indexStaleEntries() == 0, "stale entries");
        require(report.indexModelCompatible(), "index model compatibility");
        require(report.healthy(), "report not healthy");

        Path badManifest = dir.resolve("bad.csv");
        Files.writeString(badManifest,
                "zoneId,cameraId,video,startedAt\n" +
                "ZONE-A,CAM-01,cam1.mp4,2026-09-17T18:00:00-03:00\n" +
                "ZONE-A,CAM-01,cam1.mp4,2026-09-17T18:00:00-03:00\n");
        boolean duplicateRejected = false;
        try { KAIVehicleZoneSearchEngine.loadManifest(badManifest); }
        catch (IllegalArgumentException ex) { duplicateRejected = ex.getMessage().toLowerCase().contains("duplicate"); }
        require(duplicateRejected, "exact duplicate manifest source must be rejected");

        String oldFamily = System.getProperty("kai.vehicle.detector.family");
        try {
            System.setProperty("kai.vehicle.detector.family", "yolov8");
            require(!KAIVehicleProductProfile.validate().valid(), "non-YOLOX family must fail product validation");
        } finally {
            if (oldFamily == null) System.clearProperty("kai.vehicle.detector.family");
            else System.setProperty("kai.vehicle.detector.family", oldFamily);
        }

        String oldMax = System.getProperty("kai.vehicle.index.maxFileBytes");
        Path oversized = dir.resolve("oversized.kaivix");
        Files.write(oversized, new byte[2048]);
        boolean oversizedRejected = false;
        try {
            System.setProperty("kai.vehicle.index.maxFileBytes", "1024");
            try { KAIVehicleVisualIndex.load(oversized); }
            catch (java.io.IOException ex) { oversizedRejected = ex.getMessage().contains("maxFileBytes"); }
        } finally {
            if (oldMax == null) System.clearProperty("kai.vehicle.index.maxFileBytes");
            else System.setProperty("kai.vehicle.index.maxFileBytes", oldMax);
        }
        require(oversizedRejected, "oversized KVIX must be rejected before parsing");

        System.out.printf("[KAI-VEHICLE-PRODUCT-SELFTEST] PASS ready=%d manifestSources=%d geo=%d indexEntries=%d duplicateRejected=true nonYoloxRejected=true oversizedKvixRejected=true schema=%s/%d version=%s%n",
                report.readyCapabilities(), report.manifestSources(), report.manifestGeoLocatedCameras(),
                report.indexEntries(), report.outputSchema(), report.outputSchemaVersion(), report.build());
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
