package cl.mc3d.kai.vision;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/** V6.32.0 backward-compatible geo manifest parser regression. */
public final class KAIVehicleZoneManifestGeoSelfTest {
    private KAIVehicleZoneManifestGeoSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path dir = Files.createTempDirectory("kai-vehicle-manifest-geo-");
        try {
            Path geo = dir.resolve("geo.csv");
            Files.writeString(geo,
                    "zoneId,cameraId,video,startedAt,latitude,longitude\n" +
                    "ZONE-A,CAM-01,cam1.mp4,2026-09-17T18:00:00-03:00,-33.4500,-70.6600\n",
                    StandardCharsets.UTF_8);
            var gm = KAIVehicleZoneSearchEngine.loadManifest(geo);
            check(gm.cameras().size() == 1, "geo source count");
            var gc = gm.cameras().get(0);
            check(gc.hasLocation(), "geo location");
            check(Math.abs(gc.latitude() + 33.45) < 1e-9, "latitude");
            check(Math.abs(gc.longitude() + 70.66) < 1e-9, "longitude");

            Path legacy = dir.resolve("legacy.csv");
            Files.writeString(legacy,
                    "zoneId,cameraId,video,startedAt\n" +
                    "ZONE-A,CAM-02,cam2.mp4,2026-09-17T18:00:00-03:00\n",
                    StandardCharsets.UTF_8);
            var lm = KAIVehicleZoneSearchEngine.loadManifest(legacy);
            check(lm.cameras().size() == 1, "legacy source count");
            check(!lm.cameras().get(0).hasLocation(), "legacy remains valid without location");

            System.out.println("[KAI-VEHICLE-ZONE-MANIFEST-GEO-SELFTEST] PASS geo=true legacy=true version=V6.32.0");
        } finally {
            try (var paths = Files.walk(dir)) {
                paths.sorted(java.util.Comparator.reverseOrder()).forEach(p -> { try { Files.deleteIfExists(p); } catch (Exception ignored) { } });
            }
        }
    }

    private static void check(boolean ok, String what) {
        if (!ok) throw new AssertionError(what);
    }
}
