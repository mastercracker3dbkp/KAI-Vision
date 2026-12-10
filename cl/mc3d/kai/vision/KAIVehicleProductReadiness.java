package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIFfmpegVideoFrameDecoder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;

/**
 * V6.32.0 lightweight product preflight. It validates configuration and selected artifacts
 * without running YOLOX/Re-ID inference.
 */
public final class KAIVehicleProductReadiness {
    public enum State { READY, NOT_CONFIGURED, ERROR }

    public record Inputs(Path detectorModel,
                         Path reIdModel,
                         Path probe,
                         Path target,
                         Path manifest,
                         Path visualIndex) { }

    public record Capability(String id, State state, String detail) {
        public Capability {
            id = id == null ? "UNKNOWN" : id;
            state = state == null ? State.ERROR : state;
            detail = detail == null ? "" : detail;
        }
    }

    public record Report(String build,
                         String product,
                         String outputSchema,
                         int outputSchemaVersion,
                         int readyCapabilities,
                         int notConfiguredCapabilities,
                         int errorCapabilities,
                         int configurationErrors,
                         int configurationWarnings,
                         boolean ffmpegAvailable,
                         int manifestSources,
                         int manifestGeoLocatedCameras,
                         int manifestMissingVideoSources,
                         int indexEntries,
                         int indexStaleEntries,
                         boolean indexModelCompatible,
                         List<String> errors,
                         List<String> warnings,
                         List<Capability> capabilities) {
        public Report {
            errors = errors == null ? List.of() : List.copyOf(errors);
            warnings = warnings == null ? List.of() : List.copyOf(warnings);
            capabilities = capabilities == null ? List.of() : List.copyOf(capabilities);
        }
        public boolean healthy() { return errorCapabilities == 0 && configurationErrors == 0 && errors.isEmpty(); }
    }

    private KAIVehicleProductReadiness() { }

    public static Report inspect(Inputs inputs) {
        return inspect(inputs, null);
    }

    /** Test hook: null = auto-detect FFmpeg, otherwise force the supplied availability. */
    public static Report inspect(Inputs inputs, Boolean forcedFfmpegAvailable) {
        Objects.requireNonNull(inputs, "inputs");
        ArrayList<String> errors = new ArrayList<>();
        ArrayList<String> warnings = new ArrayList<>();
        ArrayList<Capability> caps = new ArrayList<>();

        KAIVehicleProductProfile.Validation validation = KAIVehicleProductProfile.validate();
        errors.addAll(validation.errors());
        warnings.addAll(validation.warnings());

        boolean detector = regular(inputs.detectorModel());
        boolean reid = regular(inputs.reIdModel());
        boolean probe = regular(inputs.probe());
        boolean target = regular(inputs.target());
        boolean manifestSelected = inputs.manifest() != null;
        boolean indexSelected = inputs.visualIndex() != null;
        boolean ffmpeg = forcedFfmpegAvailable != null
                ? forcedFfmpegAvailable.booleanValue()
                : KAIFfmpegVideoFrameDecoder.locateTools() != null;

        KAIVehicleZoneSearchEngine.Manifest manifest = null;
        int manifestSources = 0, geo = 0, missingVideos = 0;
        if (manifestSelected) {
            if (!regular(inputs.manifest())) errors.add("Vehicle Zone Manifest is not a regular file: " + inputs.manifest());
            else {
                try {
                    manifest = KAIVehicleZoneSearchEngine.loadManifest(inputs.manifest());
                    manifestSources = manifest.cameras().size();
                    Set<String> geoCameras = new LinkedHashSet<>();
                    for (var c : manifest.cameras()) {
                        if (c.hasLocation()) geoCameras.add(c.zoneId() + "/" + c.cameraId());
                        if (!Files.isRegularFile(c.video())) missingVideos++;
                    }
                    geo = geoCameras.size();
                    if (missingVideos > 0) warnings.add("manifest has " + missingVideos + " missing/non-file video source(s)");
                } catch (Exception ex) {
                    errors.add("Vehicle Zone Manifest invalid: " + message(ex));
                }
            }
        }

        KAIVehicleVisualIndex.Index index = null;
        int indexEntries = 0, staleEntries = 0;
        boolean indexModelCompatible = false;
        if (indexSelected) {
            if (!regular(inputs.visualIndex())) {
                if (!writableTarget(inputs.visualIndex())) warnings.add("Vehicle Visual Index is neither readable nor writable at: " + inputs.visualIndex());
            } else {
                try {
                    index = KAIVehicleVisualIndex.load(inputs.visualIndex());
                    indexEntries = index.entries().size();
                    for (var e : index.entries()) if (e.sourceLooksStale()) staleEntries++;
                    if (staleEntries > 0) warnings.add("KVIX contains " + staleEntries + " track entry/entries whose source video looks stale or missing");
                    if (reid) {
                        String expected = index.metadata().reIdModelSha256();
                        String actual = KAIVehicleVisualIndex.sha256(inputs.reIdModel());
                        indexModelCompatible = expected.equals(actual);
                        if (!indexModelCompatible) errors.add("KVIX Re-ID model SHA-256 differs from the selected Vehicle Re-ID model");
                    }
                } catch (Exception ex) {
                    errors.add("Vehicle Visual Index invalid: " + message(ex));
                }
            }
        }

        caps.add(cap("DETECT_IMAGE", detector && target,
                detector ? (target ? "YOLOX detector + Target selected" : "select Vehicle Image Target") : "select YOLOX detector"));
        caps.add(cap("COMPARE_REID", reid && probe && target,
                !reid ? "select Vehicle Re-ID model" : !probe ? "select Vehicle Probe" : !target ? "select Vehicle Target" : "Probe + Target ready"));
        caps.add(cap("SEARCH_IMAGE", detector && reid && probe && target,
                missing(detector, reid, probe, target, true, false, false)));
        caps.add(cap("SEARCH_VIDEO", detector && reid && probe && ffmpeg,
                missing(detector, reid, probe, true, ffmpeg)));
        boolean manifestOk = manifest != null && missingVideos == 0;
        caps.add(cap("SEARCH_ZONE", detector && reid && probe && manifestOk && ffmpeg,
                zoneDetail(detector, reid, probe, manifest, missingVideos, ffmpeg)));
        boolean indexTarget = inputs.visualIndex() != null && writableTarget(inputs.visualIndex());
        caps.add(cap("BUILD_INDEX", detector && reid && manifestOk && ffmpeg && indexTarget,
                buildIndexDetail(detector, reid, manifest, missingVideos, ffmpeg, indexTarget)));
        boolean loadedIndex = index != null;
        caps.add(cap("SEARCH_INDEX", reid && probe && loadedIndex && indexModelCompatible,
                indexDetail(reid, probe, loadedIndex, indexModelCompatible)));
        boolean routeReady = reid && probe && loadedIndex && indexModelCompatible && manifest != null && geo >= 2;
        caps.add(cap("CORRELATE_ROUTE", routeReady,
                routeDetail(reid, probe, loadedIndex, indexModelCompatible, manifest, geo)));

        // Convert artifact/configuration problems that affect a selected capability into ERROR.
        // Missing selections remain NOT_CONFIGURED so the preflight is useful before setup is complete.
        if (!errors.isEmpty()) {
            for (int i = 0; i < caps.size(); i++) {
                Capability c = caps.get(i);
                if (c.state() == State.READY && configurationOrArtifactAffects(c.id(), errors))
                    caps.set(i, new Capability(c.id(), State.ERROR, c.detail() + "; see preflight errors"));
            }
        }

        int ready = 0, nc = 0, err = 0;
        for (Capability c : caps) {
            if (c.state() == State.READY) ready++;
            else if (c.state() == State.NOT_CONFIGURED) nc++;
            else err++;
        }
        // A globally invalid product configuration is an error even if no current action is configured.
        if (!validation.errors().isEmpty()) err++;

        return new Report(KAIVehicleProductProfile.BUILD, KAIVehicleProductProfile.PRODUCT,
                KAIVehicleProductProfile.OUTPUT_SCHEMA, KAIVehicleProductProfile.OUTPUT_SCHEMA_VERSION,
                ready, nc, err, validation.errors().size(), validation.warnings().size(), ffmpeg,
                manifestSources, geo, missingVideos, indexEntries, staleEntries, indexModelCompatible,
                errors, warnings, caps);
    }

    private static Capability cap(String id, boolean ready, String detail) {
        return new Capability(id, ready ? State.READY : State.NOT_CONFIGURED, detail);
    }

    private static boolean configurationOrArtifactAffects(String id, List<String> errors) {
        String joined = String.join(" | ", errors).toLowerCase(Locale.ROOT);
        if (joined.contains("kai.vehicle")) return true;
        if ((id.equals("SEARCH_INDEX") || id.equals("CORRELATE_ROUTE")) && joined.contains("kvix")) return true;
        if ((id.equals("SEARCH_ZONE") || id.equals("BUILD_INDEX") || id.equals("CORRELATE_ROUTE")) && joined.contains("manifest")) return true;
        return false;
    }

    private static String missing(boolean detector, boolean reid, boolean probe, boolean target,
                                  boolean needTarget, boolean needFfmpeg, boolean ffmpeg) {
        ArrayList<String> m = new ArrayList<>();
        if (!detector) m.add("YOLOX"); if (!reid) m.add("Re-ID"); if (!probe) m.add("Probe");
        if (needTarget && !target) m.add("Target"); if (needFfmpeg && !ffmpeg) m.add("FFmpeg");
        return m.isEmpty() ? "ready" : "missing " + String.join(",", m);
    }

    private static String missing(boolean detector, boolean reid, boolean probe,
                                  boolean needFfmpeg, boolean ffmpeg) {
        return missing(detector, reid, probe, true, false, needFfmpeg, ffmpeg);
    }

    private static String zoneDetail(boolean detector, boolean reid, boolean probe,
                                     KAIVehicleZoneSearchEngine.Manifest manifest, int missingVideos, boolean ffmpeg) {
        ArrayList<String> m = new ArrayList<>();
        if (!detector) m.add("YOLOX"); if (!reid) m.add("Re-ID"); if (!probe) m.add("Probe");
        if (manifest == null) m.add("valid Manifest"); else if (missingVideos > 0) m.add("existing source videos");
        if (!ffmpeg) m.add("FFmpeg");
        return m.isEmpty() ? "multi-camera source set ready" : "missing " + String.join(",", m);
    }

    private static String buildIndexDetail(boolean detector, boolean reid,
                                           KAIVehicleZoneSearchEngine.Manifest manifest, int missingVideos,
                                           boolean ffmpeg, boolean indexTarget) {
        ArrayList<String> m = new ArrayList<>();
        if (!detector) m.add("YOLOX"); if (!reid) m.add("Re-ID");
        if (manifest == null) m.add("valid Manifest"); else if (missingVideos > 0) m.add("existing source videos");
        if (!ffmpeg) m.add("FFmpeg"); if (!indexTarget) m.add("writable KVIX target");
        return m.isEmpty() ? "Probe-independent index build ready" : "missing " + String.join(",", m);
    }

    private static String indexDetail(boolean reid, boolean probe, boolean loaded, boolean compatible) {
        ArrayList<String> m = new ArrayList<>();
        if (!reid) m.add("Re-ID"); if (!probe) m.add("Probe"); if (!loaded) m.add("valid KVIX");
        else if (!compatible) m.add("matching Re-ID model");
        return m.isEmpty() ? "persistent index query ready" : "missing " + String.join(",", m);
    }

    private static String routeDetail(boolean reid, boolean probe, boolean loaded, boolean compatible,
                                      KAIVehicleZoneSearchEngine.Manifest manifest, int geo) {
        ArrayList<String> m = new ArrayList<>();
        if (!reid) m.add("Re-ID"); if (!probe) m.add("Probe"); if (!loaded) m.add("valid KVIX");
        else if (!compatible) m.add("matching Re-ID model");
        if (manifest == null) m.add("valid Manifest"); if (geo < 2) m.add("at least 2 geo-located cameras");
        return m.isEmpty() ? "candidate route correlation ready" : "missing " + String.join(",", m);
    }

    private static boolean regular(Path p) { return p != null && Files.isRegularFile(p); }

    private static boolean writableTarget(Path p) {
        if (p == null) return false;
        try {
            Path abs = p.toAbsolutePath().normalize();
            if (Files.exists(abs)) return Files.isRegularFile(abs) && Files.isWritable(abs);
            Path parent = abs.getParent();
            return parent != null && Files.isDirectory(parent) && Files.isWritable(parent);
        } catch (Exception ex) { return false; }
    }

    private static String message(Throwable ex) {
        String m = ex.getMessage();
        return m == null || m.isBlank() ? ex.getClass().getSimpleName() : m;
    }
}
