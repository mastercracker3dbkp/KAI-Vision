package cl.mc3d.kai.vision;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * V6.32.0 stable product contract and effective configuration snapshot for
 * KAI Visual Intelligence / Vehicle Search.
 */
public final class KAIVehicleProductProfile {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final String PRODUCT = "KAI_VISUAL_INTELLIGENCE_VEHICLE_V1";
    public static final String OUTPUT_SCHEMA = "KAI_VEHICLE_V1";
    public static final int OUTPUT_SCHEMA_VERSION = 1;
    public static final String DETECTOR_PRODUCT_ROUTE = "YOLOX";

    private KAIVehicleProductProfile() { }

    public record Snapshot(String detectorFamily,
                           int detectorInputWidth,
                           int detectorInputHeight,
                           double detectorConfidence,
                           double detectorNmsIou,
                           String detectorClassIds,
                           double searchCropPadding,
                           int videoDecoderIntervalMs,
                           int videoMaxStoredHits,
                           int videoMaxTrackBoxes,
                           int zoneMaxGlobalHits,
                           int zoneMaxGlobalTracks,
                           int indexMaxResults,
                           boolean indexStrictModel,
                           int routeMaxVisualCandidates,
                           int routeMaxRoutes,
                           int routeBeamWidth,
                           int routeMaxHops,
                           double routeMaxSpeedKmh,
                           long routeMaxTransitionSeconds,
                           double routeVisualWeight,
                           double routeTransitionWeight,
                           boolean routeSameZoneOnly) { }

    public record Validation(Snapshot snapshot, List<String> errors, List<String> warnings) {
        public Validation {
            errors = errors == null ? List.of() : List.copyOf(errors);
            warnings = warnings == null ? List.of() : List.copyOf(warnings);
        }
        public boolean valid() { return errors.isEmpty(); }
    }

    public static Validation validate() {
        ArrayList<String> errors = new ArrayList<>();
        ArrayList<String> warnings = new ArrayList<>();

        String family = System.getProperty("kai.vehicle.detector.family", "yolox").trim().toLowerCase(Locale.ROOT);
        int inputW = intProp("kai.vehicle.detector.inputWidth", 640, errors);
        int inputH = intProp("kai.vehicle.detector.inputHeight", 640, errors);
        double confidence = doubleProp("kai.vehicle.detector.confidence", 0.25, errors);
        double nms = doubleProp("kai.vehicle.detector.nmsIou", 0.45, errors);
        String classIds = System.getProperty("kai.vehicle.detector.classIds", "1,2,3,5,7").trim();
        double cropPadding = doubleProp("kai.vehicle.search.cropPadding", 0.05, errors);
        int decoderInterval = intProp("kai.vehicle.video.decoderIntervalMs", 250, errors);
        int maxStoredHits = intProp("kai.vehicle.video.maxStoredHits", 1000, errors);
        int maxTrackBoxes = intProp("kai.vehicle.video.maxTrackBoxes", 1000, errors);
        int zoneHits = intProp("kai.vehicle.zone.maxGlobalHits", 2000, errors);
        int zoneTracks = intProp("kai.vehicle.zone.maxGlobalTracks", 1000, errors);
        int indexResults = intProp("kai.vehicle.index.maxResults", 1000, errors);
        boolean strictModel = boolProp("kai.vehicle.index.strictModel", true, errors);
        int routeCandidates = intProp("kai.vehicle.route.maxVisualCandidates", 200, errors);
        int routeMaxRoutes = intProp("kai.vehicle.route.maxRoutes", 50, errors);
        int routeBeam = intProp("kai.vehicle.route.beamWidth", 200, errors);
        int routeHops = intProp("kai.vehicle.route.maxHops", 6, errors);
        double routeSpeed = doubleProp("kai.vehicle.route.maxSpeedKmh", 180.0, errors);
        long routeTransition = longProp("kai.vehicle.route.maxTransitionSeconds", 3600L, errors);
        double visualWeight = doubleProp("kai.vehicle.route.visualWeight", 0.75, errors);
        double transitionWeight = doubleProp("kai.vehicle.route.transitionWeight", 0.25, errors);
        boolean sameZone = boolProp("kai.vehicle.route.sameZoneOnly", true, errors);

        if (!"yolox".equals(family)) errors.add("kai.vehicle.detector.family must be yolox for the commercial product route");
        if (inputW < 64 || inputW > 4096 || inputH < 64 || inputH > 4096)
            errors.add("vehicle detector input size must be within 64..4096");
        if (!(confidence >= 0.0 && confidence <= 1.0)) errors.add("kai.vehicle.detector.confidence must be within 0..1");
        if (!(nms >= 0.0 && nms <= 1.0)) errors.add("kai.vehicle.detector.nmsIou must be within 0..1");
        double crossClassNms = doubleProp("kai.vehicle.detector.crossClassNmsIou", 0.70, errors);
        int reidBatch = intProp("kai.vehicle.reid.pth.batch", 4, errors);
        int searchBatch = intProp("kai.vehicle.search.reidBatch", reidBatch, errors);
        if (!(crossClassNms >= 0.0 && crossClassNms <= 1.0)) errors.add("kai.vehicle.detector.crossClassNmsIou must be within 0..1");
        if (reidBatch < 1 || reidBatch > 8) errors.add("kai.vehicle.reid.pth.batch must be within 1..8");
        if (searchBatch < 1 || searchBatch > 8) errors.add("kai.vehicle.search.reidBatch must be within 1..8");
        double colorRelative = doubleProp("kai.vehicle.search.colorPrefilter.relativeThreshold", 0.65, errors);
        int colorSafetyTopK = intProp("kai.vehicle.search.colorPrefilter.safetyTopK", 6, errors);
        double colorMinReliability = doubleProp("kai.vehicle.search.colorPrefilter.minProbeReliability", 0.20, errors);
        double colorInset = doubleProp("kai.vehicle.search.colorPrefilter.regionInset", 0.08, errors);
        boolProp("kai.vehicle.search.colorPrefilter.enabled", true, errors);
        if (!(colorRelative >= 0.0 && colorRelative <= 1.0)) errors.add("kai.vehicle.search.colorPrefilter.relativeThreshold must be within 0..1");
        if (colorSafetyTopK < 1 || colorSafetyTopK > 1000) errors.add("kai.vehicle.search.colorPrefilter.safetyTopK must be within 1..1000");
        if (!(colorMinReliability >= 0.0 && colorMinReliability <= 1.0)) errors.add("kai.vehicle.search.colorPrefilter.minProbeReliability must be within 0..1");
        if (!(colorInset >= 0.0 && colorInset <= 0.35)) errors.add("kai.vehicle.search.colorPrefilter.regionInset must be within 0..0.35");

        // V6.32.0 ANPR geometric normalization / best-frame quality selection.
        boolProp("kai.vehicle.anpr.geometry.enabled", true, errors);
        boolProp("kai.vehicle.anpr.geometry.contrast", true, errors);
        boolProp("kai.vehicle.anpr.geometry.perspective", true, errors);
        boolProp("kai.vehicle.anpr.geometry.sharpen", true, errors);
        double geomDeskew = doubleProp("kai.vehicle.anpr.geometry.maxDeskewDegrees", 12.0, errors);
        double geomStep = doubleProp("kai.vehicle.anpr.geometry.deskewStepDegrees", 1.0, errors);
        double geomCompression = doubleProp("kai.vehicle.anpr.geometry.maxSideCompression", 0.16, errors);
        double geomGain = doubleProp("kai.vehicle.anpr.geometry.minTransformGain", 1.035, errors);
        int geomTargetH = intProp("kai.vehicle.anpr.geometry.targetHeight", 64, errors);
        int geomMaxW = intProp("kai.vehicle.anpr.geometry.maxTargetWidth", 512, errors);
        double geomBlur = doubleProp("kai.vehicle.anpr.geometry.blurSharpenThreshold", 0.58, errors);
        boolProp("kai.vehicle.index.anpr.bestFrame.enabled", true, errors);
        double bestFrameTemporal = doubleProp("kai.vehicle.index.anpr.bestFrame.temporalWeight", 0.22, errors);
        double bestFrameEarly = doubleProp("kai.vehicle.index.anpr.bestFrame.earlyStopQuality", 0.72, errors);
        if (!(geomDeskew >= 0.0 && geomDeskew <= 25.0)) errors.add("kai.vehicle.anpr.geometry.maxDeskewDegrees must be within 0..25");
        if (!(geomStep >= 0.25 && geomStep <= 5.0)) errors.add("kai.vehicle.anpr.geometry.deskewStepDegrees must be within 0.25..5");
        if (!(geomCompression >= 0.0 && geomCompression <= 0.25)) errors.add("kai.vehicle.anpr.geometry.maxSideCompression must be within 0..0.25");
        if (!(geomGain >= 1.0 && geomGain <= 1.50)) errors.add("kai.vehicle.anpr.geometry.minTransformGain must be within 1..1.50");
        if (geomTargetH < 24 || geomTargetH > 256) errors.add("kai.vehicle.anpr.geometry.targetHeight must be within 24..256");
        if (geomMaxW < 96 || geomMaxW > 2048) errors.add("kai.vehicle.anpr.geometry.maxTargetWidth must be within 96..2048");
        if (!(geomBlur >= 0.0 && geomBlur <= 1.0)) errors.add("kai.vehicle.anpr.geometry.blurSharpenThreshold must be within 0..1");
        if (!(bestFrameTemporal >= 0.0 && bestFrameTemporal <= 1.0)) errors.add("kai.vehicle.index.anpr.bestFrame.temporalWeight must be within 0..1");
        if (!(bestFrameEarly >= 0.0 && bestFrameEarly <= 1.0)) errors.add("kai.vehicle.index.anpr.bestFrame.earlyStopQuality must be within 0..1");

        // V6.32.0 persistent logical vehicle entity (KVEI v1).
        boolProp("kai.vehicle.entity.enabled", true, errors);
        double entityRelative = doubleProp("kai.vehicle.entity.relativeRankThreshold", 0.90, errors);
        double entityMerge = doubleProp("kai.vehicle.entity.minimumMergeCosine", 0.85, errors);
        int entityTracks = intProp("kai.vehicle.entity.maxTracks", 512, errors);
        int entityObservations = intProp("kai.vehicle.entity.maxObservations", 4096, errors);
        boolProp("kai.vehicle.entity.strictModel", true, errors);
        boolProp("kai.vehicle.entity.allowStrongSinglePlateMerge", false, errors);
        if (!(entityRelative > 0.0 && entityRelative <= 1.0)) errors.add("kai.vehicle.entity.relativeRankThreshold must be within (0,1]");
        if (!(entityMerge >= -1.0 && entityMerge <= 1.0)) errors.add("kai.vehicle.entity.minimumMergeCosine must be within [-1,1]");
        if (entityTracks < 1) errors.add("kai.vehicle.entity.maxTracks must be >= 1");
        if (entityObservations < 1) errors.add("kai.vehicle.entity.maxObservations must be >= 1");
        validateClassIds(classIds, errors);
        validateClassIds(System.getProperty("kai.vehicle.detector.crossClassNmsIds", "2,5,7"), errors);
        if (!(cropPadding >= 0.0 && cropPadding <= 0.50)) errors.add("kai.vehicle.search.cropPadding must be within 0..0.50");
        if (decoderInterval < 20) errors.add("kai.vehicle.video.decoderIntervalMs must be >= 20");
        if (maxStoredHits < 1 || maxTrackBoxes < 1 || zoneHits < 1 || zoneTracks < 1 || indexResults < 1)
            errors.add("Vehicle hit/track/index limits must be >= 1");
        if (routeCandidates < 2 || routeMaxRoutes < 1 || routeBeam < 2 || routeHops < 2)
            errors.add("Vehicle route candidate/beam/hop limits are invalid");
        if (!(routeSpeed > 0.0 && routeSpeed <= 1000.0)) errors.add("kai.vehicle.route.maxSpeedKmh must be within (0,1000]");
        if (routeTransition < 1L) errors.add("kai.vehicle.route.maxTransitionSeconds must be >= 1");
        if (visualWeight < 0.0 || transitionWeight < 0.0 || visualWeight + transitionWeight <= 0.0)
            errors.add("Vehicle route weights must be non-negative and sum to > 0");
        if (!strictModel) warnings.add("kai.vehicle.index.strictModel=false allows querying KVIX with a different Re-ID model; not recommended for production");
        if (!sameZone) warnings.add("kai.vehicle.route.sameZoneOnly=false enables cross-zone route candidates");

        Snapshot snapshot = new Snapshot(family, inputW, inputH, confidence, nms, classIds,
                cropPadding, decoderInterval, maxStoredHits, maxTrackBoxes, zoneHits, zoneTracks,
                indexResults, strictModel, routeCandidates, routeMaxRoutes, routeBeam, routeHops,
                routeSpeed, routeTransition, visualWeight, transitionWeight, sameZone);
        return new Validation(snapshot, errors, warnings);
    }

    public static Snapshot requireValid() {
        Validation v = validate();
        if (!v.valid()) throw new IllegalArgumentException("Invalid KAI Vehicle product configuration: " + String.join("; ", v.errors()));
        return v.snapshot();
    }

    private static void validateClassIds(String text, List<String> errors) {
        if (text == null || text.isBlank()) { errors.add("kai.vehicle.detector.classIds must not be blank"); return; }
        String[] parts = text.split(",");
        for (String part : parts) {
            try {
                int id = Integer.parseInt(part.trim());
                if (id < 0 || id > 100_000) throw new NumberFormatException();
            } catch (NumberFormatException ex) {
                errors.add("invalid kai.vehicle.detector.classIds entry: " + part.trim());
                return;
            }
        }
    }

    private static int intProp(String name, int def, List<String> errors) {
        String raw = System.getProperty(name);
        if (raw == null || raw.isBlank()) return def;
        try { return Integer.parseInt(raw.trim()); }
        catch (NumberFormatException ex) { errors.add(name + " is not a valid integer: " + raw); return def; }
    }

    private static long longProp(String name, long def, List<String> errors) {
        String raw = System.getProperty(name);
        if (raw == null || raw.isBlank()) return def;
        try { return Long.parseLong(raw.trim()); }
        catch (NumberFormatException ex) { errors.add(name + " is not a valid long: " + raw); return def; }
    }

    private static double doubleProp(String name, double def, List<String> errors) {
        String raw = System.getProperty(name);
        if (raw == null || raw.isBlank()) return def;
        try {
            double v = Double.parseDouble(raw.trim());
            if (!Double.isFinite(v)) throw new NumberFormatException();
            return v;
        } catch (NumberFormatException ex) { errors.add(name + " is not a finite number: " + raw); return def; }
    }

    private static boolean boolProp(String name, boolean def, List<String> errors) {
        String raw = System.getProperty(name);
        if (raw == null || raw.isBlank()) return def;
        if (raw.equalsIgnoreCase("true")) return true;
        if (raw.equalsIgnoreCase("false")) return false;
        errors.add(name + " must be true or false: " + raw);
        return def;
    }
}
