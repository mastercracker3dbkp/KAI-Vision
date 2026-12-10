package cl.mc3d.kai.vision;

import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * V6.32.0 cheap probe-aware visual prefilter executed after YOLOX and
 * before the expensive Vehicle Re-ID forward pass.
 *
 * <p>The filter is intentionally conservative. It uses a robust HSV colour
 * signature only to reduce the candidate set; identity is still decided by
 * Vehicle Re-ID. The best colour candidate is normalized to 1.0 and a
 * candidate is retained when it is within the configured relative colour
 * band OR is among the safety top-K. This prevents colour from becoming an
 * identity decision.</p>
 */
public final class KAIVehicleVisualPrefilter {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    private static final int HUE_BINS = 24;

    public record Config(boolean enabled,
                         float relativeColorThreshold,
                         int safetyTopK,
                         float minimumProbeReliability,
                         float regionInsetFraction) {
        public Config {
            relativeColorThreshold = clamp(relativeColorThreshold, 0f, 1f);
            safetyTopK = Math.max(1, safetyTopK);
            minimumProbeReliability = clamp(minimumProbeReliability, 0f, 1f);
            regionInsetFraction = clamp(regionInsetFraction, 0f, 0.35f);
        }
        public static Config defaults() {
            return new Config(
                    Boolean.parseBoolean(System.getProperty("kai.vehicle.search.colorPrefilter.enabled", "true")),
                    floatProp("kai.vehicle.search.colorPrefilter.relativeThreshold", 0.65f),
                    Math.max(1, Integer.getInteger("kai.vehicle.search.colorPrefilter.safetyTopK", 6)),
                    floatProp("kai.vehicle.search.colorPrefilter.minProbeReliability", 0.20f),
                    floatProp("kai.vehicle.search.colorPrefilter.regionInset", 0.08f));
        }
    }

    /** Compact normalized signature; no source pixels are retained. */
    public record Signature(float[] hueHistogram,
                            float blackFraction,
                            float grayFraction,
                            float whiteFraction,
                            float chromaticFraction,
                            float meanSaturation,
                            float meanValue,
                            float reliability,
                            long sampledPixels) {
        public Signature {
            if (hueHistogram == null || hueHistogram.length != HUE_BINS)
                throw new IllegalArgumentException("Vehicle colour signature requires " + HUE_BINS + " hue bins");
            hueHistogram = hueHistogram.clone();
            blackFraction = clamp01(blackFraction);
            grayFraction = clamp01(grayFraction);
            whiteFraction = clamp01(whiteFraction);
            chromaticFraction = clamp01(chromaticFraction);
            meanSaturation = clamp01(meanSaturation);
            meanValue = clamp01(meanValue);
            reliability = clamp01(reliability);
            sampledPixels = Math.max(0L, sampledPixels);
        }
        @Override public float[] hueHistogram() { return hueHistogram.clone(); }
    }

    public record ScoredDetection(KAIVehicleDetection detection,
                                  float colorSimilarity,
                                  float relativeColorScore,
                                  int colorRank,
                                  boolean keptByRelativeThreshold,
                                  boolean keptBySafetyTopK) {
        public ScoredDetection {
            Objects.requireNonNull(detection, "detection");
            colorSimilarity = clamp01(colorSimilarity);
            relativeColorScore = clamp01(relativeColorScore);
            colorRank = Math.max(1, colorRank);
        }
        public boolean selected() { return keptByRelativeThreshold || keptBySafetyTopK; }
    }

    public record Stats(boolean enabled,
                        boolean applied,
                        String bypassReason,
                        int detectedCandidates,
                        int selectedCandidates,
                        int filteredCandidates,
                        float bestColorSimilarity,
                        float relativeThreshold,
                        int safetyTopK,
                        float probeReliability,
                        double elapsedMs) {
        public Stats {
            bypassReason = bypassReason == null ? "" : bypassReason;
        }
    }

    public record Selection(List<ScoredDetection> selected,
                            List<ScoredDetection> rankedByColor,
                            Stats stats) {
        public Selection {
            selected = selected == null ? List.of() : List.copyOf(selected);
            rankedByColor = rankedByColor == null ? List.of() : List.copyOf(rankedByColor);
            Objects.requireNonNull(stats, "stats");
        }
    }

    private KAIVehicleVisualPrefilter() { }

    public static Signature signature(BufferedImage image) {
        Objects.requireNonNull(image, "image");
        Config cfg = Config.defaults();
        return signature(image, 0, 0, image.getWidth(), image.getHeight(), cfg.regionInsetFraction());
    }

    static Signature signature(BufferedImage image, int x, int y, int width, int height, float insetFraction) {
        Objects.requireNonNull(image, "image");
        if (width <= 0 || height <= 0) throw new IllegalArgumentException("Vehicle colour signature region is empty");
        int x1 = Math.max(0, x), y1 = Math.max(0, y);
        int x2 = Math.min(image.getWidth(), x + width), y2 = Math.min(image.getHeight(), y + height);
        if (x2 <= x1 || y2 <= y1) throw new IllegalArgumentException("Vehicle colour signature region is outside image");
        int insetX = Math.round((x2 - x1) * clamp(insetFraction, 0f, 0.35f));
        int insetY = Math.round((y2 - y1) * clamp(insetFraction, 0f, 0.35f));
        x1 = Math.min(x2 - 1, x1 + insetX); y1 = Math.min(y2 - 1, y1 + insetY);
        x2 = Math.max(x1 + 1, x2 - insetX); y2 = Math.max(y1 + 1, y2 - insetY);

        float[] hue = new float[HUE_BINS];
        double hueWeight = 0.0, satSum = 0.0, valueSum = 0.0;
        long n = 0, black = 0, gray = 0, white = 0, chroma = 0;
        // Adaptive sampling keeps the filter cheap for large crops while fully
        // sampling the small vehicle crops common in surveillance imagery.
        int area = Math.max(1, (x2 - x1) * (y2 - y1));
        int step = area > 160_000 ? 3 : area > 60_000 ? 2 : 1;
        for (int py = y1; py < y2; py += step) {
            for (int px = x1; px < x2; px += step) {
                int rgb = image.getRGB(px, py);
                float r = ((rgb >>> 16) & 255) / 255f;
                float g = ((rgb >>> 8) & 255) / 255f;
                float b = (rgb & 255) / 255f;
                float max = Math.max(r, Math.max(g, b));
                float min = Math.min(r, Math.min(g, b));
                float delta = max - min;
                float s = max <= 1e-8f ? 0f : delta / max;
                float v = max;
                satSum += s; valueSum += v; n++;

                if (v < 0.16f) { black++; continue; }
                if (s < 0.12f) {
                    if (v > 0.78f) white++; else gray++;
                    continue;
                }
                chroma++;
                float h;
                if (delta <= 1e-8f) h = 0f;
                else if (max == r) h = ((g - b) / delta) % 6f;
                else if (max == g) h = ((b - r) / delta) + 2f;
                else h = ((r - g) / delta) + 4f;
                h /= 6f;
                if (h < 0f) h += 1f;
                int bin = Math.min(HUE_BINS - 1, (int) (h * HUE_BINS));
                // Saturated mid-value pixels are most representative of paint.
                float weight = (0.20f + 0.80f * s) * (0.35f + 0.65f * (1f - Math.abs(v - 0.62f)));
                hue[bin] += 0.60f * weight;
                hue[(bin + HUE_BINS - 1) % HUE_BINS] += 0.20f * weight;
                hue[(bin + 1) % HUE_BINS] += 0.20f * weight;
                hueWeight += weight;
            }
        }
        if (n == 0) return new Signature(hue, 0, 0, 0, 0, 0, 0, 0, 0);
        if (hueWeight > 1e-12) {
            double norm = 0.0;
            for (float v : hue) norm += (double) v * v;
            norm = Math.sqrt(norm);
            if (norm > 1e-12) for (int i = 0; i < hue.length; i++) hue[i] /= (float) norm;
        }
        float inv = 1f / n;
        float blackF = black * inv, grayF = gray * inv, whiteF = white * inv, chromaF = chroma * inv;
        float meanS = (float) (satSum / n), meanV = (float) (valueSum / n);
        // A colourful probe is reliable through hue; an achromatic one remains
        // useful through black/gray/white proportions. Tiny samples are downweighted.
        float sampleReliability = Math.min(1f, n / 256f);
        float distributionReliability = Math.max(chromaF, blackF + grayF + whiteF);
        float reliability = clamp01(sampleReliability * (0.35f + 0.65f * distributionReliability));
        return new Signature(hue, blackF, grayF, whiteF, chromaF, meanS, meanV, reliability, n);
    }

    public static float colorSimilarity(Signature a, Signature b) {
        Objects.requireNonNull(a, "probe signature");
        Objects.requireNonNull(b, "candidate signature");
        float hueCos = 0f;
        float[] ah = a.hueHistogram, bh = b.hueHistogram;
        for (int i = 0; i < HUE_BINS; i++) hueCos += ah[i] * bh[i];
        hueCos = clamp01(hueCos);
        float achromatic = clamp01(1f - (Math.abs(a.blackFraction - b.blackFraction)
                + Math.abs(a.grayFraction - b.grayFraction)
                + Math.abs(a.whiteFraction - b.whiteFraction)) / 2f);
        float sat = clamp01(1f - Math.abs(a.meanSaturation - b.meanSaturation));
        float value = clamp01(1f - Math.abs(a.meanValue - b.meanValue));
        float chromaAgreement = clamp01(1f - Math.abs(a.chromaticFraction - b.chromaticFraction));

        float probeChroma = a.chromaticFraction;
        if (probeChroma >= 0.18f) {
            // Paint-colour probes: hue dominates but brightness is deliberately
            // low-weight so shadows/day-night shifts do not over-prune.
            return clamp01(0.70f * hueCos + 0.12f * sat + 0.08f * value
                    + 0.10f * chromaAgreement);
        }
        // Gray/white/black vehicles: hue is meaningless; use achromatic profile.
        return clamp01(0.62f * achromatic + 0.18f * value + 0.12f * sat + 0.08f * chromaAgreement);
    }

    public static Selection select(Signature probe, BufferedImage target, List<KAIVehicleDetection> detections) {
        return select(probe, target, detections, Config.defaults());
    }

    static Selection select(Signature probe, BufferedImage target, List<KAIVehicleDetection> detections, Config cfg) {
        Objects.requireNonNull(target, "target");
        detections = detections == null ? List.of() : List.copyOf(detections);
        cfg = cfg == null ? Config.defaults() : cfg;
        long t0 = System.nanoTime();
        if (detections.isEmpty()) return bypass(detections, cfg, probe, "NO_DETECTIONS", t0);
        if (!cfg.enabled()) return bypass(detections, cfg, probe, "DISABLED", t0);
        if (probe == null) return bypass(detections, cfg, null, "PROBE_SIGNATURE_UNAVAILABLE", t0);
        if (probe.reliability() < cfg.minimumProbeReliability())
            return bypass(detections, cfg, probe, "PROBE_SIGNATURE_LOW_RELIABILITY", t0);
        if (detections.size() <= cfg.safetyTopK())
            return bypass(detections, cfg, probe, "CANDIDATES_WITHIN_SAFETY_TOPK", t0);

        ArrayList<ScoredDetection> ranked = new ArrayList<>(detections.size());
        for (KAIVehicleDetection d : detections) {
            Signature candidate = signature(target, d.x(), d.y(), d.width(), d.height(), cfg.regionInsetFraction());
            float score = colorSimilarity(probe, candidate);
            ranked.add(new ScoredDetection(d, score, 0f, 1, false, false));
        }
        ranked.sort(Comparator
                .comparingDouble((ScoredDetection s) -> s.colorSimilarity()).reversed()
                .thenComparing(Comparator.comparingDouble((ScoredDetection s) -> s.detection().confidence()).reversed())
                .thenComparingInt(s -> s.detection().x())
                .thenComparingInt(s -> s.detection().y()));
        float best = ranked.isEmpty() ? 0f : ranked.get(0).colorSimilarity();
        ArrayList<ScoredDetection> rescored = new ArrayList<>(ranked.size());
        ArrayList<ScoredDetection> selected = new ArrayList<>();
        for (int i = 0; i < ranked.size(); i++) {
            ScoredDetection s = ranked.get(i);
            float relative = best > 1e-8f ? clamp01(s.colorSimilarity() / best) : 1f;
            boolean threshold = relative >= cfg.relativeColorThreshold();
            boolean safety = i < cfg.safetyTopK();
            ScoredDetection x = new ScoredDetection(s.detection(), s.colorSimilarity(), relative, i + 1, threshold, safety);
            rescored.add(x);
            if (x.selected()) selected.add(x);
        }
        // Embed in detector order to keep deterministic association with bbox/tracker
        // identity objects while ranking is still performed later by Re-ID.
        Map<KAIVehicleDetection, ScoredDetection> byDetection = new IdentityHashMap<>();
        for (ScoredDetection s : selected) byDetection.put(s.detection(), s);
        ArrayList<ScoredDetection> detectorOrder = new ArrayList<>(selected.size());
        for (KAIVehicleDetection d : detections) {
            ScoredDetection s = byDetection.get(d);
            if (s != null) detectorOrder.add(s);
        }
        Stats stats = new Stats(true, true, "", detections.size(), detectorOrder.size(),
                detections.size() - detectorOrder.size(), best, cfg.relativeColorThreshold(), cfg.safetyTopK(),
                probe.reliability(), (System.nanoTime() - t0) / 1e6);
        if (Boolean.parseBoolean(System.getProperty("kai.vehicle.search.colorPrefilter.trace", "false"))) {
            System.out.printf(Locale.ROOT,
                    "[KAI-VEHICLE-COLOR-PREFILTER] applied=true detected=%d selected=%d filtered=%d best=%.6f threshold=%.3f safetyTopK=%d probeReliability=%.3f ms=%.3f version=%s%n",
                    stats.detectedCandidates(), stats.selectedCandidates(), stats.filteredCandidates(), stats.bestColorSimilarity(),
                    stats.relativeThreshold(), stats.safetyTopK(), stats.probeReliability(), stats.elapsedMs(), BUILD);
        }
        return new Selection(detectorOrder, rescored, stats);
    }

    private static Selection bypass(List<KAIVehicleDetection> detections, Config cfg, Signature probe, String reason, long t0) {
        ArrayList<ScoredDetection> all = new ArrayList<>(detections.size());
        int i = 0;
        for (KAIVehicleDetection d : detections) all.add(new ScoredDetection(d, 1f, 1f, ++i, true, true));
        Stats stats = new Stats(cfg.enabled(), false, reason, detections.size(), detections.size(), 0,
                detections.isEmpty() ? 0f : 1f, cfg.relativeColorThreshold(), cfg.safetyTopK(),
                probe == null ? 0f : probe.reliability(), (System.nanoTime() - t0) / 1e6);
        return new Selection(all, all, stats);
    }

    private static float floatProp(String name, float def) {
        try {
            String raw = System.getProperty(name);
            if (raw == null || raw.isBlank()) return def;
            float v = Float.parseFloat(raw.trim());
            return Float.isFinite(v) ? v : def;
        } catch (RuntimeException ex) { return def; }
    }
    private static float clamp(float x, float lo, float hi) { return Math.max(lo, Math.min(hi, x)); }
    private static float clamp01(float x) { return clamp(x, 0f, 1f); }
}
