package cl.mc3d.kai.vision;

import cl.mc3d.kai.ocr.*;

import java.awt.*;
import java.awt.image.BufferedImage;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * V6.32.0 Vehicle/ANPR adapter over the general-purpose KAI OCR Core.
 *
 * The recognizer intentionally keeps evidence domains separate:
 *   - vehicle detector confidence identifies a vehicle region,
 *   - plate detector score identifies a plate-shaped region,
 *   - OCR confidence estimates the text reading for pixels in that region.
 *
 * It never invents a plate from Vehicle Re-ID.  If text cannot be read from the
 * actual pixels, {@link Observation#plateText()} is empty and textRead() is false.
 *
 * V6.32.0 preserves the unified OCR Core path and adds shared model residency across Console and Vehicle/ANPR.
 * Plate localization may still use the legacy detector, but recognition is delegated
 * to KAIOcrEngine with LICENSE_PLATE profile. The shared OCR Core follows CUDA-first
 * then CPU fallback. Classical Java OCR remains the final portable rescue only when
 * the shared OCR Core is unavailable or cannot produce usable pixel evidence.
 */
public final class KAIVehiclePlateRecognizer implements AutoCloseable {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final String BACKEND = "KAI_ANPR_VEHICLE_ADAPTER_OVER_OCR_CORE_V4";
    public static final String CLASSICAL_BACKEND = "KAI_CLASSICAL_ANPR_JAVA_V1";

    public record Config(int maxPlateCandidatesPerVehicle,
                         float minPlateDetectorScore,
                         float minOcrConfidence,
                         int minCharacters,
                         int maxCharacters,
                         String countryHint) {
        public Config {
            if (maxPlateCandidatesPerVehicle < 1 || maxPlateCandidatesPerVehicle > 32)
                throw new IllegalArgumentException("maxPlateCandidatesPerVehicle must be 1..32");
            if (!Float.isFinite(minPlateDetectorScore) || minPlateDetectorScore < 0f || minPlateDetectorScore > 1f)
                throw new IllegalArgumentException("minPlateDetectorScore must be 0..1");
            if (!Float.isFinite(minOcrConfidence) || minOcrConfidence < 0f || minOcrConfidence > 1f)
                throw new IllegalArgumentException("minOcrConfidence must be 0..1");
            if (minCharacters < 3 || maxCharacters < minCharacters || maxCharacters > 12)
                throw new IllegalArgumentException("invalid character limits");
            countryHint = countryHint == null ? "GENERIC" : countryHint.trim().toUpperCase(Locale.ROOT);
        }

        public static Config defaults() {
            return new Config(
                    Math.max(1, Math.min(32, Integer.getInteger("kai.vehicle.anpr.maxCandidates", 6))),
                    floatProp("kai.vehicle.anpr.minPlateScore", 0.34f),
                    floatProp("kai.vehicle.anpr.minOcrConfidence", 0.52f),
                    Math.max(3, Integer.getInteger("kai.vehicle.anpr.minCharacters", 5)),
                    Math.max(5, Integer.getInteger("kai.vehicle.anpr.maxCharacters", 8)),
                    System.getProperty("kai.vehicle.anpr.country", "CL"));
        }

        private static float floatProp(String name, float def) {
            String s = System.getProperty(name);
            if (s == null || s.isBlank()) return def;
            try { return Float.parseFloat(s.trim()); }
            catch (NumberFormatException e) { return def; }
        }
    }

    public record Observation(int vehicleIndex,
                              int x,
                              int y,
                              int width,
                              int height,
                              float plateDetectorScore,
                              String rawOcrText,
                              String plateText,
                              float plateConfidence,
                              String backend,
                              BufferedImage evidence) {
        public Observation {
            if (vehicleIndex < -1) throw new IllegalArgumentException("vehicleIndex");
            if (x < 0 || y < 0 || width <= 0 || height <= 0) throw new IllegalArgumentException("invalid bbox");
            if (!Float.isFinite(plateDetectorScore)) throw new IllegalArgumentException("plateDetectorScore");
            if (!Float.isFinite(plateConfidence)) throw new IllegalArgumentException("plateConfidence");
            rawOcrText = normalizePlateText(rawOcrText);
            plateText = normalizePlateText(plateText);
            backend = backend == null || backend.isBlank() ? CLASSICAL_BACKEND : backend;
            Objects.requireNonNull(evidence, "evidence");
        }
        public boolean textRead() { return !plateText.isBlank(); }
        public int x2() { return x + width; }
        public int y2() { return y + height; }
    }

    public record Result(List<Observation> observations,
                         int vehicleRegions,
                         int plateCandidates,
                         int readablePlates,
                         double elapsedMs,
                         String backend) {
        public Result {
            observations = observations == null ? List.of() : List.copyOf(observations);
            backend = backend == null || backend.isBlank() ? BACKEND : backend;
        }
        public Observation bestReadable() {
            return observations.stream().filter(Observation::textRead)
                    .max(Comparator.comparingDouble(Observation::plateConfidence)
                            .thenComparingDouble(Observation::plateDetectorScore)).orElse(null);
        }
    }

    private record Candidate(int x, int y, int w, int h, float score) { }
    private record Glyph(char c, float confidence) { }
    private record Ocr(String rawText, String text, float confidence, int characters) { }
    private record Component(int x, int y, int w, int h, int area) {
        int x2() { return x + w; }
        int y2() { return y + h; }
    }

    private static final int TEMPLATE_W = 24;
    private static final int TEMPLATE_H = 36;
    private static final Map<Character, List<boolean[]>> GLYPH_TEMPLATES = buildTemplates();

    private final Config config;
    /** Legacy neural component is detector-only in V6.32.0. */
    private final KAIPlateNeuralBackend neural;
    private final KAIPlateGeometryNormalizer geometry;
    private final KAIOcrRuntime ocrRuntime;

    public KAIVehiclePlateRecognizer() { this(Config.defaults(), (KAIOcrConfiguration) null); }
    public KAIVehiclePlateRecognizer(Config config) { this(config, (KAIOcrConfiguration) null); }
    /** Use an explicit general OCR Core configuration (normally the current console OCR configuration). */
    public KAIVehiclePlateRecognizer(Config config, KAIOcrConfiguration ocrConfiguration) {
        this(config, KAIPlateNeuralBackend.tryOpenDetectorOnly(),
                ocrConfiguration == null ? KAIOcrRuntime.openSavedShared() : KAIOcrRuntime.openShared(ocrConfiguration, "vehicle-anpr"),
                new KAIPlateGeometryNormalizer());
    }
    KAIVehiclePlateRecognizer(Config config, KAIPlateNeuralBackend neural) {
        this(config, neural, KAIOcrRuntime.openSavedShared(), new KAIPlateGeometryNormalizer());
    }
    KAIVehiclePlateRecognizer(Config config, KAIPlateNeuralBackend neural, KAIOcrRuntime ocrRuntime, KAIPlateGeometryNormalizer geometry) {
        this.config = Objects.requireNonNull(config, "config");
        this.neural = neural;
        this.ocrRuntime = ocrRuntime == null ? KAIOcrRuntime.openSavedShared() : ocrRuntime;
        this.geometry = Objects.requireNonNull(geometry, "geometry");
    }
    public Config config() { return config; }
    public KAIPlateNeuralBackend.Status neuralStatus() { return neural == null ? null : neural.status(); }
    public KAIOcrBackend.Status ocrCoreStatus() { return ocrRuntime.status(); }
    public boolean ocrCoreReady() { return ocrRuntime.ready(); }
    public String ocrCoreIdentity() { return ocrRuntime.identity(); }
    public KAIPlateGeometryNormalizer.Config geometryConfig() { return geometry.config(); }
    public String backendId() {
        String detector = neural != null && neural.detectorAvailable() ? neural.backendId() : "CLASSICAL_DETECTOR";
        String ocr = ocrRuntime.ready() ? "KAI_OCR_CORE/" + ocrRuntime.backendId() : CLASSICAL_BACKEND;
        return BACKEND + "[detector=" + detector + ",ocr=" + ocr + "]";
    }
    public String cacheIdentity() {
        return backendId() + "|detector=" + (neural == null ? "NONE" : neural.modelIdentity())
                + "|ocrCore=" + ocrRuntime.identity() + "|geometry=" + geometry.cacheIdentity() + "|config=" + config;
    }

    /** Recognize plates inside already detected vehicles, returning source-scene coordinates. */
    public Result recognizeScene(BufferedImage scene, List<KAIVehicleDetection> vehicles) {
        Objects.requireNonNull(scene, "scene");
        List<KAIVehicleDetection> safe = vehicles == null ? List.of() : vehicles;
        long t0 = System.nanoTime();
        ArrayList<Observation> all = new ArrayList<>();
        int candidates = 0;
        for (int i = 0; i < safe.size(); i++) {
            KAIVehicleDetection d = safe.get(i);
            int x1 = clamp(d.x(), 0, scene.getWidth() - 1);
            int y1 = clamp(d.y(), 0, scene.getHeight() - 1);
            int x2 = clamp(d.x2(), x1 + 1, scene.getWidth());
            int y2 = clamp(d.y2(), y1 + 1, scene.getHeight());
            BufferedImage crop = copyCrop(scene, x1, y1, x2 - x1, y2 - y1);
            Recognition rr = recognizeVehicleInternal(crop, i, x1, y1);
            candidates += rr.candidates;
            all.addAll(rr.observations);
        }
        all.sort(Comparator.comparing((Observation o) -> !o.textRead())
                .thenComparing(Comparator.comparingDouble(Observation::plateConfidence).reversed())
                .thenComparing(Comparator.comparingDouble(Observation::plateDetectorScore).reversed()));
        int readable = (int) all.stream().filter(Observation::textRead).count();
        return new Result(all, safe.size(), candidates, readable, (System.nanoTime() - t0) / 1e6, backendId());
    }

    /** Recognize a plate when the supplied image is itself a vehicle crop. */
    public Result recognizeVehicle(BufferedImage vehicleCrop) {
        Objects.requireNonNull(vehicleCrop, "vehicleCrop");
        long t0 = System.nanoTime();
        Recognition rr = recognizeVehicleInternal(vehicleCrop, -1, 0, 0);
        int readable = (int) rr.observations.stream().filter(Observation::textRead).count();
        return new Result(rr.observations, 1, rr.candidates, readable, (System.nanoTime() - t0) / 1e6, backendId());
    }

    private record Recognition(List<Observation> observations, int candidates) { }

    private Recognition recognizeVehicleInternal(BufferedImage image, int vehicleIndex, int offsetX, int offsetY) {
        if (image.getWidth() < 24 || image.getHeight() < 16) return new Recognition(List.of(), 0);

        List<Candidate> candidates = List.of();
        boolean neuralDetectorUsed = false;
        String detectorBackend = "CLASSICAL_DETECTOR";
        if (neural != null && neural.detectorAvailable()) {
            try {
                List<KAIPlateNeuralBackend.PlateDetection> detected = neural.detect(image, config.maxPlateCandidatesPerVehicle);
                if (!detected.isEmpty()) {
                    ArrayList<Candidate> nc = new ArrayList<>(detected.size());
                    for (KAIPlateNeuralBackend.PlateDetection d : detected)
                        nc.add(new Candidate(d.x(), d.y(), d.width(), d.height(), d.confidence()));
                    candidates = List.copyOf(nc);
                    neuralDetectorUsed = true;
                    detectorBackend = detected.get(0).backend();
                }
            } catch (Throwable t) {
                System.out.println("[KAI-ANPR-NEURAL] detectorFallback=CLASSICAL reason=" + oneLine(t));
            }
        }
        if (candidates.isEmpty()) {
            int[] gray = gray(image);
            int w = image.getWidth(), h = image.getHeight();
            int[] edge = sobel(gray, w, h);
            Integral gi = new Integral(gray, w, h);
            Integral ei = new Integral(edge, w, h);
            candidates = proposeCandidates(gi, ei, w, h);
        }

        ArrayList<Observation> out = new ArrayList<>();
        for (Candidate c : candidates) {
            Candidate ec = expandCandidate(c, image.getWidth(), image.getHeight());
            BufferedImage plate = copyCrop(image, ec.x, ec.y, ec.w, ec.h);
            KAIPlateGeometryNormalizer.Result geom = geometry.normalize(plate);
            BufferedImage ocrPlate = geom.image();
            Ocr selected = null;
            String ocrBackend = "CLASSICAL_OCR";
            if (Boolean.parseBoolean(System.getProperty("kai.vehicle.anpr.ocrCore.enabled", "true")) && ocrRuntime.ready()) {
                try {
                    Ocr core = ocrCore(ocrPlate);
                    if (core != null) {
                        selected = core;
                        ocrBackend = "KAI_OCR_CORE/" + ocrRuntime.backendId();
                    }
                    // Geometry remains a reversible OCR aid. If it produces an
                    // incomplete/weak read, retry the original pixels through the
                    // same shared OCR Core and keep the stronger pixel reading.
                    boolean retryRawCore = geometry.config().enabled() && selected != null &&
                            (selected.characters < config.minCharacters || selected.confidence < config.minOcrConfidence ||
                             ("CL".equals(config.countryHint) && selected.text.length() != 6));
                    if (retryRawCore) {
                        Ocr rawCore = ocrCore(plate);
                        Ocr better = betterOcr(selected, rawCore);
                        if (rawCore != null && better == rawCore) {
                            selected = rawCore;
                            ocrBackend = "KAI_OCR_CORE/" + ocrRuntime.backendId() + "/RAW_GEOMETRY_GUARD";
                        }
                    }
                    boolean rescue = Boolean.parseBoolean(System.getProperty("kai.vehicle.anpr.ocrCore.classicalRescue", "true"));
                    if (rescue && (selected == null || selected.characters < config.minCharacters || selected.confidence < config.minOcrConfidence)) {
                        Ocr classical = betterOcr(ocr(plate), ocr(ocrPlate));
                        Ocr better = betterOcr(selected, classical);
                        if (classical != null && better == classical) {
                            selected = classical;
                            ocrBackend = "CLASSICAL_OCR_RESCUE_AFTER_OCR_CORE";
                        }
                    }
                } catch (Throwable t) {
                    System.out.println("[KAI-ANPR-OCR-CORE] fallback=CLASSICAL reason=" + oneLine(t));
                }
            }
            if (selected == null) selected = betterOcr(ocr(plate), ocr(ocrPlate));
            Ocr ocr = selected;
            String text = ocr.confidence >= config.minOcrConfidence && ocr.characters >= config.minCharacters
                    ? ocr.text : "";
            String route = (neuralDetectorUsed ? detectorBackend : "CLASSICAL_DETECTOR") + "+" + ocrBackend + "+" + geom.routeTag();
            out.add(new Observation(vehicleIndex, offsetX + ec.x, offsetY + ec.y, ec.w, ec.h,
                    c.score, ocr.rawText, text, text.isBlank() ? ocr.confidence : Math.min(1f, ocr.confidence), route, plate));
        }
        out.sort(Comparator.comparing((Observation o) -> !o.textRead())
                .thenComparing(Comparator.comparingDouble(Observation::plateConfidence).reversed())
                .thenComparing(Comparator.comparingDouble(Observation::plateDetectorScore).reversed()));
        return new Recognition(List.copyOf(out), candidates.size());
    }

    /** Convert the general-purpose OCR Core result into the plate adapter's evidence contract. */
    private Ocr ocrCore(BufferedImage plate) {
        KAIOcrResult result = ocrRuntime.engine().recognize(plate, KAIOcrProfile.LICENSE_PLATE);
        Ocr best = null;
        StringBuilder combined = new StringBuilder();
        double weighted = 0.0;
        int weightedChars = 0;
        for (KAIOcrRegion region : result.regions()) {
            String normalized = normalizePlateText(region.text());
            if (normalized.isBlank()) continue;
            Ocr one = applyFormatPrior(new Ocr(normalized, normalized, region.confidence(), normalized.length()));
            best = betterOcr(best, one);
            combined.append(normalized);
            weighted += region.confidence() * normalized.length();
            weightedChars += normalized.length();
        }
        if (combined.length() > 0) {
            String raw = combined.toString();
            float confidence = weightedChars == 0 ? 0f : (float) (weighted / weightedChars);
            Ocr joined = applyFormatPrior(new Ocr(raw, raw, confidence, raw.length()));
            best = betterOcr(best, joined);
        }
        if (best != null) {
            System.out.printf(Locale.ROOT,
                    "[KAI-ANPR-OCR-CORE] profile=LICENSE_PLATE backend=%s route=%s regions=%d text=%s confidence=%.6f total.ms=%.3f policy=CUDA_FIRST_CPU_FALLBACK build=%s%n",
                    result.backend(), result.executionRoute(), result.regions().size(),
                    best.text.isBlank() ? "<NONE>" : best.text, best.confidence, result.totalMs(), BUILD);
        }
        return best;
    }

    private List<Candidate> proposeCandidates(Integral gray, Integral edge, int w, int h) {
        ArrayList<Candidate> raw = new ArrayList<>();
        double[] widthFracs = {0.24, 0.31, 0.38, 0.46, 0.55, 0.66, 0.76};
        double[] ratios = {2.2, 2.7, 3.2, 3.8, 4.5, 5.2};
        for (double wf : widthFracs) {
            int ww = Math.max(20, (int) Math.round(w * wf));
            if (ww >= w) continue;
            for (double ratio : ratios) {
                int hh = Math.max(8, (int) Math.round(ww / ratio));
                if (hh >= h || hh < Math.max(8, h / 18)) continue;
                int stepX = Math.max(2, ww / 10);
                int stepY = Math.max(2, hh / 4);
                for (int y = Math.max(0, (int)(h * 0.22)); y + hh <= h; y += stepY) {
                    for (int x = 0; x + ww <= w; x += stepX) {
                        int n = ww * hh;
                        double mean = gray.sum(x, y, ww, hh) / n;
                        double mean2 = gray.sumSq(x, y, ww, hh) / n;
                        double std = Math.sqrt(Math.max(0.0, mean2 - mean * mean));
                        double edgeMean = edge.sum(x, y, ww, hh) / (n * 255.0);

                        // Plates typically combine text-edge density, local contrast and a compact horizontal aspect.
                        double edgeScore = triangular(edgeMean, 0.07, 0.22, 0.48);
                        double contrastScore = clamp01((std - 18.0) / 52.0);
                        double brightnessScore = clamp01((mean - 45.0) / 145.0); // weak prior; dark plates can still pass via edges/contrast.
                        double cy = (y + hh * 0.5) / Math.max(1.0, h);
                        double lowerScore = clamp01((cy - 0.28) / 0.52);
                        double score = 0.43 * edgeScore + 0.29 * contrastScore + 0.12 * brightnessScore + 0.16 * lowerScore;
                        if (score >= config.minPlateDetectorScore) raw.add(new Candidate(x, y, ww, hh, (float) score));
                    }
                }
            }
        }
        raw.sort(Comparator.comparingDouble((Candidate c) -> c.score).reversed());
        ArrayList<Candidate> kept = new ArrayList<>();
        for (Candidate c : raw) {
            boolean overlap = false;
            for (Candidate k : kept) if (iou(c, k) > 0.45) { overlap = true; break; }
            if (!overlap) kept.add(c);
            if (kept.size() >= config.maxPlateCandidatesPerVehicle) break;
        }
        return List.copyOf(kept);
    }


    /** Add context around an edge-dense proposal because the strongest edge window often covers only the glyph run. */
    private static Candidate expandCandidate(Candidate c,int imageW,int imageH){
        int px=Math.max(3,Math.round(c.w*0.34f));
        int py=Math.max(2,Math.round(c.h*0.12f));
        int x1=Math.max(0,c.x-px), y1=Math.max(0,c.y-py);
        int x2=Math.min(imageW,c.x+c.w+px), y2=Math.min(imageH,c.y+c.h+py);
        return new Candidate(x1,y1,Math.max(1,x2-x1),Math.max(1,y2-y1),c.score);
    }

    private Ocr ocr(BufferedImage plate) {
        int w = plate.getWidth(), h = plate.getHeight();
        if (w < 16 || h < 8) return new Ocr("", "", 0f, 0);
        int[] g = gray(plate);
        int threshold = otsu(g);
        Ocr dark = ocrBinary(g, w, h, threshold, true);
        Ocr light = ocrBinary(g, w, h, threshold, false);
        Ocr best = dark.confidence >= light.confidence ? dark : light;
        return applyFormatPrior(best);
    }

    private Ocr ocrBinary(int[] gray, int w, int h, int threshold, boolean darkInk) {
        boolean[] ink = new boolean[w * h];
        for (int i = 0; i < ink.length; i++) ink[i] = darkInk ? gray[i] < threshold : gray[i] > threshold;
        // suppress a likely plate border so it does not become one giant component.
        int borderX = Math.max(1, w / 40), borderY = Math.max(1, h / 14);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
            if (x < borderX || x >= w - borderX || y < borderY || y >= h - borderY) ink[y*w+x] = false;

        List<Component> comps = components(ink, w, h);
        ArrayList<Component> chars = new ArrayList<>();
        for (Component c : comps) {
            double rh = c.h / (double) h;
            double rw = c.w / (double) w;
            double fill = c.area / (double) Math.max(1, c.w*c.h);
            if (rh >= 0.34 && rh <= 0.94 && rw >= 0.009 && rw <= 0.29 && fill >= 0.05 && fill <= 0.90)
                chars.add(c);
        }
        if (chars.size() < config.minCharacters) return new Ocr("", "", 0f, chars.size());

        // Keep one aligned text row and at most maxCharacters components.
        chars.sort(Comparator.comparingInt(Component::x));
        double medianH = chars.stream().mapToInt(Component::h).sorted().skip(chars.size()/2).findFirst().orElse(h/2);
        double medianCy = chars.stream().mapToDouble(c -> c.y + c.h*0.5).sorted().skip(chars.size()/2).findFirst().orElse(h/2.0);
        chars.removeIf(c -> Math.abs((c.y+c.h*0.5)-medianCy) > Math.max(3.0, medianH*0.40) || c.h < medianH*0.56);
        if (chars.size() > config.maxCharacters) {
            ArrayList<Component> byQuality = new ArrayList<>(chars);
            byQuality.sort(Comparator.comparingDouble((Component c) -> componentQuality(c, h)).reversed());
            byQuality = new ArrayList<>(byQuality.subList(0, config.maxCharacters));
            byQuality.sort(Comparator.comparingInt(Component::x));
            chars = byQuality;
        }
        if (chars.size() < config.minCharacters || chars.size() > config.maxCharacters) return new Ocr("", "", 0f, chars.size());

        StringBuilder text = new StringBuilder(chars.size());
        float sum = 0f;
        for (Component c : chars) {
            boolean[] normalized = normalizeGlyph(ink, w, h, c);
            Glyph g = recognizeGlyph(normalized, null);
            text.append(g.c);
            sum += g.confidence;
        }
        float avg = sum / Math.max(1, chars.size());
        // Segmentation quality: aligned height and reasonable horizontal coverage.
        int x1 = chars.get(0).x, x2 = chars.get(chars.size()-1).x2();
        float coverage = (x2-x1) / (float)Math.max(1,w);
        float layout = (float) triangular(coverage, 0.34, 0.69, 0.96);
        String raw=text.toString();
        return new Ocr(raw, raw, clamp01f(avg * (0.72f + 0.28f*layout)), chars.size());
    }

    private Ocr betterOcr(Ocr a, Ocr b) {
        if (a == null) return b;
        if (b == null) return a;
        double sa = ocrPreferenceScore(a), sb = ocrPreferenceScore(b);
        return sb > sa ? b : a;
    }

    private double ocrPreferenceScore(Ocr o) {
        if (o == null) return -1e9;
        double score = o.confidence;
        boolean validLength = o.characters >= config.minCharacters && o.characters <= config.maxCharacters;
        if (validLength) score += 0.12;
        if ("CL".equals(config.countryHint)) {
            // Both current and legacy Chilean private-vehicle formats are six
            // characters. Favor completeness enough that geometry cannot turn a
            // clean six-character read into a higher-confidence five-character one.
            if (o.text.length() == 6) score += 0.18;
            else score -= Math.min(0.18, Math.abs(o.text.length() - 6) * 0.06);
        } else {
            score += Math.min(0.08, o.characters * 0.01);
        }
        return score;
    }

    private Ocr applyFormatPrior(Ocr input) {
        if (input.text.isBlank()) return input;
        String country = config.countryHint;
        if (!"CL".equals(country) || input.text.length() != 6) return input;
        // Chile: current 4 letters + 2 digits; older/common 2 letters + 4 digits.
        String a = coercePattern(input.text, "LLLLDD");
        String b = coercePattern(input.text, "LLDDDD");
        int costA = coercionCost(input.text, a), costB = coercionCost(input.text, b);
        String selected = costA <= costB ? a : b;
        float penalty = 1f - Math.min(0.24f, Math.min(costA,costB)*0.04f);
        return new Ocr(input.rawText, selected, input.confidence * penalty, input.characters);
    }

    private static String coercePattern(String s, String pattern) {
        StringBuilder b = new StringBuilder(s.length());
        for (int i=0;i<s.length();i++) b.append(pattern.charAt(i)=='L' ? asLetter(s.charAt(i)) : asDigit(s.charAt(i)));
        return b.toString();
    }
    private static int coercionCost(String a,String b){int c=0;for(int i=0;i<Math.min(a.length(),b.length());i++)if(a.charAt(i)!=b.charAt(i))c++;return c;}
    private static char asLetter(char c) { return switch(c){case '0'->'O';case '1'->'I';case '2'->'Z';case '5'->'S';case '6'->'G';case '8'->'B';default->Character.isLetter(c)?c:'A';}; }
    private static char asDigit(char c) { return switch(c){case 'O','Q','D'->'0';case 'I','L'->'1';case 'Z'->'2';case 'S'->'5';case 'G'->'6';case 'B'->'8';default->Character.isDigit(c)?c:'0';}; }

    private static Glyph recognizeGlyph(boolean[] glyph, CharacterClass clazz) {
        char best='?'; double bestScore=-1, second=-1;
        for (var e : GLYPH_TEMPLATES.entrySet()) {
            char c=e.getKey();
            if(clazz==CharacterClass.LETTER&&!Character.isLetter(c))continue;
            if(clazz==CharacterClass.DIGIT&&!Character.isDigit(c))continue;
            double local=-1;
            for(boolean[] t:e.getValue()) local=Math.max(local,similarity(glyph,t));
            if(local>bestScore){second=bestScore;bestScore=local;best=c;}else if(local>second)second=local;
        }
        double margin=Math.max(0,bestScore-second);
        float conf=(float)clamp01(0.82*bestScore+0.18*Math.min(1.0,margin*4.0));
        return new Glyph(best,conf);
    }
    private enum CharacterClass { LETTER, DIGIT }

    private static double similarity(boolean[] a, boolean[] b) {
        int same=0, union=0, inter=0;
        for(int i=0;i<a.length;i++){
            if(a[i]==b[i])same++;
            if(a[i]||b[i])union++;
            if(a[i]&&b[i])inter++;
        }
        double hamming=same/(double)a.length;
        double iou=union==0?0:inter/(double)union;
        return 0.60*hamming+0.40*iou;
    }

    private static Map<Character,List<boolean[]>> buildTemplates() {
        Map<Character,List<boolean[]>> out=new LinkedHashMap<>();
        String chars="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        String[] families={"SansSerif","Dialog","Monospaced"};
        int[] styles={Font.PLAIN,Font.BOLD};
        for(char c:chars.toCharArray()){
            ArrayList<boolean[]> variants=new ArrayList<>();
            for(String family:families)for(int style:styles)variants.add(renderGlyph(c,new Font(family,style,56)));
            out.put(c,List.copyOf(variants));
        }
        return Map.copyOf(out);
    }

    private static boolean[] renderGlyph(char c, Font font) {
        int w=72,h=84;
        BufferedImage im=new BufferedImage(w,h,BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g=im.createGraphics();
        try{
            g.setColor(Color.WHITE);g.fillRect(0,0,w,h);g.setColor(Color.BLACK);g.setFont(font);
            g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
            FontMetrics fm=g.getFontMetrics();int x=(w-fm.charWidth(c))/2;int y=(h-fm.getHeight())/2+fm.getAscent();g.drawString(String.valueOf(c),x,y);
        }finally{g.dispose();}
        int[] gray=gray(im);boolean[] ink=new boolean[w*h];for(int i=0;i<ink.length;i++)ink[i]=gray[i]<170;
        Component bb=bounds(ink,w,h);if(bb==null)return new boolean[TEMPLATE_W*TEMPLATE_H];
        return resizeBinary(ink,w,h,bb,TEMPLATE_W,TEMPLATE_H);
    }

    private static boolean[] normalizeGlyph(boolean[] ink,int w,int h,Component c){return resizeBinary(ink,w,h,c,TEMPLATE_W,TEMPLATE_H);}
    private static boolean[] resizeBinary(boolean[] src,int sw,int sh,Component c,int dw,int dh){
        boolean[] out=new boolean[dw*dh];
        for(int y=0;y<dh;y++)for(int x=0;x<dw;x++){
            double sx=c.x+(x+0.5)*c.w/dw, sy=c.y+(y+0.5)*c.h/dh;
            int ix=clamp((int)sx,0,sw-1),iy=clamp((int)sy,0,sh-1);out[y*dw+x]=src[iy*sw+ix];
        }
        return out;
    }

    private static List<Component> components(boolean[] ink,int w,int h){
        boolean[] seen=new boolean[ink.length];ArrayList<Component> out=new ArrayList<>();ArrayDeque<Integer> q=new ArrayDeque<>();
        for(int i=0;i<ink.length;i++)if(ink[i]&&!seen[i]){
            seen[i]=true;q.add(i);int minX=w,minY=h,maxX=-1,maxY=-1,area=0;
            while(!q.isEmpty()){
                int p=q.removeFirst(),x=p%w,y=p/w;area++;minX=Math.min(minX,x);maxX=Math.max(maxX,x);minY=Math.min(minY,y);maxY=Math.max(maxY,y);
                if(x>0)push(p-1,ink,seen,q);if(x+1<w)push(p+1,ink,seen,q);if(y>0)push(p-w,ink,seen,q);if(y+1<h)push(p+w,ink,seen,q);
            }
            out.add(new Component(minX,minY,maxX-minX+1,maxY-minY+1,area));
        }
        return out;
    }
    private static void push(int p,boolean[]ink,boolean[]seen,ArrayDeque<Integer>q){if(ink[p]&&!seen[p]){seen[p]=true;q.addLast(p);}}
    private static Component bounds(boolean[] ink,int w,int h){int minX=w,minY=h,maxX=-1,maxY=-1,a=0;for(int y=0;y<h;y++)for(int x=0;x<w;x++)if(ink[y*w+x]){a++;minX=Math.min(minX,x);maxX=Math.max(maxX,x);minY=Math.min(minY,y);maxY=Math.max(maxY,y);}return a==0?null:new Component(minX,minY,maxX-minX+1,maxY-minY+1,a);}

    private static int[] gray(BufferedImage image){int w=image.getWidth(),h=image.getHeight();int[] out=new int[w*h];for(int y=0;y<h;y++)for(int x=0;x<w;x++){int rgb=image.getRGB(x,y);int r=(rgb>>>16)&255,g=(rgb>>>8)&255,b=rgb&255;out[y*w+x]=(77*r+150*g+29*b)>>8;}return out;}
    private static int[] sobel(int[]g,int w,int h){int[]e=new int[w*h];for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){int a=(y-1)*w+x-1,b=(y-1)*w+x,c=(y-1)*w+x+1,d=y*w+x-1,f=y*w+x+1,gg=(y+1)*w+x-1,hh=(y+1)*w+x,ii=(y+1)*w+x+1;int gx=-g[a]+g[c]-2*g[d]+2*g[f]-g[gg]+g[ii];int gy=-g[a]-2*g[b]-g[c]+g[gg]+2*g[hh]+g[ii];e[y*w+x]=Math.min(255,(Math.abs(gx)+Math.abs(gy))/4);}return e;}
    private static int otsu(int[]g){int[]hist=new int[256];for(int v:g)hist[clamp(v,0,255)]++;int total=g.length;long sum=0;for(int i=0;i<256;i++)sum+=(long)i*hist[i];long sumB=0;int wB=0;double best=-1;int th=127;for(int t=0;t<256;t++){wB+=hist[t];if(wB==0)continue;int wF=total-wB;if(wF==0)break;sumB+=(long)t*hist[t];double mB=sumB/(double)wB,mF=(sum-sumB)/(double)wF;double between=(double)wB*wF*(mB-mF)*(mB-mF);if(between>best){best=between;th=t;}}return th;}

    private static final class Integral {
        private final int w; private final long[] s,sq;
        Integral(int[]v,int w,int h){this.w=w+1;s=new long[(w+1)*(h+1)];sq=new long[s.length];for(int y=1;y<=h;y++){long rs=0,rq=0;for(int x=1;x<=w;x++){int z=v[(y-1)*w+x-1];rs+=z;rq+=(long)z*z;int p=y*this.w+x;s[p]=s[p-this.w]+rs;sq[p]=sq[p-this.w]+rq;}}}
        long sum(int x,int y,int ww,int hh){return rect(s,x,y,ww,hh);} long sumSq(int x,int y,int ww,int hh){return rect(sq,x,y,ww,hh);} private long rect(long[]a,int x,int y,int ww,int hh){int x2=x+ww,y2=y+hh;return a[y2*w+x2]-a[y*w+x2]-a[y2*w+x]+a[y*w+x];}
    }

    private static double componentQuality(Component c,int h){return c.h/(double)Math.max(1,h)+Math.min(0.3,c.area/(double)Math.max(1,c.w*c.h));}
    private static double triangular(double x,double lo,double mid,double hi){if(x<=lo||x>=hi)return 0;if(x<=mid)return(x-lo)/(mid-lo);return(hi-x)/(hi-mid);}
    private static double iou(Candidate a,Candidate b){int x1=Math.max(a.x,b.x),y1=Math.max(a.y,b.y),x2=Math.min(a.x+a.w,b.x+b.w),y2=Math.min(a.y+a.h,b.y+b.h);int iw=Math.max(0,x2-x1),ih=Math.max(0,y2-y1);double inter=(double)iw*ih,uni=(double)a.w*a.h+(double)b.w*b.h-inter;return uni<=0?0:inter/uni;}
    private static BufferedImage copyCrop(BufferedImage src,int x,int y,int w,int h){BufferedImage out=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);Graphics2D g=out.createGraphics();try{g.drawImage(src,0,0,w,h,x,y,x+w,y+h,null);}finally{g.dispose();}return out;}
    private static int clamp(int v,int lo,int hi){return Math.max(lo,Math.min(hi,v));}
    private static double clamp01(double v){return Math.max(0,Math.min(1,v));}
    private static float clamp01f(float v){return Math.max(0f,Math.min(1f,v));}
    private static String normalizePlateText(String s){if(s==null)return"";StringBuilder b=new StringBuilder();for(char c:s.toUpperCase(Locale.ROOT).toCharArray())if(c>='A'&&c<='Z'||c>='0'&&c<='9')b.append(c);return b.toString();}
    private static String oneLine(Throwable t){String s=t.getClass().getSimpleName()+":"+String.valueOf(t.getMessage());return s.replace('\n',' ').replace('\r',' ');}

    @Override public void close() {
        if (neural != null) try { neural.close(); } catch (Throwable ignored) { }
        if (ocrRuntime != null) try { ocrRuntime.close(); } catch (Throwable ignored) { }
    }

}
