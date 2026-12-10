package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * V6.32.0 deterministic face-evidence quality gate.
 *
 * <p>The gate deliberately does not infer identity. It only decides whether a detected
 * face contains enough image evidence to justify generating a fresh SFace embedding.
 * Size and sharpness are available for every detector. When a detector supplies SCRFD
 * five-point landmarks, additional roll/geometry checks act as a conservative
 * pose/partial-occlusion proxy. Missing landmarks are not treated as a failure because
 * the Haar fallback does not provide them.</p>
 */
public final class KAIFaceQualityGate {

    public enum Reason {
        FACE_TOO_SMALL,
        FACE_TOO_SMALL_RELATIVE,
        FACE_TOO_BLURRY,
        LANDMARKS_OUTSIDE_FACE,
        EXCESSIVE_ROLL,
        LANDMARK_GEOMETRY_UNUSABLE
    }

    public record Config(boolean enabled,
                         int minimumFacePixels,
                         double minimumFaceFraction,
                         double minimumSharpnessVariance,
                         double maximumAbsoluteRollDegrees,
                         double minimumEyeSeparationRatio,
                         double maximumEyeSeparationRatio,
                         double maximumEyeVerticalRatio,
                         double minimumLandmarksInsideFraction) {
        public Config {
            minimumFacePixels = Math.max(1, minimumFacePixels);
            minimumFaceFraction = clamp(minimumFaceFraction, 0.0, 1.0);
            minimumSharpnessVariance = Math.max(0.0, minimumSharpnessVariance);
            maximumAbsoluteRollDegrees = clamp(maximumAbsoluteRollDegrees, 0.0, 90.0);
            minimumEyeSeparationRatio = clamp(minimumEyeSeparationRatio, 0.01, 0.95);
            maximumEyeSeparationRatio = clamp(maximumEyeSeparationRatio, minimumEyeSeparationRatio, 1.50);
            maximumEyeVerticalRatio = clamp(maximumEyeVerticalRatio, 0.01, 1.0);
            minimumLandmarksInsideFraction = clamp(minimumLandmarksInsideFraction, 0.0, 1.0);
        }

        public static Config defaults() {
            return new Config(
                    Boolean.parseBoolean(System.getProperty("kai.face.quality.enabled", "true")),
                    Math.max(1, Integer.getInteger("kai.face.quality.minFacePixels", 32)),
                    doubleProperty("kai.face.quality.minFaceFraction", 0.0),
                    doubleProperty("kai.face.quality.minSharpness", 18.0),
                    doubleProperty("kai.face.quality.maxRollDegrees", 35.0),
                    doubleProperty("kai.face.quality.minEyeSeparationRatio", 0.16),
                    doubleProperty("kai.face.quality.maxEyeSeparationRatio", 0.72),
                    doubleProperty("kai.face.quality.maxEyeVerticalRatio", 0.28),
                    doubleProperty("kai.face.quality.minLandmarksInsideFraction", 0.80));
        }

        public static Config disabled() {
            Config d = defaults();
            return new Config(false, d.minimumFacePixels(), d.minimumFaceFraction(),
                    d.minimumSharpnessVariance(), d.maximumAbsoluteRollDegrees(),
                    d.minimumEyeSeparationRatio(), d.maximumEyeSeparationRatio(),
                    d.maximumEyeVerticalRatio(), d.minimumLandmarksInsideFraction());
        }
    }

    public record Assessment(boolean accepted,
                             List<Reason> reasons,
                             int faceMinPixels,
                             double faceFraction,
                             double sharpnessVariance,
                             boolean landmarkGeometryEvaluated,
                             double rollDegrees,
                             double eyeSeparationRatio,
                             double eyeVerticalRatio,
                             double landmarksInsideFraction) {
        public Assessment {
            reasons = List.copyOf(reasons);
        }

        public String reasonText() {
            if (reasons.isEmpty()) return "OK";
            StringBuilder b = new StringBuilder();
            for (int i = 0; i < reasons.size(); i++) {
                if (i > 0) b.append(',');
                b.append(reasons.get(i).name());
            }
            return b.toString();
        }

        public String summary() {
            return String.format(Locale.ROOT,
                    "accepted=%s reasons=%s minPixels=%d fraction=%.5f sharpness=%.3f landmarkGeometry=%s roll=%.3f eyeSep=%.4f eyeVertical=%.4f landmarksInside=%.3f",
                    accepted, reasonText(), faceMinPixels, faceFraction, sharpnessVariance,
                    landmarkGeometryEvaluated, rollDegrees, eyeSeparationRatio, eyeVerticalRatio,
                    landmarksInsideFraction);
        }
    }

    private final Config config;

    public KAIFaceQualityGate() { this(Config.defaults()); }

    public KAIFaceQualityGate(Config config) {
        if (config == null) throw new IllegalArgumentException("quality config required");
        this.config = config;
    }

    public static KAIFaceQualityGate defaults() { return new KAIFaceQualityGate(Config.defaults()); }
    public static KAIFaceQualityGate disabled() { return new KAIFaceQualityGate(Config.disabled()); }

    public Config config() { return config; }

    public Assessment assess(BufferedImage image, KAIFaceDetection face) {
        if (image == null) throw new IllegalArgumentException("image required");
        if (face == null) throw new IllegalArgumentException("face required");

        int minPixels = Math.min(face.width(), face.height());
        double fraction = Math.min(face.width() / (double)Math.max(1, image.getWidth()),
                                   face.height() / (double)Math.max(1, image.getHeight()));
        double sharpness = laplacianVariance(image, face);
        List<Reason> reasons = new ArrayList<>();

        if (config.enabled()) {
            if (minPixels < config.minimumFacePixels()) reasons.add(Reason.FACE_TOO_SMALL);
            if (config.minimumFaceFraction() > 0.0 && fraction < config.minimumFaceFraction()) {
                reasons.add(Reason.FACE_TOO_SMALL_RELATIVE);
            }
            if (sharpness < config.minimumSharpnessVariance()) reasons.add(Reason.FACE_TOO_BLURRY);
        }

        boolean landmarkEvaluated = face.landmarks() != null;
        double roll = Double.NaN;
        double eyeSep = Double.NaN;
        double eyeVertical = Double.NaN;
        double insideFraction = Double.NaN;
        if (landmarkEvaluated) {
            KAISFaceLandmarks5 lm = face.landmarks();
            double ax = lm.leftEyeX(), ay = lm.leftEyeY();
            double bx = lm.rightEyeX(), by = lm.rightEyeY();
            double lx = Math.min(ax, bx), rx = Math.max(ax, bx);
            double ly = ax <= bx ? ay : by, ry = ax <= bx ? by : ay;
            double dx = rx - lx, dy = ry - ly;
            roll = Math.toDegrees(Math.atan2(dy, dx));
            eyeSep = Math.hypot(dx, dy) / Math.max(1.0, face.width());
            eyeVertical = Math.abs(dy) / Math.max(1.0, face.height());
            insideFraction = landmarkInsideFraction(face, lm);

            if (config.enabled()) {
                if (insideFraction < config.minimumLandmarksInsideFraction()) {
                    reasons.add(Reason.LANDMARKS_OUTSIDE_FACE);
                }
                if (!Double.isFinite(roll) || Math.abs(roll) > config.maximumAbsoluteRollDegrees()) {
                    reasons.add(Reason.EXCESSIVE_ROLL);
                }
                boolean eyeGeometry = Double.isFinite(eyeSep)
                        && eyeSep >= config.minimumEyeSeparationRatio()
                        && eyeSep <= config.maximumEyeSeparationRatio()
                        && Double.isFinite(eyeVertical)
                        && eyeVertical <= config.maximumEyeVerticalRatio();
                boolean facialOrder = usableLandmarkOrder(face, lm);
                if (!eyeGeometry || !facialOrder) reasons.add(Reason.LANDMARK_GEOMETRY_UNUSABLE);
            }
        }

        return new Assessment(!config.enabled() || reasons.isEmpty(), reasons, minPixels, fraction, sharpness,
                landmarkEvaluated, roll, eyeSep, eyeVertical, insideFraction);
    }

    private static boolean usableLandmarkOrder(KAIFaceDetection face, KAISFaceLandmarks5 lm) {
        double h = Math.max(1.0, face.height());
        double w = Math.max(1.0, face.width());
        double eyeY = 0.5 * (lm.leftEyeY() + lm.rightEyeY());
        double mouthY = 0.5 * (lm.leftMouthY() + lm.rightMouthY());
        double mouthSep = Math.abs(lm.rightMouthX() - lm.leftMouthX()) / w;
        double eyeToNose = (lm.noseY() - eyeY) / h;
        double noseToMouth = (mouthY - lm.noseY()) / h;
        double minEyeX = Math.min(lm.leftEyeX(), lm.rightEyeX()) - 0.20 * w;
        double maxEyeX = Math.max(lm.leftEyeX(), lm.rightEyeX()) + 0.20 * w;
        boolean noseCentered = lm.noseX() >= minEyeX && lm.noseX() <= maxEyeX;
        return eyeToNose > 0.03 && noseToMouth > 0.03 && mouthSep >= 0.10 && noseCentered;
    }

    private static double landmarkInsideFraction(KAIFaceDetection face, KAISFaceLandmarks5 lm) {
        // A small margin tolerates detector/keypoint quantization around the bounding box edge.
        double mx = face.width() * 0.12;
        double my = face.height() * 0.12;
        double x0 = face.x() - mx, y0 = face.y() - my;
        double x1 = face.x() + face.width() + mx, y1 = face.y() + face.height() + my;
        int inside = 0;
        for (float[] p : lm.points()) {
            if (Float.isFinite(p[0]) && Float.isFinite(p[1])
                    && p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1) inside++;
        }
        return inside / 5.0;
    }

    /** Variance of a 4-neighbour luminance Laplacian over the detected face crop. */
    static double laplacianVariance(BufferedImage image, KAIFaceDetection face) {
        int x0 = Math.max(0, face.x());
        int y0 = Math.max(0, face.y());
        int x1 = Math.min(image.getWidth(), face.x() + face.width());
        int y1 = Math.min(image.getHeight(), face.y() + face.height());
        if (x1 - x0 < 3 || y1 - y0 < 3) return 0.0;
        int step = Math.max(1, Math.min(x1 - x0, y1 - y0) / 128);
        double sum = 0.0, sumSq = 0.0;
        long n = 0;
        for (int y = y0 + step; y < y1 - step; y += step) {
            for (int x = x0 + step; x < x1 - step; x += step) {
                double c = luminance(image.getRGB(x, y));
                double l = luminance(image.getRGB(x - step, y));
                double r = luminance(image.getRGB(x + step, y));
                double u = luminance(image.getRGB(x, y - step));
                double d = luminance(image.getRGB(x, y + step));
                double lap = l + r + u + d - 4.0 * c;
                sum += lap;
                sumSq += lap * lap;
                n++;
            }
        }
        if (n == 0) return 0.0;
        double mean = sum / n;
        return Math.max(0.0, sumSq / n - mean * mean);
    }

    private static double luminance(int rgb) {
        int r = (rgb >>> 16) & 0xff;
        int g = (rgb >>> 8) & 0xff;
        int b = rgb & 0xff;
        return 0.299 * r + 0.587 * g + 0.114 * b;
    }

    private static double clamp(double v, double lo, double hi) { return Math.max(lo, Math.min(hi, v)); }

    private static double doubleProperty(String key, double fallback) {
        String raw = System.getProperty(key);
        if (raw == null || raw.isBlank()) return fallback;
        try { return Double.parseDouble(raw.trim()); }
        catch (NumberFormatException ignored) { return fallback; }
    }
}
