package cl.mc3d.kai.face;

import java.util.List;
import java.util.Objects;

/**
 * Selects one geometrically plausible eye pair from raw HAAR detections.
 * V6.32.0 only selects the pair and computes its angle; it does not rotate the image.
 *
 * Coordinates are image coordinates (x grows right, y grows down). Therefore a positive
 * angle means the image-right eye is lower than the image-left eye. The corrective
 * leveling rotation is the negative of angleDegrees().
 */
public final class KAIHaarEyePairSelector {
    public record EyePair(
            KAIHaarEyeDetector.EyeDetection imageLeft,
            KAIHaarEyeDetector.EyeDetection imageRight,
            double angleDegrees,
            double correctiveRotationDegrees,
            double distancePixels,
            double separationRatio,
            double verticalDeltaRatio,
            double sizeRatio,
            double qualityScore) {
        public EyePair {
            Objects.requireNonNull(imageLeft, "imageLeft");
            Objects.requireNonNull(imageRight, "imageRight");
        }
    }

    public EyePair select(KAIHaarFaceDetector.Detection face,
                          List<KAIHaarEyeDetector.EyeDetection> detections) {
        if (face == null || detections == null || detections.size() < 2) return null;

        EyePair best = null;
        for (int i = 0; i < detections.size(); i++) {
            KAIHaarEyeDetector.EyeDetection a = detections.get(i);
            if (!plausibleSingle(face, a)) continue;
            for (int j = i + 1; j < detections.size(); j++) {
                KAIHaarEyeDetector.EyeDetection b = detections.get(j);
                if (!plausibleSingle(face, b)) continue;

                KAIHaarEyeDetector.EyeDetection left = a.centerX() <= b.centerX() ? a : b;
                KAIHaarEyeDetector.EyeDetection right = left == a ? b : a;

                double dx = right.centerX() - left.centerX();
                double dy = right.centerY() - left.centerY();
                if (dx <= 0.0) continue;

                double separationRatio = dx / face.width();
                double verticalDeltaRatio = Math.abs(dy) / face.height();
                double angleDegrees = Math.toDegrees(Math.atan2(dy, dx));
                double distance = Math.hypot(dx, dy);
                double areaA = Math.max(1.0, (double) left.width() * left.height());
                double areaB = Math.max(1.0, (double) right.width() * right.height());
                double sizeRatio = Math.min(areaA, areaB) / Math.max(areaA, areaB);

                // Keep enough tolerance for a naturally tilted head while rejecting mouth/nose false positives.
                if (separationRatio < 0.18 || separationRatio > 0.72) continue;
                if (verticalDeltaRatio > 0.30) continue;
                if (Math.abs(angleDegrees) > 35.0) continue;
                if (sizeRatio < 0.45) continue;

                double midX = (left.centerX() + right.centerX()) * 0.5;
                double midY = (left.centerY() + right.centerY()) * 0.5;
                double targetX = face.centerX();
                double targetY = face.y() + face.height() * 0.38;
                double centerPenalty = Math.abs(midX - targetX) / face.width();
                double heightPenalty = Math.abs(midY - targetY) / face.height();
                double separationPenalty = Math.abs(separationRatio - 0.36);
                double tiltPenalty = Math.abs(angleDegrees) / 35.0;

                double detectorEvidence = (left.neighbors() + right.neighbors()) * 8.0
                        + finiteScore(left.score()) + finiteScore(right.score());
                double geometry = 40.0 * sizeRatio
                        - 35.0 * centerPenalty
                        - 25.0 * heightPenalty
                        - 30.0 * separationPenalty
                        - 8.0 * tiltPenalty;
                double quality = detectorEvidence + geometry;

                EyePair pair = new EyePair(left, right, angleDegrees, -angleDegrees,
                        distance, separationRatio, verticalDeltaRatio, sizeRatio, quality);
                if (best == null || pair.qualityScore() > best.qualityScore()) best = pair;
            }
        }
        return best;
    }

    private static boolean plausibleSingle(KAIHaarFaceDetector.Detection face,
                                           KAIHaarEyeDetector.EyeDetection eye) {
        double cx = eye.centerX(), cy = eye.centerY();
        double rx = (cx - face.x()) / face.width();
        double ry = (cy - face.y()) / face.height();
        double wr = eye.width() / (double) face.width();
        double hr = eye.height() / (double) face.height();
        return rx >= 0.08 && rx <= 0.92
                && ry >= 0.12 && ry <= 0.68
                && wr >= 0.08 && wr <= 0.48
                && hr >= 0.08 && hr <= 0.48;
    }

    private static double finiteScore(double v) {
        return Double.isFinite(v) ? Math.max(-20.0, Math.min(20.0, v)) : 0.0;
    }
}
