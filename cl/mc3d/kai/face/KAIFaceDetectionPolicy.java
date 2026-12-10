package cl.mc3d.kai.face;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/** Backend-neutral duplicate suppression helpers for multi-face detection. */
public final class KAIFaceDetectionPolicy {
    private KAIFaceDetectionPolicy() { }

    public record SuppressionResult(List<KAIFaceDetection> detections, int suppressed) {
        public SuppressionResult {
            detections = List.copyOf(detections);
            if (suppressed < 0) throw new IllegalArgumentException("negative suppressed count");
        }
    }

    /**
     * Deterministic IoU NMS. Higher detector score wins; Haar neighbor count and
     * box area are tie-breakers. Threshold 1.0 disables suppression.
     */
    public static SuppressionResult suppressDuplicates(List<KAIFaceDetection> input, double iouThreshold) {
        if (input == null) throw new IllegalArgumentException("detections required");
        if (!(iouThreshold >= 0.0 && iouThreshold <= 1.0)) {
            throw new IllegalArgumentException("iouThreshold must be in [0,1]");
        }
        if (input.size() < 2 || iouThreshold >= 1.0) return new SuppressionResult(input, 0);

        List<KAIFaceDetection> ordered = new ArrayList<>(input);
        ordered.sort(Comparator
                .comparingDouble(KAIFaceDetection::score).reversed()
                .thenComparing(Comparator.comparingInt(KAIFaceDetection::neighbors).reversed())
                .thenComparing(Comparator.comparingInt((KAIFaceDetection d) -> d.width() * d.height()).reversed())
                .thenComparingInt(KAIFaceDetection::y)
                .thenComparingInt(KAIFaceDetection::x));

        List<KAIFaceDetection> kept = new ArrayList<>(ordered.size());
        for (KAIFaceDetection d : ordered) {
            boolean duplicate = false;
            for (KAIFaceDetection k : kept) {
                if (iou(d, k) > iouThreshold) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) kept.add(d);
        }
        return new SuppressionResult(kept, input.size() - kept.size());
    }

    static double iou(KAIFaceDetection a, KAIFaceDetection b) {
        int x1 = Math.max(a.x(), b.x());
        int y1 = Math.max(a.y(), b.y());
        int x2 = Math.min(a.x() + a.width(), b.x() + b.width());
        int y2 = Math.min(a.y() + a.height(), b.y() + b.height());
        int iw = Math.max(0, x2 - x1);
        int ih = Math.max(0, y2 - y1);
        double inter = (double) iw * ih;
        double union = (double) a.width() * a.height() + (double) b.width() * b.height() - inter;
        return union <= 0 ? 0.0 : inter / union;
    }
}
