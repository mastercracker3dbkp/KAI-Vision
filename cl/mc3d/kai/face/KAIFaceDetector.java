package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.List;

/**
 * V6.32.0 backend-neutral multi-face detector contract.
 *
 * The input is a decoded BufferedImage intentionally: callers may supply either
 * a still image or an already-decoded video/camera frame without changing the
 * search engine. A future SCRFD-class backend can implement this contract while
 * Haar remains the dependency-free CPU fallback.
 */
public interface KAIFaceDetector {

    record DetectionBatch(List<KAIFaceDetection> detections,
                          String backend,
                          int sourceWidth,
                          int sourceHeight,
                          double detectorMs,
                          int duplicatesSuppressed,
                          String scalePolicy) {
        public DetectionBatch {
            if (detections == null) throw new IllegalArgumentException("detections required");
            detections = List.copyOf(detections);
            backend = backend == null || backend.isBlank() ? "UNKNOWN" : backend;
            scalePolicy = scalePolicy == null ? "" : scalePolicy;
            if (sourceWidth < 0 || sourceHeight < 0) throw new IllegalArgumentException("invalid source dimensions");
            if (detectorMs < 0) throw new IllegalArgumentException("negative detector time");
            if (duplicatesSuppressed < 0) throw new IllegalArgumentException("negative duplicate count");
        }
    }

    /** Detect all usable face boxes in one decoded still image or video frame. */
    DetectionBatch detectFaces(BufferedImage image);

    /** Human-readable backend identifier used by diagnostics and future runtime selection. */
    String backendId();
}
