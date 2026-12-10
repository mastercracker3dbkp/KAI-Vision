package cl.mc3d.kai.vision;

import java.awt.image.BufferedImage;
import java.util.List;

/** Vehicle detector contract used by image now and video/tracking in later V6.32.0.x iterations. */
public interface KAIVehicleDetector {
    record Result(List<KAIVehicleDetection> detections,
                  double preprocessMs,
                  double inferenceMs,
                  double decodeMs,
                  String backend,
                  int inputWidth,
                  int inputHeight) {
        public Result {
            detections = detections == null ? List.of() : List.copyOf(detections);
            backend = backend == null || backend.isBlank() ? "UNKNOWN" : backend;
        }
        public double totalMs() { return preprocessMs + inferenceMs + decodeMs; }
    }
    Result detect(BufferedImage image);
    String backendId();
}
