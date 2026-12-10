package cl.mc3d.kai.vision;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.Set;

/**
 * Backward-compatible Vehicle facade over the generic shared object detector.
 * Existing KAI console code keeps this API, while Vehicle and Person services can
 * share one physical YOLO/YOLOX model residency through KAISharedObjectDetector.
 */
public final class KAISharedVehicleDetector implements KAIVehicleDetector, AutoCloseable {
    private static final Set<Integer> VEHICLE_CLASSES = Set.of(1,2,3,5,7);
    private final KAISharedObjectDetector delegate;

    private KAISharedVehicleDetector(Path path, String family) {
        this.delegate = KAISharedObjectDetector.open(path, family);
    }

    public static KAISharedVehicleDetector open(Path path, String family) {
        return new KAISharedVehicleDetector(path, family);
    }

    @Override
    public Result detect(BufferedImage image) {
        float confidence = Float.parseFloat(System.getProperty("kai.vehicle.detector.confidence", "0.25"));
        float nmsIou = Float.parseFloat(System.getProperty("kai.vehicle.detector.nmsIou", "0.45"));
        return delegate.detect(image, VEHICLE_CLASSES, confidence, nmsIou);
    }

    public boolean localReady() { return !delegate.proxy(); }

    @Override public String backendId() { return delegate.backendId(); }
    @Override public void close() { delegate.close(); }
}
