package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.List;

/** V6.32.0 contract/NMS/frame-input self-test. */
public final class KAIFaceDetectorAbstractionSelfTest {
    private KAIFaceDetectorAbstractionSelfTest() { }

    public static void main(String[] args) throws Exception {
        List<KAIFaceDetection> raw = List.of(
                new KAIFaceDetection(10, 10, 50, 50, 3, 0.9, "TEST"),
                new KAIFaceDetection(12, 12, 50, 50, 2, 0.8, "TEST"),
                new KAIFaceDetection(100, 10, 40, 40, 1, 0.7, "TEST"));
        KAIFaceDetectionPolicy.SuppressionResult nms = KAIFaceDetectionPolicy.suppressDuplicates(raw, 0.65);
        if (nms.detections().size() != 2 || nms.suppressed() != 1) throw new AssertionError(nms);

        java.nio.file.Path cascadePath = KAIHaarCascadeLocator.locate();
        if (cascadePath == null) throw new IllegalStateException("HAAR cascade not found");
        KAIFaceDetector detector = new KAIHaarFaceDetector(KAIHaarCascade.load(cascadePath), 1.1, 3, 20);
        BufferedImage decodedFrame = new BufferedImage(24, 24, BufferedImage.TYPE_INT_RGB);
        KAIFaceDetector.DetectionBatch batch = detector.detectFaces(decodedFrame);
        if (!"HAAR_JAVA".equals(batch.backend())) throw new AssertionError(batch.backend());
        if (batch.sourceWidth() != 24 || batch.sourceHeight() != 24) throw new AssertionError(batch);
        if (!batch.scalePolicy().contains("nmsIou=")) throw new AssertionError(batch.scalePolicy());
        System.out.println("[KAI-FACE-DETECTOR-SELFTEST] PASS backend=" + batch.backend()
                + " decodedFrame=24x24 nmsSuppressed=" + nms.suppressed() + " version=V6.32.0");
    }
}
