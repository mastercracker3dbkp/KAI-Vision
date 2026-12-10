package cl.mc3d.kai.face;

/**
 * Backend-neutral face detection DTO. V6.32.0 adds optional SCRFD-style
 * five-point landmarks while preserving the original seven-argument constructor.
 * Coordinates and landmarks are expressed in decoded source image/video-frame space.
 */
public record KAIFaceDetection(int x,
                               int y,
                               int width,
                               int height,
                               int neighbors,
                               double score,
                               String detectorBackend,
                               KAISFaceLandmarks5 landmarks) {
    public KAIFaceDetection {
        if (x < 0 || y < 0) throw new IllegalArgumentException("negative face origin");
        if (width <= 0 || height <= 0) throw new IllegalArgumentException("face size must be positive");
        detectorBackend = detectorBackend == null || detectorBackend.isBlank() ? "UNKNOWN" : detectorBackend;
    }

    /** V6.32.0 compatibility constructor. */
    public KAIFaceDetection(int x,
                            int y,
                            int width,
                            int height,
                            int neighbors,
                            double score,
                            String detectorBackend) {
        this(x, y, width, height, neighbors, score, detectorBackend, null);
    }

    public double centerX() { return x + width * 0.5; }
    public double centerY() { return y + height * 0.5; }
    public boolean hasLandmarks5() { return landmarks != null; }

    static KAIFaceDetection fromHaar(KAIHaarFaceDetector.Detection d) {
        return new KAIFaceDetection(d.x(), d.y(), d.width(), d.height(), d.neighbors(), d.score(), "HAAR_JAVA", null);
    }

    KAIHaarFaceDetector.Detection toHaarCompatible() {
        return new KAIHaarFaceDetector.Detection(x, y, width, height, neighbors, score);
    }
}
