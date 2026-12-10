package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.*;
import javax.imageio.ImageIO;

/**
 * Pure-Java HAAR eye detector used inside an already detected face ROI.
 * V6.32.0 keeps raw detection here; KAIHaarEyePairSelector chooses the pair. Rotation/alignment remains separate.
 */
public final class KAIHaarEyeDetector {
    public record EyeDetection(int x, int y, int width, int height, int neighbors, double score) {
        public double centerX() { return x + width * 0.5; }
        public double centerY() { return y + height * 0.5; }
    }

    private final KAIHaarFaceDetector detector;

    public KAIHaarEyeDetector(KAIHaarCascade eyeCascade) {
        this(eyeCascade, 1.1, 3, 20);
    }

    public KAIHaarEyeDetector(KAIHaarCascade eyeCascade, double scaleFactor, int minNeighbors, int minSize) {
        detector = new KAIHaarFaceDetector(Objects.requireNonNull(eyeCascade), scaleFactor, minNeighbors, minSize);
    }

    public List<EyeDetection> detect(Path imagePath, KAIHaarFaceDetector.Detection face) throws Exception {
        BufferedImage image = ImageIO.read(imagePath.toFile());
        if (image == null) throw new IllegalArgumentException("unable to decode " + imagePath);
        return detect(image, face);
    }

    public List<EyeDetection> detect(BufferedImage image, KAIHaarFaceDetector.Detection face) {
        if (image == null || face == null) return List.of();
        int sx = Math.max(0, face.x());
        int sy = Math.max(0, face.y());
        int ex = Math.min(image.getWidth(), face.x() + face.width());
        int ey = Math.min(image.getHeight(), face.y() + face.height());
        if (ex <= sx || ey <= sy) return List.of();

        BufferedImage roi = image.getSubimage(sx, sy, ex - sx, ey - sy);
        List<KAIHaarFaceDetector.Detection> local = detector.detect(roi);
        if (local.isEmpty()) return List.of();

        List<EyeDetection> out = new ArrayList<>(local.size());
        for (KAIHaarFaceDetector.Detection d : local) {
            out.add(new EyeDetection(
                    sx + d.x(), sy + d.y(), d.width(), d.height(), d.neighbors(), d.score()));
        }
        out.sort((a, b) -> {
            int c = Integer.compare(b.neighbors(), a.neighbors());
            return c != 0 ? c : Double.compare(b.score(), a.score());
        });
        return List.copyOf(out);
    }
}
