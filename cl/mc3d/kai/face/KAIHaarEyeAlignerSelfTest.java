package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.List;
import java.util.Locale;

/** Small deterministic test for V6.32.0 rotation + projection + crop. */
public final class KAIHaarEyeAlignerSelfTest {
    private KAIHaarEyeAlignerSelfTest() { }

    public static void main(String[] args) {
        BufferedImage img = new BufferedImage(220, 180, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < img.getHeight(); y++) {
            for (int x = 0; x < img.getWidth(); x++) {
                int r = (x * 255) / Math.max(1, img.getWidth() - 1);
                int g = (y * 255) / Math.max(1, img.getHeight() - 1);
                int b = ((x + y) * 255) / Math.max(1, img.getWidth() + img.getHeight() - 2);
                img.setRGB(x, y, (r << 16) | (g << 8) | b);
            }
        }

        KAIHaarFaceDetector.Detection face = new KAIHaarFaceDetector.Detection(60, 35, 100, 110, 12, 1.0);
        KAIHaarEyeDetector.EyeDetection e1 = new KAIHaarEyeDetector.EyeDetection(82, 70, 20, 14, 8, 1.0);
        KAIHaarEyeDetector.EyeDetection e2 = new KAIHaarEyeDetector.EyeDetection(125, 80, 20, 14, 9, 1.0);
        KAIHaarEyePairSelector.EyePair pair = new KAIHaarEyePairSelector().select(face, List.of(e1, e2));
        if (pair == null) throw new AssertionError("pair selection failed");

        KAIHaarEyeAligner.Alignment a = new KAIHaarEyeAligner().align(img, face, pair);
        if (Math.abs(a.angleDegrees() - pair.angleDegrees()) > 1e-12) throw new AssertionError("angle mismatch");
        if (a.subWidth() != 200 || a.subHeight() != 220) throw new AssertionError("expanded subimage mismatch");
        if (a.projectedBox().width() <= 0 || a.projectedBox().height() <= 0) throw new AssertionError("empty projection");
        if (a.alignedFace().getWidth() != a.projectedBox().width()
                || a.alignedFace().getHeight() != a.projectedBox().height()) throw new AssertionError("crop shape mismatch");

        // DeepFace projection preserves face width/height unless clamped by a border.
        if (Math.abs(a.projectedBox().width() - face.width()) > 1) throw new AssertionError("projected width drift");
        if (Math.abs(a.projectedBox().height() - face.height()) > 1) throw new AssertionError("projected height drift");

        KAIFaceImagePreparation.Prepared prepared = KAIFaceImagePreparation.prepareAlignedCrop(
                a.alignedFace(), img.getWidth(), img.getHeight(), face);
        if (prepared.mode() != KAIFaceImagePreparation.Mode.HAAR_FACE_EYE_ALIGNED_PROJECTED)
            throw new AssertionError("aligned preparation mode mismatch");
        if (prepared.tensor().channels() != 3 || prepared.tensor().height() != 112 || prepared.tensor().width() != 112)
            throw new AssertionError("aligned SFace tensor shape mismatch: " + prepared.tensor());

        System.out.printf(Locale.ROOT,
                "[KAI-EYE-ALIGN-SELFTEST] PASS version=V6.32.0 angle=%.6f sub=%dx%d projected=%s crop=%dx%d%n",
                a.angleDegrees(), a.subWidth(), a.subHeight(), a.projectedBox(),
                a.alignedFace().getWidth(), a.alignedFace().getHeight());
    }
}
