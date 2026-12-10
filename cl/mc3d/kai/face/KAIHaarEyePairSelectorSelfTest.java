package cl.mc3d.kai.face;

import java.util.List;

public final class KAIHaarEyePairSelectorSelfTest {
    private KAIHaarEyePairSelectorSelfTest() {}

    public static void main(String[] args) {
        KAIHaarFaceDetector.Detection face = new KAIHaarFaceDetector.Detection(150, 50, 140, 140, 12, 1.0);
        List<KAIHaarEyeDetector.EyeDetection> eyes = List.of(
                new KAIHaarEyeDetector.EyeDetection(182, 82, 39, 39, 16, 1.0),
                new KAIHaarEyeDetector.EyeDetection(225, 83, 40, 40, 9, 0.8),
                new KAIHaarEyeDetector.EyeDetection(202, 126, 28, 28, 8, 0.9),
                new KAIHaarEyeDetector.EyeDetection(157, 112, 24, 24, 4, 0.4));

        KAIHaarEyePairSelector.EyePair pair = new KAIHaarEyePairSelector().select(face, eyes);
        if (pair == null) throw new AssertionError("pair not selected");
        if (pair.imageLeft() != eyes.get(0) || pair.imageRight() != eyes.get(1))
            throw new AssertionError("unexpected pair: " + pair);
        if (Math.abs(pair.angleDegrees()) > 5.0)
            throw new AssertionError("unexpected angle: " + pair.angleDegrees());
        if (Math.abs(pair.correctiveRotationDegrees() + pair.angleDegrees()) > 1e-12)
            throw new AssertionError("corrective rotation mismatch");

        var tilted = List.of(
                new KAIHaarEyeDetector.EyeDetection(182, 82, 38, 38, 10, 1.0),
                new KAIHaarEyeDetector.EyeDetection(228, 95, 38, 38, 10, 1.0));
        KAIHaarEyePairSelector.EyePair tiltedPair = new KAIHaarEyePairSelector().select(face, tilted);
        if (tiltedPair == null || tiltedPair.angleDegrees() < 10.0 || tiltedPair.angleDegrees() > 20.0)
            throw new AssertionError("tilted pair angle unexpected: " + tiltedPair);

        System.out.printf(java.util.Locale.ROOT,
                "[KAI-EYE-PAIR-SELFTEST] PASS version=V6.32.0 angle=%.6f corrective=%.6f separationRatio=%.6f quality=%.3f%n",
                pair.angleDegrees(), pair.correctiveRotationDegrees(), pair.separationRatio(), pair.qualityScore());
    }
}
