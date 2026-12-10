package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;

/**
 * V6.32.0 regression: Compare Images must use the modern detector/search route.
 * The candidate image contains two faces; the best valid face must be selected.
 */
public final class KAIFaceCompareRouteSelfTest {
    private KAIFaceCompareRouteSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path dir = Files.createTempDirectory("kai-face-compare-");
        Path reference = dir.resolve("reference.png");
        Path candidate = dir.resolve("candidate.png");
        try {
            BufferedImage ref = new BufferedImage(112, 112, BufferedImage.TYPE_INT_RGB);
            fill(ref, 0, 0, 112, 112, 0x00ff0000); // red reference
            ImageIO.write(ref, "png", reference.toFile());

            BufferedImage cand = new BufferedImage(224, 112, BufferedImage.TYPE_INT_RGB);
            fill(cand, 0, 0, 112, 112, 0x0000ff00);   // wrong green face
            fill(cand, 112, 0, 112, 112, 0x00ff0000); // correct red face
            ImageIO.write(cand, "png", candidate.toFile());

            final int[] detectorCalls = {0};
            KAIFaceDetector detector = new KAIFaceDetector() {
                @Override public DetectionBatch detectFaces(BufferedImage image) {
                    detectorCalls[0]++;
                    List<KAIFaceDetection> faces = image.getWidth() <= 112
                            ? List.of(new KAIFaceDetection(0, 0, 112, 112, 5, 1.0, "FAKE_MODERN_DETECTOR"))
                            : List.of(
                                    new KAIFaceDetection(0, 0, 112, 112, 5, 1.0, "FAKE_MODERN_DETECTOR"),
                                    new KAIFaceDetection(112, 0, 112, 112, 5, 1.0, "FAKE_MODERN_DETECTOR"));
                    return new DetectionBatch(faces, backendId(), image.getWidth(), image.getHeight(), 0.1, 0, "synthetic");
                }
                @Override public String backendId() { return "FAKE_MODERN_DETECTOR"; }
            };

            KAIFaceEmbeddingModel embedding = tensor -> {
                float[] d = tensor.data();
                int plane = tensor.height() * tensor.width();
                double r = 0, g = 0;
                for (int i = 0; i < plane; i++) {
                    r += d[i];
                    g += d[plane + i];
                }
                float rf = (float) (r / plane);
                float gf = (float) (g / plane);
                double n = Math.sqrt((double) rf * rf + (double) gf * gf);
                return n == 0 ? new float[]{0f, 0f} : new float[]{(float)(rf / n), (float)(gf / n)};
            };

            KAIFaceSearchEngine engine = new KAIFaceSearchEngine(
                    embedding, detector, null, KAIFaceQualityGate.disabled());
            KAIFaceSearchEngine.CompareResult result = engine.compareImages(reference, candidate);

            if (detectorCalls[0] != 2) throw new AssertionError("modern detector must run for reference and candidate; calls=" + detectorCalls[0]);
            if (result.searchResult().detectedFaces() != 2) throw new AssertionError(result.searchResult());
            if (!result.hasCandidate()) throw new AssertionError("best candidate missing");
            if (!result.matched()) throw new AssertionError("correct red candidate should match");
            if (result.bestHit().face().x() != 112) throw new AssertionError("best candidate must be second face: " + result.bestHit());
            if (Math.abs(result.bestHit().cosineDistance()) > 1e-6f) throw new AssertionError("distance=" + result.bestHit().cosineDistance());

            // V6.32.0: a cached/prebuilt probe must avoid detecting/embedding Image 1 again.
            KAIFaceSearchEngine.CompareResult cached = engine.compareImages(result.probe(), candidate);
            if (detectorCalls[0] != 3) throw new AssertionError("cached-probe compare must detect candidate only; calls=" + detectorCalls[0]);
            if (!cached.matched() || cached.bestHit().face().x() != 112) throw new AssertionError("cached compare changed result: " + cached);

            System.out.println("[KAI-FACE-COMPARE-ROUTE-SELFTEST] PASS detectorCallsInitial=2 detectorCallsCached=1"
                    + " candidateFaces=" + result.searchResult().detectedFaces()
                    + " bestX=" + result.bestHit().face().x()
                    + " matched=" + result.matched()
                    + " version=V6.32.0");
        } finally {
            try (var walk = Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(p -> { try { Files.deleteIfExists(p); } catch (Exception ignore) { } });
            }
        }
    }

    private static void fill(BufferedImage image, int x0, int y0, int w, int h, int rgb) {
        for (int y = y0; y < y0 + h; y++) for (int x = x0; x < x0 + w; x++) image.setRGB(x, y, rgb);
    }
}
