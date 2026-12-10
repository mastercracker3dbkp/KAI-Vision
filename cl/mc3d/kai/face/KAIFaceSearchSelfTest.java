package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.List;

/** Deterministic detector-abstraction + 1:N orchestration test; no CUDA/real ONNX required. */
public final class KAIFaceSearchSelfTest {
    private KAIFaceSearchSelfTest() { }

    public static void main(String[] args) throws Exception {
        BufferedImage image = new BufferedImage(224, 112, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < 112; y++) {
            for (int x = 0; x < 112; x++) image.setRGB(x, y, 0x00ff0000);      // red candidate
            for (int x = 112; x < 224; x++) image.setRGB(x, y, 0x0000ff00);  // green candidate
        }

        final int[] batchCalls = {0};
        KAIFaceEmbeddingModel fake = new KAIFaceEmbeddingModel() {
            @Override public float[] embed(KAIFaceTensor tensor) {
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
            }
            @Override public List<float[]> embedBatch(List<KAIFaceTensor> faces) {
                batchCalls[0]++;
                return KAIFaceEmbeddingModel.super.embedBatch(faces);
            }
            @Override public int preferredBatchSize() { return 8; }
            @Override public String batchBackend() { return "FAKE_MULTI_FACE_BATCH"; }
        };

        List<KAIFaceDetection> detections = List.of(
                new KAIFaceDetection(112, 0, 112, 112, 4, 1.0, "FAKE_VIDEO_FRAME_DETECTOR"),
                new KAIFaceDetection(0, 0, 112, 112, 5, 2.0, "FAKE_VIDEO_FRAME_DETECTOR"));
        KAIFaceDetector detector = new KAIFaceDetector() {
            @Override public DetectionBatch detectFaces(BufferedImage frame) {
                return new DetectionBatch(detections, backendId(), frame.getWidth(), frame.getHeight(),
                        0.125, 0, "synthetic-frame");
            }
            @Override public String backendId() { return "FAKE_VIDEO_FRAME_DETECTOR"; }
        };

        KAIFaceSearchEngine engine = new KAIFaceSearchEngine(fake, detector, null, KAIFaceQualityGate.disabled());
        KAIFaceSearchEngine.Probe probe = new KAIFaceSearchEngine.Probe(
                new float[]{1f, 0f}, null, KAIFaceImagePreparation.Mode.ALREADY_112, false, 112, 112);

        // searchFrame proves the detector contract accepts decoded video-frame-shaped images.
        KAIFaceSearchEngine.SearchResult result = engine.searchFrame(probe, image);
        if (result.detectedFaces() != 2 || result.embeddedFaces() != 2) throw new AssertionError(result);
        if (!"FAKE_VIDEO_FRAME_DETECTOR".equals(result.detectorBackend())) throw new AssertionError(result.detectorBackend());
        if (result.hits().size() != 2) throw new AssertionError("hits=" + result.hits().size());
        if (batchCalls[0] != 1) throw new AssertionError("expected one multi-face batch call, got=" + batchCalls[0]);
        KAIFaceSearchEngine.Hit best = result.hits().get(0);
        if (best.face().x() != 0) throw new AssertionError("red candidate must rank first: " + best);
        if (!best.matched()) throw new AssertionError("identical synthetic embedding should match");
        if (Math.abs(best.cosineDistance()) > 1e-6f) throw new AssertionError("distance=" + best.cosineDistance());
        System.out.println("[KAI-FACE-SEARCH-SELFTEST] PASS faces=2 detector=" + result.detectorBackend()
                + " rank1.x=" + best.face().x() + " distance=" + best.cosineDistance() + " batchCalls=" + batchCalls[0] + " version=V6.32.0");
    }
}
