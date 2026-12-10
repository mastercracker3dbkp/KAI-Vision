package cl.mc3d.kai.face;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;

/** Deterministic V6.32.0 directory aggregation / bounded queue smoke test. */
public final class KAIFaceDirectorySearchSelfTest {
    private KAIFaceDirectorySearchSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path dir = Files.createTempDirectory("kai-face-dir-");
        try {
            Path a = write(dir.resolve("a.png"), 20, 20, Color.WHITE);
            Path b = write(dir.resolve("b.jpg"), 20, 20, Color.GRAY);
            Files.writeString(dir.resolve("ignore.txt"), "not an image");

            KAIFaceEmbeddingModel model = new KAIFaceEmbeddingModel() {
                @Override public float[] embed(KAIFaceTensor t) {
                    float marker = t.data()[0];
                    return marker > 200f ? new float[]{1f, 0f} : new float[]{0f, 1f};
                }
                @Override public String batchBackend() { return "DIR_TEST"; }
            };
            KAIFaceDetector detector = new KAIFaceDetector() {
                @Override public DetectionBatch detectFaces(BufferedImage image) {
                    float score = image.getRGB(0,0) == Color.WHITE.getRGB() ? 0.99f : 0.90f;
                    KAIFaceDetection d = new KAIFaceDetection(0, 0, image.getWidth(), image.getHeight(), 5, score, null);
                    return new DetectionBatch(List.of(d), "DIR_FAKE", image.getWidth(), image.getHeight(), 0.1, 0, "test");
                }
                @Override public String backendId() { return "DIR_FAKE"; }
            };
            KAIFaceSearchEngine engine = new KAIFaceSearchEngine(model, detector, null, KAIFaceQualityGate.disabled());
            KAIFaceSearchEngine.Probe probe = new KAIFaceSearchEngine.Probe(
                    new float[]{1f,0f}, null, KAIFaceImagePreparation.Mode.CENTER_SQUARE_FALLBACK_NO_DETECTOR, false, 112, 112);

            KAIFaceDirectorySearchEngine directory = new KAIFaceDirectorySearchEngine(engine);
            KAIFaceDirectorySearchEngine.DirectoryResult r = directory.search(probe, dir,
                    new KAIFaceDirectorySearchEngine.Config(true, 2, 2, 0, 10));

            if (r.discoveredImages() != 2 || r.processedImages() != 2 || r.failedImages() != 0)
                throw new AssertionError("unexpected file counts " + r);
            if (r.hits().isEmpty()) throw new AssertionError("expected at least one global match");
            if (!r.hits().get(0).path().equals(a)) throw new AssertionError("expected a.png rank1, got " + r.hits().get(0).path());
            if (!r.modelExecutionSerialized()) throw new AssertionError("shared engine must be serialized");
            if (r.workers() != 2 || r.queueCapacity() != 2) throw new AssertionError("bounded executor config lost");

            System.out.println("[KAI-FACE-DIRECTORY-SELFTEST] PASS discovered=" + r.discoveredImages()
                    + " processed=" + r.processedImages() + " rank1=" + r.hits().get(0).path().getFileName()
                    + " workers=" + r.workers() + " queue=" + r.queueCapacity() + " version=V6.32.0");
        } finally {
            try (var s = Files.walk(dir)) {
                s.sorted(java.util.Comparator.reverseOrder()).forEach(p -> { try { Files.deleteIfExists(p); } catch (Exception ignored) { } });
            }
        }
    }

    private static Path write(Path p, int w, int h, Color color) throws Exception {
        BufferedImage image = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = image.createGraphics();
        try { g.setColor(color); g.fillRect(0,0,w,h); } finally { g.dispose(); }
        String ext = p.getFileName().toString().toLowerCase().endsWith(".jpg") ? "jpg" : "png";
        if (!ImageIO.write(image, ext, p.toFile())) throw new IllegalStateException("writer unavailable " + ext);
        return p.toAbsolutePath().normalize();
    }
}
