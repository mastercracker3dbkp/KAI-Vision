package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import javax.imageio.ImageIO;

/** V6.32.0 real MP4 -> PTS -> multi-reference gallery + tracking + quality/fusion smoke test. */
public final class KAIFaceVideoSearchSelfTest {
    private KAIFaceVideoSearchSelfTest() { }

    public static void main(String[] args) throws Exception {
        KAIFfmpegVideoFrameDecoder decoder = KAIFfmpegVideoFrameDecoder.locate();
        if (decoder == null) {
            System.out.println("[KAI-FACE-VIDEO-SELFTEST] SKIP ffmpeg/ffprobe unavailable version=V6.32.0");
            return;
        }
        Path dir = Files.createTempDirectory("kai-face-video-");
        try {
            for (int i = 0; i < 20; i++) {
                BufferedImage image = new BufferedImage(112, 112, BufferedImage.TYPE_INT_RGB);
                boolean red = i >= 10;
                boolean deliberatelyBlurry = i >= 18;
                for (int y = 0; y < 112; y++) {
                    for (int x = 0; x < 112; x++) {
                        int phase = (((x / 2) + (y / 2)) & 1);
                        int rgb;
                        if (red) {
                            int r = deliberatelyBlurry ? 245 : (phase == 0 ? 255 : 205);
                            int gb = deliberatelyBlurry ? 8 : (phase == 0 ? 20 : 0);
                            rgb = (r << 16) | (gb << 8) | gb;
                        } else {
                            int g = phase == 0 ? 255 : 205;
                            int rb = phase == 0 ? 20 : 0;
                            rgb = (rb << 16) | (g << 8) | rb;
                        }
                        image.setRGB(x, y, rgb);
                    }
                }
                Path frame = dir.resolve(String.format("frame-%03d.png", i));
                if (!ImageIO.write(image, "png", frame.toFile())) throw new IllegalStateException("PNG writer unavailable");
            }
            Path video = dir.resolve("sample.mp4");
            KAIFfmpegVideoFrameDecoder.Tools tools = KAIFfmpegVideoFrameDecoder.locateTools();
            List<String> encode = List.of(tools.ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
                    "-framerate", "10", "-i", dir.resolve("frame-%03d.png").toString(),
                    "-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p", video.toString());
            Process ep = new ProcessBuilder(encode).redirectErrorStream(true).start();
            ep.getInputStream().transferTo(java.io.OutputStream.nullOutputStream());
            if (ep.waitFor() != 0) throw new AssertionError("unable to create MP4 self-test input");

            KAIFaceEmbeddingModel model = new KAIFaceEmbeddingModel() {
                @Override public float[] embed(KAIFaceTensor tensor) {
                    float[] d = tensor.data();
                    int plane = tensor.height() * tensor.width();
                    double r = 0, g = 0;
                    for (int i = 0; i < plane; i++) { r += d[i]; g += d[plane + i]; }
                    double n = Math.sqrt(r * r + g * g);
                    return n == 0.0 ? new float[]{0f,0f} : new float[]{(float)(r/n),(float)(g/n)};
                }
                @Override public String batchBackend() { return "VIDEO_TEST"; }
            };
            KAIFaceDetector detector = new KAIFaceDetector() {
                @Override public DetectionBatch detectFaces(BufferedImage image) {
                    return new DetectionBatch(List.of(new KAIFaceDetection(0,0,image.getWidth(),image.getHeight(),5,1.0,null)),
                            "VIDEO_FAKE", image.getWidth(), image.getHeight(), 0.01, 0, "whole-frame");
                }
                @Override public String backendId() { return "VIDEO_FAKE"; }
            };
            KAIFaceSearchEngine face = new KAIFaceSearchEngine(model, detector, null);
            KAIFaceSearchEngine.Probe wrongProbe = new KAIFaceSearchEngine.Probe(new float[]{-1f,0f}, null,
                    KAIFaceImagePreparation.Mode.ALREADY_112, false, 112,112);
            KAIFaceSearchEngine.Probe redProfileProbe = new KAIFaceSearchEngine.Probe(new float[]{1f,0f}, null,
                    KAIFaceImagePreparation.Mode.ALREADY_112, false, 112,112);
            KAIFaceProbeGallery gallery = new KAIFaceProbeGallery(List.of(
                    new KAIFaceProbeGallery.Reference(0, null, wrongProbe),
                    new KAIFaceProbeGallery.Reference(1, null, redProfileProbe)));
            KAIFaceVideoSearchEngine search = new KAIFaceVideoSearchEngine(face, decoder);
            KAIFaceVideoSearchEngine.Config cfg = new KAIFaceVideoSearchEngine.Config(100,500,100,700,0,2);
            KAIFaceVideoSearchEngine.VideoResult r = search.search(gallery, video, cfg);

            if (r.info().width() != 112 || r.info().height() != 112) throw new AssertionError("probe dimensions " + r.info());
            if (r.decodeStats().emittedFrames() < 15) throw new AssertionError("too few decoded frames " + r.decodeStats().emittedFrames());
            if (r.analyzedFrames() >= r.decodeStats().emittedFrames()) throw new AssertionError("adaptive sampler did not skip frames");
            if (r.hits().isEmpty()) throw new AssertionError("expected red-half video matches");
            long first = r.hits().get(0).timestampUs();
            if (first < 800_000L || first > 1_300_000L) throw new AssertionError("unexpected first match PTS us=" + first);
            if (r.hits().get(0).hit().bestReferenceIndex() != 1 || r.hits().get(0).hit().referenceCount() != 2)
                throw new AssertionError("video gallery did not preserve winning reference " + r.hits().get(0).hit());
            long previous = -1;
            long stableTrackId = r.hits().get(0).trackId();
            boolean sawReusedEvidence = false;
            for (KAIFaceVideoSearchEngine.VideoHit h : r.hits()) {
                if (h.timestampUs() < previous) throw new AssertionError("timestamps not monotonic");
                if (h.trackId() != stableTrackId) throw new AssertionError("trackId changed inside one continuous face track");
                if (h.reusedEvidence()) sawReusedEvidence = true;
                previous = h.timestampUs();
            }
            if (!sawReusedEvidence) throw new AssertionError("tracking never reused biometric evidence");
            if (r.embeddedFaces() >= r.detectedFaces()) throw new AssertionError("tracking did not reduce SFace embeddings detected=" + r.detectedFaces() + " embedded=" + r.embeddedFaces());
            if (r.uniqueMatchedTracks() != 1 || r.createdTracks() != 1) throw new AssertionError("unexpected track accounting " + r);
            if (r.qualityRejectedObservations() <= 0 || r.qualityBlockedRevalidations() <= 0)
                throw new AssertionError("deliberately blurry tail did not exercise quality gate " + r);
            if (r.sightingCount() != 1) throw new AssertionError("continuous target should fuse to one sighting " + r.sightings());
            KAIFaceTemporalFusion.Sighting sighting = r.sightings().get(0);
            if (sighting.trackId() != stableTrackId || sighting.observations() != r.matchedFaces())
                throw new AssertionError("sighting does not account for all matched observations " + sighting);
            if (sighting.freshEvidenceObservations() <= 0 || sighting.reusedEvidenceObservations() <= 0)
                throw new AssertionError("sighting must distinguish fresh and reused evidence " + sighting);
            if (sighting.qualityRejectedObservations() <= 0)
                throw new AssertionError("sighting must retain low-quality tracked observations " + sighting);
            if (r.truncatedHits() <= 0 || r.hits().size() != 2)
                throw new AssertionError("raw-hit cap did not truncate as intended " + r);
            if (sighting.observations() <= r.hits().size())
                throw new AssertionError("fusion incorrectly depends on stored raw hits " + sighting);
            System.out.println("[KAI-FACE-VIDEO-SELFTEST] PASS decoded=" + r.decodeStats().emittedFrames()
                    + " analyzed=" + r.analyzedFrames() + " skipped=" + r.skippedByAdaptiveSampler()
                    + " detectedFaces=" + r.detectedFaces() + " embeddedFaces=" + r.embeddedFaces()
                    + " reused=" + r.reusedTrackObservations() + " qualityRejected=" + r.qualityRejectedObservations()
                    + " qualityBlockedRevalidations=" + r.qualityBlockedRevalidations() + " trackId=" + stableTrackId
                    + " firstMatch=" + r.hits().get(0).timestampText() + " matches=" + r.matchedFaces()
                    + " sightings=" + r.sightingCount() + " sightingObservations=" + sighting.observations()
                    + " references=2 bestReferenceIndex=" + r.hits().get(0).hit().bestReferenceIndex()
                    + " backend=" + r.info().backend() + " version=V6.32.0");
        } finally {
            try (var s = Files.walk(dir)) {
                s.sorted(Comparator.reverseOrder()).forEach(p -> { try { Files.deleteIfExists(p); } catch (Exception ignored) { } });
            }
        }
    }
}
