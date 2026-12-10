package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIVideoFrameDecoder;
import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.List;

/** Deterministic V6.32.0 timestamp/ranking/tracking/timeslot test without FFmpeg or external weights. */
public final class KAIVehicleVideoSearchSelfTest {
    private KAIVehicleVideoSearchSelfTest() { }

    private static BufferedImage image(int marker) {
        BufferedImage x = new BufferedImage(200, 100, BufferedImage.TYPE_INT_RGB);
        x.setRGB(0, 0, (marker & 0xff) << 16);
        return x;
    }

    public static void main(String[] args) throws Exception {
        KAIVehicleDetector detector = new KAIVehicleDetector() {
            public Result detect(BufferedImage image) {
                int marker = (image.getRGB(0, 0) >>> 16) & 0xff;
                List<KAIVehicleDetection> d = switch (marker) {
                    case 1 -> List.of(
                            new KAIVehicleDetection(10, 20, 50, 30, 0.95f, 2, "car"),
                            new KAIVehicleDetection(110, 22, 60, 36, 0.90f, 7, "truck"));
                    case 2 -> List.of( // reversed detector order on purpose
                            new KAIVehicleDetection(104, 23, 60, 36, 0.91f, 7, "truck"),
                            new KAIVehicleDetection(15, 21, 50, 30, 0.96f, 2, "car"));
                    case 3 -> List.of(new KAIVehicleDetection(20, 22, 50, 30, 0.97f, 2, "car"));
                    default -> List.of();
                };
                return new Result(d, 0.1, 0.2, 0.1, "SELFTEST", 200, 100);
            }
            public String backendId() { return "SELFTEST"; }
        };

        KAIVehicleImageSearchEngine.EmbeddingProvider embedder = crop -> {
            // 50px crop = Probe vehicle A, 60px crop = distractor vehicle B.
            float[] v = crop.getWidth() <= 55 ? new float[]{1f, 0f} : new float[]{0f, 1f};
            return new KAIVehicleReIdModel.Embedding(v, 0.05, 0.05, "SELFTEST");
        };
        KAIVehicleImageSearchEngine imageEngine = new KAIVehicleImageSearchEngine(detector, embedder, 0f);
        KAIVehicleImageSearchEngine.Probe probe = new KAIVehicleImageSearchEngine.Probe(new float[]{1f, 0f}, 2, 0.1, "SELFTEST");

        KAIVideoFrameDecoder decoder = new KAIVideoFrameDecoder() {
            public String backendId() { return "SELFTEST_VIDEO"; }
            public VideoInfo probe(Path source) { return new VideoInfo(source, 200, 100, 1_000_000L, 4.0, 3, "self", backendId()); }
            public DecodeStats decode(Path source, DecodeRequest request, FrameConsumer consumer) throws Exception {
                long[] ts = {0L, 250_000L, 500_000L};
                int emitted = 0;
                long first = -1L, last = -1L;
                for (int i = 0; i < ts.length; i++) {
                    if (ts[i] < request.startTimestampUs()) continue;
                    if (request.boundedEnd() && ts[i] >= request.endTimestampUs()) break;
                    emitted++;
                    if (first < 0L) first = ts[i];
                    last = ts[i];
                    if (!consumer.onFrame(new Frame(i, i, ts[i], image(i + 1)))) break;
                }
                return new DecodeStats(probe(source), emitted, first, last, false, 1.0);
            }
        };

        KAIVehicleVideoSearchEngine engine = new KAIVehicleVideoSearchEngine(imageEngine, decoder);
        var trackerCfg = new KAIVehicleTracker.Config(0.02, 1.75, 3.0, 0.15, 1_500_000L);
        var cfg = new KAIVehicleVideoSearchEngine.Config(250, 0, 10, true, trackerCfg, 10);
        var result = engine.search(probe, Path.of("vehicle-selftest.mp4"), cfg);

        if (result.analyzedFrames() != 3) throw new AssertionError("analyzed=" + result.analyzedFrames());
        if (result.candidateObservations() != 5) throw new AssertionError("candidates=" + result.candidateObservations());
        if (result.createdTracks() != 2 || result.uniqueTracks() != 2) throw new AssertionError("tracks=" + result.createdTracks() + "/" + result.uniqueTracks());
        if (result.peakActiveTracks() != 2) throw new AssertionError("peak=" + result.peakActiveTracks());
        if (result.tracks().size() != 2) throw new AssertionError("track summaries=" + result.tracks().size());

        var top = result.tracks().get(0);
        if (top.observationCount() != 3) throw new AssertionError("top observations=" + top.observationCount());
        if (top.firstSeenUs() != 0L || top.lastSeenUs() != 500_000L) throw new AssertionError("times=" + top.firstSeenUs() + "/" + top.lastSeenUs());
        if (top.boxes().size() != 3) throw new AssertionError("boxes=" + top.boxes().size());
        int[] expectedX = {10, 15, 20};
        for (int i = 0; i < expectedX.length; i++) {
            if (top.boxes().get(i).detection().x() != expectedX[i]) throw new AssertionError("dynamic bbox x at " + i + " = " + top.boxes().get(i).detection().x());
        }
        long topTrackId = top.trackId();
        long topHitTrackId = result.hits().get(0).trackId();
        if (topHitTrackId != topTrackId) throw new AssertionError("top hit track mismatch " + topHitTrackId + " != " + topTrackId);

        var parsed = KAIVehicleVideoSearchEngine.parseTimeRange("00:00:00.250", "00:00:00.750");
        if (parsed.startUs() != 250_000L || parsed.endUs() != 750_000L) throw new AssertionError("timeslot parse=" + parsed);
        var ranged = engine.search(probe, Path.of("vehicle-selftest.mp4"), cfg, parsed);
        if (ranged.decodeStats().emittedFrames() != 2 || ranged.analyzedFrames() != 2) {
            throw new AssertionError("ranged frames=" + ranged.decodeStats().emittedFrames() + "/" + ranged.analyzedFrames());
        }
        if (ranged.timeRange().startUs() != 250_000L || ranged.timeRange().endUs() != 750_000L) {
            throw new AssertionError("effective range=" + ranged.timeRange());
        }
        var rangedTop = ranged.tracks().get(0);
        if (rangedTop.firstSeenUs() != 250_000L || rangedTop.lastSeenUs() != 500_000L || rangedTop.observationCount() != 2) {
            throw new AssertionError("ranged track=" + rangedTop.firstSeenUs() + "/" + rangedTop.lastSeenUs() + "/" + rangedTop.observationCount());
        }

        System.out.println("[KAI-VEHICLE-VIDEO-SEARCH-SELFTEST] PASS frames=" + result.analyzedFrames()
                + " candidates=" + result.candidateObservations()
                + " tracks=" + result.uniqueTracks()
                + " topTrackId=" + top.trackId()
                + " firstSeen=" + top.firstSeenText()
                + " lastSeen=" + top.lastSeenText()
                + " observations=" + top.observationCount()
                + " dynamicX=10,15,20"
                + " timeslot=" + ranged.timeRange().startText() + ".." + ranged.timeRange().endText()
                + " rangedFrames=" + ranged.analyzedFrames()
                + " rangedObservations=" + rangedTop.observationCount()
                + " bestSimilarity=" + top.bestCosineSimilarity()
                + " version=V6.32.0");
    }
}
