package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIVideoFrameDecoder;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Synthetic end-to-end test: Re-ID gate -> historical pixels -> ANPR -> evidence consensus. */
public final class KAIVehiclePlateAssociationEngineSelfTest {
    private KAIVehiclePlateAssociationEngineSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path a = Files.createTempFile("kai-plate-assoc-a-", ".mp4");
        Path b = Files.createTempFile("kai-plate-assoc-b-", ".mp4");
        Path c = Files.createTempFile("kai-plate-assoc-c-", ".mp4");
        try {
            BufferedImage frameA = sceneWithVehicle("ABCD12");
            BufferedImage frameB = sceneWithVehicle("ABCD12");
            BufferedImage frameC = sceneWithVehicle("WXYZ34");
            FakeDecoder decoder = new FakeDecoder(Map.of(
                    a.toAbsolutePath().normalize(), frameA,
                    b.toAbsolutePath().normalize(), frameB,
                    c.toAbsolutePath().normalize(), frameC));
            KAIVehiclePlateRecognizer recognizer = new KAIVehiclePlateRecognizer(
                    new KAIVehiclePlateRecognizer.Config(10, 0.25f, 0.35f, 5, 8, "CL"));
            KAIVehiclePlateAssociationEngine.Config cfg = new KAIVehiclePlateAssociationEngine.Config(
                    0.90f, 8, 3, 10_000L, 20_000L, 1,
                    2, 2, 0.95f, 0.05f);
            KAIVehiclePlateAssociationEngine engine = new KAIVehiclePlateAssociationEngine(decoder, recognizer, cfg);
            var direct = recognizer.recognizeScene(frameA,
                    List.of(new KAIVehicleDetection(70,55,360,190,0.97f,2,"car"))).bestReadable();
            if (direct == null) throw new AssertionError("direct ANPR precondition failed");
            String expectedPlate = direct.plateText();

            KAIVehicleVisualIndex.Entry e1 = entry(a, 1L);
            KAIVehicleVisualIndex.Entry e2 = entry(b, 2L);
            KAIVehicleVisualIndex.Entry e3 = entry(c, 3L);
            KAIVehicleVisualIndex.Match m1 = new KAIVehicleVisualIndex.Match(1, 0.95f, 0.05f, e1);
            KAIVehicleVisualIndex.Match m2 = new KAIVehicleVisualIndex.Match(2, 0.92f, 0.08f, e2);
            KAIVehicleVisualIndex.Match m3 = new KAIVehicleVisualIndex.Match(3, 0.70f, 0.30f, e3);
            KAIVehicleVisualIndex.Query q = KAIVehicleVisualIndex.Query.defaults();
            KAIVehicleVisualIndex.SearchResult search = new KAIVehicleVisualIndex.SearchResult(
                    3, 3, 3, 0, 0.95f, 0.1, q, List.of(m1, m2, m3));

            var result = engine.associate(search);
            if (result.qualifyingMatches() != 2) throw new AssertionError("relative rank gate expected 2 qualifying tracks: " + result.qualifyingMatches());
            if (result.tracksScanned() != 2) throw new AssertionError("expected two scanned tracks");
            if (result.readableEvidence() < 2) throw new AssertionError("expected repeated readable ANPR evidence");
            var best = result.bestPlateCandidate();
            if (best == null) throw new AssertionError("expected plate candidate");
            if (!expectedPlate.equals(best.plateText())) throw new AssertionError("association changed ANPR reading expected=" + expectedPlate + " actual=" + best.plateText());
            if (best.evidence().stream().anyMatch(ev -> ev.source().equals(c.toAbsolutePath().normalize())))
                throw new AssertionError("below-threshold Re-ID track leaked into ANPR evidence");
            if (best.distinctTracks() != 2) throw new AssertionError("expected two independent tracks");
            if (best.consensusLevel() != KAIVehiclePlateAssociationEngine.ConsensusLevel.MULTI_TRACK)
                throw new AssertionError("expected MULTI_TRACK consensus, got " + best.consensusLevel());
            if (result.decision() != KAIVehiclePlateAssociationEngine.Decision.CONFIRMED_MULTI_TRACK)
                throw new AssertionError("expected CONFIRMED_MULTI_TRACK, got " + result.decision());
            if (!expectedPlate.equals(result.selectedPlateText()))
                throw new AssertionError("expected selected plate after consensus");
            if (result.conflictingCandidates()) throw new AssertionError("unexpected conflict");
            if (Math.abs(best.bestVehicleRelativeRank() - 1f) > 1e-6f) throw new AssertionError("rank1 must normalize to 1");
            if (!result.earlyStopped()) throw new AssertionError("multi-track consensus should early-stop the bounded scan");
            if (result.decoderInvocations() != 2) throw new AssertionError("expected exactly two decoder invocations before consensus: " + result.decoderInvocations());

            // The second identical query must reuse pixel ANPR results without reopening video frames.
            var cached = engine.associate(search);
            if (cached.cacheHits() < 2) throw new AssertionError("expected ANPR observation cache hits: " + cached.cacheHits());
            if (cached.decoderInvocations() != 0) throw new AssertionError("cache hit should avoid decoder invocations: " + cached.decoderInvocations());
            if (cached.framesDecoded() != 0) throw new AssertionError("cache hit should avoid frame decode: " + cached.framesDecoded());
            if (!expectedPlate.equals(cached.selectedPlateText())) throw new AssertionError("cached result changed selected plate");

            // Dense timestamps from the same track are quality-ranked but temporally spaced before decode.
            KAIVehicleVisualIndex.Entry dense = denseEntry(a, 10L);
            KAIVehicleVisualIndex.Match dm = new KAIVehicleVisualIndex.Match(1, 0.95f, 0.05f, dense);
            KAIVehicleVisualIndex.SearchResult denseSearch = new KAIVehicleVisualIndex.SearchResult(
                    1, 1, 1, 0, 0.95f, 0.1, q, List.of(dm));
            var denseResult = engine.associate(denseSearch);
            if (denseResult.observationsSkippedBySpacing() < 2)
                throw new AssertionError("expected close observations to be skipped before decode: " + denseResult.observationsSkippedBySpacing());
            if (denseResult.observationsAttempted() != 1)
                throw new AssertionError("expected one spaced observation attempt, got " + denseResult.observationsAttempted());

            // Contradictory equally-supported single observations must not produce a selected plate.
            KAIVehiclePlateAssociationEngine conflictEngine = new KAIVehiclePlateAssociationEngine(
                    decoder, recognizer,
                    new KAIVehiclePlateAssociationEngine.Config(0.90f, 8, 3, 10_000L, 20_000L, 1,
                            2, 2, 0.99f, 1.0f));
            KAIVehicleVisualIndex.Match cm1 = new KAIVehicleVisualIndex.Match(1, 0.95f, 0.05f, e1);
            KAIVehicleVisualIndex.Match cm2 = new KAIVehicleVisualIndex.Match(2, 0.94f, 0.06f, e3);
            KAIVehicleVisualIndex.SearchResult conflictingSearch = new KAIVehicleVisualIndex.SearchResult(
                    2, 2, 2, 0, 0.95f, 0.1, q, List.of(cm1, cm2));
            var conflict = conflictEngine.associate(conflictingSearch);
            if (conflict.decision() != KAIVehiclePlateAssociationEngine.Decision.CONFLICTING_PLATE_READINGS)
                throw new AssertionError("expected conflict decision, got " + conflict.decision());
            if (conflict.hasSelectedPlate()) throw new AssertionError("conflicting evidence must not select a plate");

            System.out.println("[KAI-VEHICLE-PLATE-ASSOCIATION-SELFTEST] PASS plate=" + best.plateText()
                    + " qualifying=" + result.qualifyingMatches()
                    + " readableEvidence=" + result.readableEvidence()
                    + " distinctTracks=" + best.distinctTracks()
                    + " consensus=" + best.consensusLevel()
                    + " decision=" + result.decision()
                    + " conflictDecision=" + conflict.decision()
                    + " cacheHits=" + cached.cacheHits()
                    + " decoderInvocations.cached=" + cached.decoderInvocations()
                    + " skippedBySpacing=" + denseResult.observationsSkippedBySpacing()
                    + " earlyStopped=" + result.earlyStopped()
                    + " relativeThreshold=" + result.config().relativeRankThreshold()
                    + " policy=" + result.policy()
                    + " version=" + KAIVehiclePlateAssociationEngine.BUILD);
        } finally {
            Files.deleteIfExists(a);
            Files.deleteIfExists(b);
            Files.deleteIfExists(c);
        }
    }

    private static KAIVehicleVisualIndex.Entry entry(Path source, long trackId) {
        var box = new KAIVehicleVisualIndex.TimedBox(1_000_000L, 70, 55, 360, 190, 0.97f, 2, "car");
        return new KAIVehicleVisualIndex.Entry("Z1", "C" + trackId, source,
                -1L, -1L, Instant.parse("2026-09-18T12:00:00Z"), trackId,
                1_000_000L, 1_000_000L, 1, 2, "car", 0.97f,
                new float[]{1f, 0f, 0f, 0f}, List.of(box));
    }

    private static KAIVehicleVisualIndex.Entry denseEntry(Path source, long trackId) {
        var b1 = new KAIVehicleVisualIndex.TimedBox(1_000_000L, 70, 55, 360, 190, 0.97f, 2, "car");
        var b2 = new KAIVehicleVisualIndex.TimedBox(1_050_000L, 70, 55, 350, 185, 0.95f, 2, "car");
        var b3 = new KAIVehicleVisualIndex.TimedBox(1_100_000L, 70, 55, 340, 180, 0.93f, 2, "car");
        return new KAIVehicleVisualIndex.Entry("Z1", "C" + trackId, source,
                -1L, -1L, Instant.parse("2026-09-18T12:00:00Z"), trackId,
                1_000_000L, 1_100_000L, 3, 2, "car", 0.97f,
                new float[]{1f, 0f, 0f, 0f}, List.of(b1, b2, b3));
    }

    private static BufferedImage sceneWithVehicle(String plate) {
        BufferedImage scene = new BufferedImage(520, 300, BufferedImage.TYPE_INT_RGB);
        Graphics2D gs = scene.createGraphics();
        try {
            gs.setColor(Color.DARK_GRAY); gs.fillRect(0, 0, scene.getWidth(), scene.getHeight());
            BufferedImage car = new BufferedImage(360, 190, BufferedImage.TYPE_INT_RGB);
            Graphics2D g = car.createGraphics();
            try {
                g.setColor(new Color(70, 80, 90)); g.fillRect(0, 0, car.getWidth(), car.getHeight());
                g.setColor(new Color(35, 40, 45)); g.fillRect(15, 28, 330, 145);
                int px = 88, py = 118, pw = 184, ph = 48;
                g.setColor(Color.WHITE); g.fillRoundRect(px, py, pw, ph, 5, 5);
                g.setColor(Color.BLACK); g.setStroke(new BasicStroke(2f)); g.drawRoundRect(px, py, pw, ph, 5, 5);
                g.setFont(new Font("SansSerif", Font.BOLD, 31));
                g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
                FontMetrics fm = g.getFontMetrics();
                int tx = px + (pw - fm.stringWidth(plate)) / 2;
                int ty = py + (ph - fm.getHeight()) / 2 + fm.getAscent();
                g.drawString(plate, tx, ty);
            } finally { g.dispose(); }
            gs.drawImage(car, 70, 55, null);
        } finally { gs.dispose(); }
        return scene;
    }

    private static final class FakeDecoder implements KAIVideoFrameDecoder {
        private final Map<Path, BufferedImage> frames;
        FakeDecoder(Map<Path, BufferedImage> frames) { this.frames = new HashMap<>(frames); }
        @Override public String backendId() { return "SELFTEST_FAKE_DECODER"; }
        @Override public VideoInfo probe(Path source) {
            BufferedImage image = frames.get(source.toAbsolutePath().normalize());
            if (image == null) throw new IllegalArgumentException("unknown source " + source);
            return new VideoInfo(source, image.getWidth(), image.getHeight(), 2_000_000L, 30.0, 60L, "fake", backendId());
        }
        @Override public DecodeStats decode(Path source, DecodeRequest request, FrameConsumer consumer) throws Exception {
            BufferedImage image = frames.get(source.toAbsolutePath().normalize());
            if (image == null) throw new IllegalArgumentException("unknown source " + source);
            long ts = 1_000_000L;
            if (ts < request.startTimestampUs() || (request.boundedEnd() && ts >= request.endTimestampUs()))
                return new DecodeStats(probe(source), 0, -1L, -1L, false, 0.01);
            boolean keep = consumer.onFrame(new Frame(0L, 0L, ts, image));
            return new DecodeStats(probe(source), 1, ts, ts, !keep, 0.01);
        }
    }
}
