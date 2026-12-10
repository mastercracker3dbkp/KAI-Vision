package cl.mc3d.kai.vision;

import java.awt.Color;
import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.List;

/** Deterministic V6.32.0 colour-prefilter safety/ordering test. */
public final class KAIVehicleVisualPrefilterSelfTest {
    public static void main(String[] args) {
        BufferedImage probe = solid(80, 50, new Color(230, 105, 24));
        BufferedImage target = new BufferedImage(480, 180, BufferedImage.TYPE_INT_RGB);
        fill(target, 0, 0, target.getWidth(), target.getHeight(), new Color(35, 35, 35));
        Color[] colors = {
                new Color(232, 108, 28), // orange: intended vehicle
                new Color(210, 76, 25),  // reddish orange: plausible
                new Color(35, 90, 210),
                new Color(45, 155, 70),
                new Color(145, 145, 145),
                new Color(25, 25, 25),
                new Color(225, 225, 225),
                new Color(125, 55, 165)
        };
        ArrayList<KAIVehicleDetection> detections = new ArrayList<>();
        for (int i = 0; i < colors.length; i++) {
            int x = 10 + (i % 4) * 115;
            int y = 10 + (i / 4) * 85;
            fill(target, x, y, 90, 60, colors[i]);
            detections.add(new KAIVehicleDetection(x, y, 90, 60, 0.9f - i * 0.02f, 2, "car"));
        }
        var sig = KAIVehicleVisualPrefilter.signature(probe);
        var cfg = new KAIVehicleVisualPrefilter.Config(true, 0.80f, 2, 0.10f, 0.05f);
        var selection = KAIVehicleVisualPrefilter.select(sig, target, detections, cfg);
        check(selection.stats().applied(), "prefilter should apply");
        check(selection.rankedByColor().get(0).detection() == detections.get(0), "orange candidate must rank first by colour");
        check(selection.rankedByColor().get(0).relativeColorScore() > 0.999f, "best relative colour score");
        check(selection.selected().size() >= 2, "safety top-K must be retained");
        check(selection.selected().size() < detections.size(), "unrelated colours should be filtered before Re-ID");
        check(selection.selected().contains(selection.rankedByColor().get(0)), "best candidate retained");

        var bypassCfg = new KAIVehicleVisualPrefilter.Config(true, 0.80f, 10, 0.10f, 0.05f);
        var bypass = KAIVehicleVisualPrefilter.select(sig, target, detections, bypassCfg);
        check(!bypass.stats().applied(), "candidate set <= safetyTopK should bypass");
        check(bypass.selected().size() == detections.size(), "bypass must preserve every candidate");

        System.out.println("[KAI-VEHICLE-COLOR-PREFILTER-SELFTEST] PASS detected="+detections.size()
                +" selected="+selection.selected().size()
                +" filtered="+selection.stats().filteredCandidates()
                +" best="+selection.stats().bestColorSimilarity()
                +" probeReliability="+sig.reliability()
                +" safetyTopK="+cfg.safetyTopK()
                +" policy=PREFILTER_ONLY_REID_DECIDES_IDENTITY version="+KAIVehicleVisualPrefilter.BUILD);
    }

    private static BufferedImage solid(int w, int h, Color c) {
        BufferedImage image = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        fill(image, 0, 0, w, h, c);
        return image;
    }
    private static void fill(BufferedImage image, int x, int y, int w, int h, Color c) {
        for (int py = y; py < y + h; py++) for (int px = x; px < x + w; px++) image.setRGB(px, py, c.getRGB());
    }
    private static void check(boolean ok, String message) { if (!ok) throw new AssertionError(message); }
}
