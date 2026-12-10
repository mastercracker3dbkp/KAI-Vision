package cl.mc3d.kai.vision;

import java.awt.image.BufferedImage;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Baseline for adding learned object categories to YOLOX without modifying the
 * legacy vehicle decoder, Marqo, model weights, or inventory behavior.
 * Uses deterministic raw YOLOX P5 tensors: not a detector accuracy benchmark.
 */
public final class KAIMulticlassLearningBaselineSelfTest {
    private static int checks;
    private KAIMulticlassLearningBaselineSelfTest() { }

    private static void check(boolean ok, String label) {
        if (!ok) throw new AssertionError(label);
        checks++;
    }

    private static final int SIDE = 128;
    private static final int FEATURES = 85; // YOLOX COCO: xywh, objectness, 80 class scores
    private static final int ROWS = 16 * 16 + 8 * 8 + 4 * 4;
    private static final Set<Integer> MIXED = Set.of(0, 2, 46, 47, 58);

    private static void detection(float[] dst, int x, int y, float dx, float dy,
                                  int classId, float objectness, float classScore) {
        int row = y * 16 + x;
        int offset = row * FEATURES;
        dst[offset] = dx;
        dst[offset + 1] = dy;
        dst[offset + 2] = (float) Math.log(2);
        dst[offset + 3] = (float) Math.log(2);
        dst[offset + 4] = objectness;
        dst[offset + 5 + classId] = classScore;
    }

    public static void main(String[] args) {
        String oldNms = System.getProperty("kai.vehicle.detector.crossClassNms");
        try {
            System.setProperty("kai.vehicle.detector.crossClassNms", "true");
            float[] values = new float[ROWS * FEATURES];
            // One person and one potted plant overlap completely. Both must survive.
            detection(values, 2, 2, .5f, .5f, 0, .99f, .99f);
            detection(values, 3, 2, -.5f, .5f, 58, .98f, .99f);
            // Duplicate person must NOT survive same-class NMS.
            detection(values, 2, 3, .5f, -.5f, 0, .90f, .95f);
            detection(values, 9, 2, .5f, .5f, 47, .98f, .96f); // apple
            detection(values, 9, 8, .5f, .5f, 46, .99f, .97f); // banana
            detection(values, 3, 9, .5f, .5f, 2, .97f, .95f);  // car
            Map<String, KAIYoloOnnxModel.Tensor> output = Map.of("output",
                    new KAIYoloOnnxModel.Tensor(new int[]{1, ROWS, FEATURES}, values));
            KAIYoloVehicleDecoder.Geometry geom = new KAIYoloVehicleDecoder.Geometry(
                    SIDE, SIDE, SIDE, SIDE, 1f, 0f, 0f);
            var config = new KAIYoloVehicleDecoder.Config(.5f, .45f, MIXED, true);
            List<KAIVehicleDetection> detections = KAIYoloXVehicleDecoder.decode(output, geom, config);
            check(detections.size() == 5, "5 mixed objects with person duplicate suppressed: " + detections);
            Set<Integer> classes = new HashSet<>();
            for (KAIVehicleDetection d : detections) {
                check(d.x() >= 0 && d.y() >= 0 && d.x2() <= SIDE && d.y2() <= SIDE,
                        "bounded coordinates");
                check(d.confidence() >= .5f, "filtered confidence");
                classes.add(d.classId());
            }
            check(classes.equals(MIXED), "person + plant + apple + banana + car retained");
            check(detections.stream().filter(d -> d.classId() == 0).count() == 1,
                    "same-class NMS suppressed duplicate person");
            check(detections.stream().anyMatch(d -> d.classId() == 58),
                    "overlapping plant not removed by vehicle cross-class NMS");

            var subset = KAIYoloXVehicleDecoder.decode(output, geom,
                    new KAIYoloVehicleDecoder.Config(.5f, .45f, Set.of(0, 58), true));
            check(subset.size() == 2, "generic class filter works");
            var legacy = KAIYoloXVehicleDecoder.decode(output, geom,
                    new KAIYoloVehicleDecoder.Config(.5f, .45f, Set.of(2), true));
            check(legacy.size() == 1 && legacy.get(0).classId() == 2,
                    "vehicle-only filter remains stable");
            check("class-47".equals(KAIYoloVehicleDecoder.cocoName(47)),
                    "fruit class label is generic: external model label map required");
            check("person".equals(KAIYoloVehicleDecoder.cocoName(0)),
                    "existing person class label preserved");

            BufferedImage image = new BufferedImage(4, 2, BufferedImage.TYPE_INT_RGB);
            image.setRGB(0, 0, 0x112233);
            KAIYoloXVehicleDetector.Pre pre = KAIYoloXVehicleDetector.preprocess(image, 8, 8);
            float[] chw = pre.nchw();
            int plane = 64;
            check(chw[0] == 0x33 && chw[plane] == 0x22 && chw[2 * plane] == 0x11,
                    "YOLOX BGR unnormalized preprocessing unchanged");
            check(chw[4 * 8] == 114 && chw[plane + 4 * 8] == 114,
                    "YOLOX top-left padding unchanged");

            System.out.println("[KAI-MULTICLASS-LEARNING-BASELINE] PASS checks=" + checks
                    + " decoded=" + detections.size()
                    + " vehicleLegacy=PASS nms=PASS sourceModelsUnchanged=true"
                    + " trainingCertified=false actualModelExecuted=false");
        } finally {
            if (oldNms == null) System.clearProperty("kai.vehicle.detector.crossClassNms");
            else System.setProperty("kai.vehicle.detector.crossClassNms", oldNms);
        }
    }
}
