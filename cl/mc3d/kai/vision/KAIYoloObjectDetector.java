package cl.mc3d.kai.vision;

import java.awt.*;
import java.awt.image.BufferedImage;
import java.util.*;

/**
 * Generic KAI YOLO/YOLOX object detector using the same native ONNX runtime as Vehicle.
 * One loaded model can be reused with different logical class filters (vehicle/person/etc.).
 */
public final class KAIYoloObjectDetector implements AutoCloseable {
    private final KAIYoloOnnxModel model;
    private final String family;
    private final int inputWidth;
    private final int inputHeight;

    public KAIYoloObjectDetector(KAIYoloOnnxModel model, String family) {
        this(model, family,
                Math.max(64, Integer.getInteger("kai.vehicle.detector.inputWidth", 640)),
                Math.max(64, Integer.getInteger("kai.vehicle.detector.inputHeight", 640)));
    }

    public KAIYoloObjectDetector(KAIYoloOnnxModel model, String family, int inputWidth, int inputHeight) {
        this.model = Objects.requireNonNull(model, "model");
        this.family = family == null ? "yolox" : family.trim().toLowerCase(Locale.ROOT);
        if (inputWidth <= 0 || inputHeight <= 0) throw new IllegalArgumentException("input size");
        this.inputWidth = inputWidth;
        this.inputHeight = inputHeight;
    }

    public KAIVehicleDetector.Result detect(BufferedImage image, Set<Integer> classIds,
                                            float confidenceThreshold, float nmsIouThreshold) {
        Objects.requireNonNull(image, "image");
        Set<Integer> ids = classIds == null || classIds.isEmpty() ? Set.of(0) : Set.copyOf(classIds);
        KAIYoloVehicleDecoder.Config cfg = new KAIYoloVehicleDecoder.Config(
                confidenceThreshold, nmsIouThreshold, ids, null);
        long t0 = System.nanoTime();
        if ("yolox".equals(family)) {
            KAIYoloXVehicleDetector.Pre p = KAIYoloXVehicleDetector.preprocess(image, inputWidth, inputHeight);
            double preMs = (System.nanoTime() - t0) / 1e6;
            KAIYoloOnnxModel.Run run = model.run(p.nchw(), inputWidth, inputHeight);
            long td = System.nanoTime();
            KAIYoloVehicleDecoder.Geometry g = new KAIYoloVehicleDecoder.Geometry(
                    image.getWidth(), image.getHeight(), inputWidth, inputHeight, p.scale(), 0, 0);
            var detections = KAIYoloXVehicleDecoder.decode(run.outputs(), g, cfg);
            double decodeMs = (System.nanoTime() - td) / 1e6;
            return new KAIVehicleDetector.Result(detections, preMs, run.inferenceMs(), decodeMs,
                    "YOLOX/" + run.backend(), inputWidth, inputHeight);
        }

        Letterbox lb = preprocessYolo(image, inputWidth, inputHeight);
        double preMs = (System.nanoTime() - t0) / 1e6;
        KAIYoloOnnxModel.Run run = model.run(lb.nchw, inputWidth, inputHeight);
        long td = System.nanoTime();
        KAIYoloVehicleDecoder.Geometry g = new KAIYoloVehicleDecoder.Geometry(
                image.getWidth(), image.getHeight(), inputWidth, inputHeight, lb.scale, lb.padX, lb.padY);
        var detections = KAIYoloVehicleDecoder.decode(run.outputs(), g, cfg);
        double decodeMs = (System.nanoTime() - td) / 1e6;
        return new KAIVehicleDetector.Result(detections, preMs, run.inferenceMs(), decodeMs,
                run.backend(), inputWidth, inputHeight);
    }

    public String backendId() { return ("yolox".equals(family) ? "YOLOX/" : "") + model.backendId(); }

    private record Letterbox(float[] nchw, float scale, float padX, float padY) { }

    private static Letterbox preprocessYolo(BufferedImage src, int iw, int ih) {
        float scale = Math.min(iw / (float) src.getWidth(), ih / (float) src.getHeight());
        int rw = Math.max(1, Math.round(src.getWidth() * scale));
        int rh = Math.max(1, Math.round(src.getHeight() * scale));
        float px = (iw - rw) / 2f, py = (ih - rh) / 2f;
        BufferedImage canvas = new BufferedImage(iw, ih, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = canvas.createGraphics();
        try {
            g.setColor(new Color(114, 114, 114));
            g.fillRect(0, 0, iw, ih);
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(src, Math.round(px), Math.round(py), rw, rh, null);
        } finally { g.dispose(); }
        int plane = iw * ih;
        float[] out = new float[3 * plane];
        int[] rgb = canvas.getRGB(0, 0, iw, ih, null, 0, iw);
        for (int i = 0; i < rgb.length; i++) {
            int v = rgb[i];
            out[i] = ((v >>> 16) & 255) / 255f;
            out[plane + i] = ((v >>> 8) & 255) / 255f;
            out[2 * plane + i] = (v & 255) / 255f;
        }
        return new Letterbox(out, scale, Math.round(px), Math.round(py));
    }

    @Override public void close() { model.close(); }
}
