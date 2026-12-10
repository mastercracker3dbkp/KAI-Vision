package cl.mc3d.kai.face;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.util.*;

/**
 * V6.32.0 robust neural multi-face detector frontend for SCRFD-class ONNX models.
 * Implements InsightFace-compatible preprocessing and distance-to-box/keypoint decoding.
 */
public final class KAIScrfdFaceDetector implements KAIFaceDetector {
    public record Config(int inputWidth,
                         int inputHeight,
                         float scoreThreshold,
                         double nmsIou,
                         int preNmsTopK,
                         int maxDetections) {
        public Config {
            if (inputWidth <= 0 || inputHeight <= 0) throw new IllegalArgumentException("input size");
            if (!(scoreThreshold >= 0f && scoreThreshold <= 1f)) throw new IllegalArgumentException("scoreThreshold");
            if (!(nmsIou >= 0.0 && nmsIou <= 1.0)) throw new IllegalArgumentException("nmsIou");
            if (preNmsTopK < 0 || maxDetections < 0) throw new IllegalArgumentException("topK");
        }
        public static Config defaults() {
            return new Config(
                    Integer.getInteger("kai.face.scrfd.inputWidth", 640),
                    Integer.getInteger("kai.face.scrfd.inputHeight", 640),
                    Float.parseFloat(System.getProperty("kai.face.scrfd.scoreThreshold", "0.50")),
                    Double.parseDouble(System.getProperty("kai.face.scrfd.nmsIou", "0.40")),
                    Integer.getInteger("kai.face.scrfd.preNmsTopK", 2000),
                    Integer.getInteger("kai.face.scrfd.maxDetections", 500));
        }
    }

    private record Prepared(float[] nchw, double scale, int resizedWidth, int resizedHeight) { }

    private final KAIScrfdInferenceModel model;
    private final Config config;

    public KAIScrfdFaceDetector(KAIScrfdInferenceModel model) { this(model, Config.defaults()); }
    public KAIScrfdFaceDetector(KAIScrfdInferenceModel model, Config config) {
        this.model = Objects.requireNonNull(model, "model");
        this.config = Objects.requireNonNull(config, "config");
    }

    @Override public String backendId() { return "SCRFD_NEURAL/" + model.backendId(); }

    @Override
    public DetectionBatch detectFaces(BufferedImage image) {
        Objects.requireNonNull(image, "image");
        long totalStart = System.nanoTime();
        Prepared p = prepare(image, config.inputWidth(), config.inputHeight());
        KAIScrfdInferenceModel.Run run = model.run(p.nchw(), config.inputWidth(), config.inputHeight());
        List<KAIFaceDetection> raw = decode(run.outputs(), image.getWidth(), image.getHeight(), p.scale());
        raw.sort(Comparator.comparingDouble(KAIFaceDetection::score).reversed());
        if (config.preNmsTopK() > 0 && raw.size() > config.preNmsTopK()) {
            raw = new ArrayList<>(raw.subList(0, config.preNmsTopK()));
        }
        KAIFaceDetectionPolicy.SuppressionResult nms = KAIFaceDetectionPolicy.suppressDuplicates(raw, config.nmsIou());
        List<KAIFaceDetection> kept = nms.detections();
        if (config.maxDetections() > 0 && kept.size() > config.maxDetections()) {
            kept = List.copyOf(kept.subList(0, config.maxDetections()));
        }
        double totalMs = (System.nanoTime() - totalStart) / 1e6;
        String policy = String.format(Locale.ROOT,
                "SCRFD letterboxTopLeft=%dx%d resized=%dx%d scale=%.6f score>=%.3f nmsIou=%.3f preTopK=%d max=%d inferenceMs=%.3f landmarks5=%s",
                config.inputWidth(), config.inputHeight(), p.resizedWidth(), p.resizedHeight(), p.scale(),
                config.scoreThreshold(), config.nmsIou(), config.preNmsTopK(), config.maxDetections(),
                run.inferenceMs(), hasLandmarkOutputs(run.outputs()));
        return new DetectionBatch(kept, backendId(), image.getWidth(), image.getHeight(), totalMs,
                nms.suppressed(), policy);
    }

    private List<KAIFaceDetection> decode(Map<String, KAIScrfdInferenceModel.Tensor> outputs,
                                          int sourceWidth,
                                          int sourceHeight,
                                          double scale) {
        List<KAIScrfdInferenceModel.Tensor> ordered = new ArrayList<>(outputs.values());
        int outputCount = ordered.size();
        final int fmc;
        final int[] strides;
        final int anchors;
        final boolean useKps;
        if (outputCount == 6 || outputCount == 9) {
            fmc = 3; strides = new int[]{8,16,32}; anchors = 2; useKps = outputCount == 9;
        } else if (outputCount == 10 || outputCount == 15) {
            fmc = 5; strides = new int[]{8,16,32,64,128}; anchors = 1; useKps = outputCount == 15;
        } else {
            throw new IllegalArgumentException("unsupported SCRFD output count=" + outputCount + " expected 6/9/10/15 names=" + outputs.keySet());
        }

        List<KAIFaceDetection> found = new ArrayList<>();
        for (int level=0; level<fmc; level++) {
            int stride = strides[level];
            KAIScrfdInferenceModel.Tensor scoreTensor = ordered.get(level);
            KAIScrfdInferenceModel.Tensor bboxTensor = ordered.get(level + fmc);
            KAIScrfdInferenceModel.Tensor kpsTensor = useKps ? ordered.get(level + fmc*2) : null;
            float[] scores = scoreTensor.dataInternal();
            float[] boxes = bboxTensor.dataInternal();
            float[] kps = kpsTensor == null ? null : kpsTensor.dataInternal();
            int fh = config.inputHeight() / stride;
            int fw = config.inputWidth() / stride;
            int expected = fh * fw * anchors;
            int n = inferRows(scoreTensor.shape(), scores.length, 1);
            int bn = inferRows(bboxTensor.shape(), boxes.length, 4);
            if (n != bn || n != expected) {
                throw new IllegalArgumentException("SCRFD level stride="+stride+" rows score="+n+" bbox="+bn+" expected="+expected+
                        " scoreShape="+Arrays.toString(scoreTensor.shape())+" bboxShape="+Arrays.toString(bboxTensor.shape()));
            }
            if (kps != null && inferRows(kpsTensor.shape(), kps.length, 10) != n) {
                throw new IllegalArgumentException("SCRFD keypoint row mismatch stride=" + stride);
            }
            for (int row=0; row<n; row++) {
                float score = scores[row];
                if (!Float.isFinite(score) || score < config.scoreThreshold()) continue;
                int cell = row / anchors;
                int gx = cell % fw;
                int gy = cell / fw;
                float cx = gx * stride;
                float cy = gy * stride;
                int bi = row * 4;
                double x1 = (cx - boxes[bi] * stride) / scale;
                double y1 = (cy - boxes[bi+1] * stride) / scale;
                double x2 = (cx + boxes[bi+2] * stride) / scale;
                double y2 = (cy + boxes[bi+3] * stride) / scale;
                int ix1 = clamp((int)Math.floor(x1), 0, Math.max(0, sourceWidth-1));
                int iy1 = clamp((int)Math.floor(y1), 0, Math.max(0, sourceHeight-1));
                int ix2 = clamp((int)Math.ceil(x2), ix1+1, sourceWidth);
                int iy2 = clamp((int)Math.ceil(y2), iy1+1, sourceHeight);
                if (ix2 <= ix1 || iy2 <= iy1) continue;
                KAISFaceLandmarks5 landmarks = null;
                if (kps != null) {
                    int ki = row * 10;
                    float[] xy = new float[10];
                    for (int j=0;j<5;j++) {
                        xy[j*2] = (float)((cx + kps[ki+j*2] * stride) / scale);
                        xy[j*2+1] = (float)((cy + kps[ki+j*2+1] * stride) / scale);
                    }
                    // SCRFD order: image-left eye, image-right eye, nose, image-left mouth, image-right mouth.
                    landmarks = new KAISFaceLandmarks5(xy[0],xy[1],xy[2],xy[3],xy[4],xy[5],xy[6],xy[7],xy[8],xy[9]);
                }
                found.add(new KAIFaceDetection(ix1, iy1, ix2-ix1, iy2-iy1, 1, score, backendId(), landmarks));
            }
        }
        return found;
    }

    private static int inferRows(int[] shape, int length, int columns) {
        if (length % columns != 0) throw new IllegalArgumentException("tensor length not divisible by columns");
        return length / columns;
    }

    private static Prepared prepare(BufferedImage src, int targetWidth, int targetHeight) {
        double srcRatio = src.getHeight() / (double) src.getWidth();
        double modelRatio = targetHeight / (double) targetWidth;
        int rw, rh;
        if (srcRatio > modelRatio) {
            rh = targetHeight;
            rw = Math.max(1, (int)(rh / srcRatio));
        } else {
            rw = targetWidth;
            rh = Math.max(1, (int)(rw * srcRatio));
        }
        double scale = rh / (double) src.getHeight();
        BufferedImage resized = new BufferedImage(rw, rh, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = resized.createGraphics();
        try {
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(src, 0, 0, rw, rh, null);
        } finally { g.dispose(); }

        int plane = targetWidth * targetHeight;
        float[] out = new float[3 * plane]; // default zero padding = (127.5-normalized source is not zero!)
        // InsightFace pads uint8 zeros BEFORE normalization. Therefore padded pixels become -0.99609375.
        float pad = (0.0f - 127.5f) / 128.0f;
        Arrays.fill(out, pad);
        for (int y=0;y<rh;y++) for (int x=0;x<rw;x++) {
            int rgb = resized.getRGB(x,y);
            int idx = y * targetWidth + x;
            out[idx] = (((rgb>>>16)&255) - 127.5f) / 128.0f;
            out[plane+idx] = (((rgb>>>8)&255) - 127.5f) / 128.0f;
            out[2*plane+idx] = ((rgb&255) - 127.5f) / 128.0f;
        }
        return new Prepared(out, scale, rw, rh);
    }

    private static boolean hasLandmarkOutputs(Map<String,KAIScrfdInferenceModel.Tensor> outputs) {
        return outputs.size() == 9 || outputs.size() == 15;
    }
    private static int clamp(int v,int lo,int hi){return Math.max(lo,Math.min(hi,v));}
}
