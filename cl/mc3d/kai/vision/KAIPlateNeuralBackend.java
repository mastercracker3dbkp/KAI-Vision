package cl.mc3d.kai.vision;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Optional V6.32.0 legacy plate detector / compatibility backend.
 *
 * It reuses KAI's dependency-free ONNX executor, which already follows the
 * CUDA-first -> CPU-fallback policy. The plate detector accepts common YOLOX
 * raw outputs and decoded YOLOv5/v8/v11-style outputs. The OCR side accepts
 * CTC logits/probabilities in [T,C], [1,T,C], [C,T] or [1,C,T] form.
 *
 * Missing/unsupported models are non-fatal: KAIVehiclePlateRecognizer keeps
 * its classical Java detector/OCR as the final cross-platform fallback.
 */
public final class KAIPlateNeuralBackend implements AutoCloseable {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final String BACKEND = "KAI_NEURAL_ANPR_ONNX_CUDA_THEN_CPU_V2";

    public record PlateDetection(int x, int y, int width, int height,
                                 float confidence, String backend) {
        public PlateDetection {
            if (x < 0 || y < 0 || width <= 0 || height <= 0) throw new IllegalArgumentException("bbox");
            if (!Float.isFinite(confidence)) throw new IllegalArgumentException("confidence");
            backend = backend == null ? "" : backend;
        }
    }

    public record OcrResult(String rawText, float confidence, int characters,
                            int timesteps, int classes, String backend) {
        public OcrResult {
            rawText = sanitize(rawText);
            if (!Float.isFinite(confidence)) confidence = 0f;
            confidence = Math.max(0f, Math.min(1f, confidence));
            backend = backend == null ? "" : backend;
        }
    }

    public record Status(boolean enabled,
                         boolean detectorAvailable,
                         boolean ocrAvailable,
                         Path detectorModel,
                         Path ocrModel,
                         String detectorBackend,
                         String ocrBackend,
                         String detectorError,
                         String ocrError) { }

    private final KAIYoloOnnxModel detectorModel;
    private final KAIYoloOnnxModel ocrModel;
    private final Path detectorPath;
    private final Path ocrPath;
    private final String detectorError;
    private final String ocrError;

    private KAIPlateNeuralBackend(KAIYoloOnnxModel detectorModel, Path detectorPath, String detectorError,
                                  KAIYoloOnnxModel ocrModel, Path ocrPath, String ocrError) {
        this.detectorModel = detectorModel;
        this.detectorPath = detectorPath;
        this.detectorError = detectorError == null ? "" : detectorError;
        this.ocrModel = ocrModel;
        this.ocrPath = ocrPath;
        this.ocrError = ocrError == null ? "" : ocrError;
    }

    /**
     * V6.32.0: Vehicle keeps this legacy ONNX component only as an
     * optional plate-region detector. OCR is owned by the general KAI OCR Core.
     * This avoids loading/maintaining a second ANPR-specific OCR model.
     */
    public static KAIPlateNeuralBackend tryOpenDetectorOnly() {
        if (!Boolean.parseBoolean(System.getProperty("kai.vehicle.anpr.neural.enabled", "true"))) {
            return new KAIPlateNeuralBackend(null, null, "DISABLED", null, null, "OCR_CORE_OWNS_RECOGNITION");
        }
        KAIPlateNeuralModelLocator.Result loc = KAIPlateNeuralModelLocator.locate();
        KAIYoloOnnxModel detector = null;
        String de = "";
        if (loc.detectorFound()) {
            try { detector = KAIYoloOnnxModel.load(loc.detector(), "vehicle-plate-detector"); }
            catch (Throwable t) { de = oneLine(t); }
        }
        KAIPlateNeuralBackend out = new KAIPlateNeuralBackend(
                detector, loc.detector(), de, null, null, "OCR_CORE_OWNS_RECOGNITION");
        System.out.printf(Locale.ROOT,
                "[KAI-ANPR-DETECTOR] init detector=%s backend=%s error=%s ocr=KAI_OCR_CORE policy=CUDA_THEN_CPU searched=%d build=%s%n",
                loc.detectorFound() ? loc.detector() : "<NONE>",
                detector == null ? "<NONE>" : detector.backendId(), de.isBlank() ? "<NONE>" : de,
                loc.searchedCandidates(), BUILD);
        return out;
    }

    public static KAIPlateNeuralBackend tryOpen() {
        if (!Boolean.parseBoolean(System.getProperty("kai.vehicle.anpr.neural.enabled", "true"))) {
            return new KAIPlateNeuralBackend(null, null, "DISABLED", null, null, "DISABLED");
        }
        KAIPlateNeuralModelLocator.Result loc = KAIPlateNeuralModelLocator.locate();
        KAIYoloOnnxModel detector = null, ocr = null;
        String de = "", oe = "";
        if (loc.detectorFound()) {
            try { detector = KAIYoloOnnxModel.load(loc.detector()); }
            catch (Throwable t) { de = oneLine(t); }
        }
        if (loc.ocrFound()) {
            try { ocr = KAIYoloOnnxModel.load(loc.ocr()); }
            catch (Throwable t) { oe = oneLine(t); }
        }
        KAIPlateNeuralBackend out = new KAIPlateNeuralBackend(detector, loc.detector(), de, ocr, loc.ocr(), oe);
        System.out.printf(Locale.ROOT,
                "[KAI-ANPR-NEURAL] init enabled=true detector=%s detectorBackend=%s detectorError=%s ocr=%s ocrBackend=%s ocrError=%s policy=CUDA_THEN_CPU_THEN_CLASSICAL searched=%d%n",
                loc.detectorFound() ? loc.detector() : "<NONE>",
                detector == null ? "<NONE>" : detector.backendId(), de.isBlank() ? "<NONE>" : de,
                loc.ocrFound() ? loc.ocr() : "<NONE>",
                ocr == null ? "<NONE>" : ocr.backendId(), oe.isBlank() ? "<NONE>" : oe,
                loc.searchedCandidates());
        return out;
    }

    public boolean detectorAvailable() { return detectorModel != null; }
    public boolean ocrAvailable() { return ocrModel != null; }
    public boolean anyAvailable() { return detectorAvailable() || ocrAvailable(); }

    public Status status() {
        return new Status(Boolean.parseBoolean(System.getProperty("kai.vehicle.anpr.neural.enabled", "true")),
                detectorAvailable(), ocrAvailable(), detectorPath, ocrPath,
                detectorAvailable() ? detectorModel.backendId() : "NONE",
                ocrAvailable() ? ocrModel.backendId() : "NONE",
                detectorError, ocrError);
    }

    public String backendId() {
        if (!anyAvailable()) return "NONE";
        return BACKEND + "[detector=" + (detectorAvailable() ? detectorModel.backendId() : "CLASSICAL")
                + ",ocr=" + (ocrAvailable() ? ocrModel.backendId() : "CLASSICAL") + "]";
    }

    public String modelIdentity() {
        return "detector=" + fileIdentity(detectorPath) + "|ocr=" + fileIdentity(ocrPath);
    }

    public List<PlateDetection> detect(BufferedImage vehicleCrop, int maxCandidates) {
        if (!detectorAvailable()) return List.of();
        Objects.requireNonNull(vehicleCrop, "vehicleCrop");
        int iw = intProp("kai.vehicle.anpr.neural.detector.inputWidth", 320, 64, 2048);
        int ih = intProp("kai.vehicle.anpr.neural.detector.inputHeight", 320, 64, 2048);
        KAIYoloXVehicleDetector.Pre p = KAIYoloXVehicleDetector.preprocess(vehicleCrop, iw, ih);
        KAIYoloOnnxModel.Run run = detectorModel.run(p.nchw(), iw, ih);
        KAIYoloVehicleDecoder.Geometry g = new KAIYoloVehicleDecoder.Geometry(
                vehicleCrop.getWidth(), vehicleCrop.getHeight(), iw, ih, p.scale(), 0, 0);
        float conf = floatProp("kai.vehicle.anpr.neural.detector.confidence", 0.25f, 0f, 1f);
        float nms = floatProp("kai.vehicle.anpr.neural.detector.nmsIou", 0.40f, 0f, 1f);
        KAIYoloVehicleDecoder.Config cfg = new KAIYoloVehicleDecoder.Config(conf, nms, Set.of(0), null);
        List<KAIVehicleDetection> decoded = null;
        String family = System.getProperty("kai.vehicle.anpr.neural.detector.family", "auto").trim().toLowerCase(Locale.ROOT);
        Throwable first = null;
        if (!"decoded".equals(family) && !"yolov8".equals(family) && !"yolo".equals(family)) {
            try { decoded = KAIYoloXVehicleDecoder.decode(run.outputs(), g,
                    new KAIYoloVehicleDecoder.Config(conf, nms, Set.of(0), Boolean.TRUE)); }
            catch (Throwable t) { first = t; }
        }
        if (decoded == null) {
            try { decoded = KAIYoloVehicleDecoder.decode(run.outputs(), g, cfg); }
            catch (Throwable t) {
                if (first != null) t.addSuppressed(first);
                throw new IllegalStateException("plate detector output unsupported model=" + detectorPath + " outputs=" + shapes(run.outputs()), t);
            }
        }
        ArrayList<PlateDetection> out = new ArrayList<>();
        for (KAIVehicleDetection d : decoded) {
            out.add(new PlateDetection(d.x(), d.y(), d.width(), d.height(), d.confidence(), "NEURAL_DETECTOR/" + run.backend()));
            if (out.size() >= Math.max(1, maxCandidates)) break;
        }
        out.sort(Comparator.comparingDouble(PlateDetection::confidence).reversed());
        return List.copyOf(out);
    }

    public OcrResult recognize(BufferedImage plate) {
        if (!ocrAvailable()) return new OcrResult("", 0f, 0, 0, 0, "NONE");
        Objects.requireNonNull(plate, "plate");
        int iw = intProp("kai.vehicle.anpr.neural.ocr.inputWidth", 192, 32, 2048);
        int ih = intProp("kai.vehicle.anpr.neural.ocr.inputHeight", 48, 16, 1024);
        float[] nchw = ocrPreprocess(plate, iw, ih);
        KAIYoloOnnxModel.Run run = ocrModel.run(nchw, iw, ih);
        String charset = System.getProperty("kai.vehicle.anpr.neural.ocr.charset", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        int blank = intProp("kai.vehicle.anpr.neural.ocr.blankIndex", 0, 0, 512);
        OcrResult decoded = decodeBestCtc(run.outputs(), charset, blank, run.backend());
        return new OcrResult(decoded.rawText(), decoded.confidence(), decoded.characters(),
                decoded.timesteps(), decoded.classes(), "NEURAL_CTC/" + run.backend());
    }

    static OcrResult decodeBestCtc(Map<String,KAIYoloOnnxModel.Tensor> outputs,
                                   String charset, int blankIndex, String backend) {
        if (outputs == null || outputs.isEmpty()) throw new IllegalArgumentException("OCR outputs empty");
        OcrResult best = null;
        String bestName = null;
        for (Map.Entry<String,KAIYoloOnnxModel.Tensor> e : outputs.entrySet()) {
            try {
                OcrResult r = decodeCtc(e.getValue(), charset, blankIndex, backend);
                if (best == null || r.confidence() > best.confidence() ||
                        (r.confidence() == best.confidence() && r.characters() > best.characters())) {
                    best = r; bestName = e.getKey();
                }
            } catch (IllegalArgumentException ignored) { }
        }
        if (best == null) throw new IllegalArgumentException("No CTC-compatible OCR output found: " + shapes(outputs));
        return new OcrResult(best.rawText(), best.confidence(), best.characters(), best.timesteps(), best.classes(),
                backend + "/output=" + bestName);
    }

    static OcrResult decodeCtc(KAIYoloOnnxModel.Tensor tensor,
                               String charset, int blankIndex, String backend) {
        Objects.requireNonNull(tensor, "tensor");
        charset = charset == null ? "" : sanitizeCharset(charset);
        if (charset.isEmpty()) throw new IllegalArgumentException("charset empty");
        int[] rawShape = tensor.shape();
        float[] data = tensor.data();
        int[] s = squeeze(rawShape);
        if (s.length != 2) throw new IllegalArgumentException("CTC output must squeeze to rank2: " + Arrays.toString(rawShape));
        int expected = charset.length() + 1;
        boolean transposed;
        int timesteps, classes;
        if (s[1] == expected) {
            timesteps = s[0]; classes = s[1]; transposed = false;
        } else if (s[0] == expected) {
            timesteps = s[1]; classes = s[0]; transposed = true;
        } else {
            throw new IllegalArgumentException("CTC class dimension must equal charset+blank=" + expected + ": " + Arrays.toString(rawShape));
        }
        if (blankIndex >= classes) throw new IllegalArgumentException("blankIndex="+blankIndex+" classes="+classes);

        StringBuilder text = new StringBuilder();
        int prev = -1, emitted = 0;
        double logConf = 0.0;
        for (int t = 0; t < timesteps; t++) {
            int best = 0; float max = Float.NEGATIVE_INFINITY;
            for (int c = 0; c < classes; c++) {
                float v = transposed ? data[c*timesteps+t] : data[t*classes+c];
                if (v > max) { max = v; best = c; }
            }
            float prob = classProbability(data, timesteps, classes, transposed, t, best);
            if (best != blankIndex && best != prev) {
                int ci = classToCharset(best, blankIndex);
                if (ci >= 0 && ci < charset.length()) {
                    text.append(charset.charAt(ci));
                    logConf += Math.log(Math.max(1e-6, prob));
                    emitted++;
                }
            }
            prev = best;
        }
        float confidence = emitted == 0 ? 0f : (float)Math.exp(logConf / emitted);
        return new OcrResult(text.toString(), confidence, emitted, timesteps, classes, backend);
    }

    private static int classToCharset(int cls, int blank) {
        if (cls == blank) return -1;
        return cls < blank ? cls : cls - 1;
    }

    private static float classProbability(float[] data, int timesteps, int classes,
                                          boolean transposed, int t, int selected) {
        boolean looksProb = true;
        double sum = 0.0;
        for (int c=0;c<classes;c++) {
            float v = transposed ? data[c*timesteps+t] : data[t*classes+c];
            if (!Float.isFinite(v) || v < 0f || v > 1.0001f) looksProb=false;
            sum += v;
        }
        float selectedValue = transposed ? data[selected*timesteps+t] : data[t*classes+selected];
        if (looksProb && Math.abs(sum-1.0) < 0.08) return Math.max(0f, Math.min(1f, selectedValue));
        float max = Float.NEGATIVE_INFINITY;
        for (int c=0;c<classes;c++) {
            float v = transposed ? data[c*timesteps+t] : data[t*classes+c];
            if (v > max) max=v;
        }
        double den=0.0;
        for (int c=0;c<classes;c++) {
            float v = transposed ? data[c*timesteps+t] : data[t*classes+c];
            den += Math.exp(Math.max(-80.0, Math.min(80.0, v-max)));
        }
        return den<=0 ? 0f : (float)(Math.exp(selectedValue-max)/den);
    }

    private static float[] ocrPreprocess(BufferedImage src, int w, int h) {
        BufferedImage resized = new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);
        Graphics2D g = resized.createGraphics();
        try {
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(src,0,0,w,h,null);
        } finally { g.dispose(); }
        float mean = floatProp("kai.vehicle.anpr.neural.ocr.mean", 0.5f, -10f, 10f);
        float std = floatProp("kai.vehicle.anpr.neural.ocr.std", 0.5f, 1e-6f, 100f);
        boolean gray = Boolean.parseBoolean(System.getProperty("kai.vehicle.anpr.neural.ocr.grayscale", "true"));
        int plane=w*h; float[] out=new float[3*plane];
        int[] rgb=resized.getRGB(0,0,w,h,null,0,w);
        for(int i=0;i<rgb.length;i++){
            int v=rgb[i],r=(v>>>16)&255,gg=(v>>>8)&255,b=v&255;
            float rf=r/255f,gf=gg/255f,bf=b/255f;
            if(gray){float y=(77*r+150*gg+29*b)/(255f*256f);rf=gf=bf=y;}
            out[i]=(rf-mean)/std;out[plane+i]=(gf-mean)/std;out[2*plane+i]=(bf-mean)/std;
        }
        return out;
    }

    private static int[] squeeze(int[] s) {
        int n=0;for(int v:s)if(v!=1)n++;
        int[] out=new int[n];int j=0;for(int v:s)if(v!=1)out[j++]=v;
        return out;
    }

    private static String sanitizeCharset(String s) {
        StringBuilder b=new StringBuilder();
        for(char c:s.toUpperCase(Locale.ROOT).toCharArray()) if(c>='A'&&c<='Z'||c>='0'&&c<='9') b.append(c);
        return b.toString();
    }
    private static String sanitize(String s) {
        if(s==null)return"";StringBuilder b=new StringBuilder();
        for(char c:s.toUpperCase(Locale.ROOT).toCharArray())if(c>='A'&&c<='Z'||c>='0'&&c<='9')b.append(c);return b.toString();
    }
    private static String shapes(Map<String,KAIYoloOnnxModel.Tensor> outputs) {
        Map<String,String> m=new LinkedHashMap<>();for(var e:outputs.entrySet())m.put(e.getKey(),Arrays.toString(e.getValue().shape()));return m.toString();
    }
    private static String fileIdentity(Path p){
        if(p==null)return"NONE";
        try{return p.toAbsolutePath().normalize()+":"+java.nio.file.Files.size(p)+":"+java.nio.file.Files.getLastModifiedTime(p).toMillis();}
        catch(Exception e){return p.toAbsolutePath().normalize().toString();}
    }
    private static int intProp(String k,int d,int lo,int hi){try{return Math.max(lo,Math.min(hi,Integer.parseInt(System.getProperty(k,Integer.toString(d)).trim())));}catch(Exception e){return d;}}
    private static float floatProp(String k,float d,float lo,float hi){try{float v=Float.parseFloat(System.getProperty(k,Float.toString(d)).trim());return Float.isFinite(v)?Math.max(lo,Math.min(hi,v)):d;}catch(Exception e){return d;}}
    private static String oneLine(Throwable t){String s=t.getClass().getSimpleName()+":"+String.valueOf(t.getMessage());return s.replace('\n',' ').replace('\r',' ');}

    @Override public void close() {
        if(detectorModel!=null) try{detectorModel.close();}catch(Throwable ignored){}
        if(ocrModel!=null && ocrModel!=detectorModel) try{ocrModel.close();}catch(Throwable ignored){}
    }
}
