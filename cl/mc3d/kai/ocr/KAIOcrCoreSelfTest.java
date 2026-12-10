package cl.mc3d.kai.ocr;

import cl.mc3d.kai.vision.KAIYoloOnnxModel;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Focused V6.32.0 test for OCR configuration + Paddle CTC runtime decoding. */
public final class KAIOcrCoreSelfTest {
    private KAIOcrCoreSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path dir = Files.createTempDirectory("kai-ocr-core-");
        try {
            Path det = Files.writeString(dir.resolve("det.onnx"), "det");
            Path rec = Files.writeString(dir.resolve("rec.onnx"), "rec");
            Path ori = Files.writeString(dir.resolve("ori.onnx"), "ori");
            Path dict = Files.writeString(dir.resolve("dict.txt"), "A\nB\nC\nD\n1\n2\n");
            Path cfg = Files.writeString(dir.resolve("ocr.properties"),
                    "ocr.paddle.recognizer.inputHeight=48\n" +
                    "ocr.paddle.recognizer.inputWidth=320\n" +
                    "ocr.paddle.detector.threshold=0.30\n");
            Path image = Files.writeString(dir.resolve("sample.png"), "placeholder");

            KAIOcrConfiguration c = new KAIOcrConfiguration(
                    "PADDLE_OCR_ONNX", det, rec, ori, cfg, dict, image);
            KAIOcrConfiguration.Validation v = c.validate();
            if (!v.valid()) throw new AssertionError(v);

            KAIPaddleOcrBackend backend = new KAIPaddleOcrBackend(c);
            if (backend.settings().recognizerHeight() != 48) throw new AssertionError("runtime config height");
            if (backend.dictionary().size() < 6) throw new AssertionError("dictionary load");

            // Official-package style auto-discovery: each inference.onnx may carry a sibling inference.yml.
            Path detDir = Files.createDirectories(dir.resolve("detpkg"));
            Path recDir = Files.createDirectories(dir.resolve("recpkg"));
            Path autoDet = Files.writeString(detDir.resolve("inference.onnx"), "det");
            Path autoRec = Files.writeString(recDir.resolve("inference.onnx"), "rec");
            Files.writeString(detDir.resolve("inference.yml"),
                    "Global:\n  model_name: PP-OCRv5_mobile_det\nPreProcess:\n  transform_ops:\n"
                    + "  - DecodeImage:\n      img_mode: BGR\n  - DetResizeForTest:\n      resize_long: 736\n"
                    + "  - NormalizeImage:\n      mean:\n      - 0.485\n      - 0.456\n      - 0.406\n"
                    + "      scale: 1./255.\n      std:\n      - 0.229\n      - 0.224\n      - 0.225\n"
                    + "PostProcess:\n  name: DBPostProcess\n  thresh: 0.3\n  box_thresh: 0.6\n  unclip_ratio: 1.5\n");
            Files.writeString(recDir.resolve("inference.yml"),
                    "Global:\n  model_name: en_PP-OCRv5_mobile_rec\nPreProcess:\n  transform_ops:\n"
                    + "  - DecodeImage:\n      img_mode: BGR\n  - RecResizeImg:\n      image_shape:\n      - 3\n      - 48\n      - 320\n"
                    + "PostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - '0'\n  - A\n  - ' ' \n");
            KAIOcrConfiguration autoCfg = new KAIOcrConfiguration(
                    "PADDLE_OCR_ONNX", autoDet, autoRec, null, null, null, null);
            KAIPaddleOcrBackend autoBackend = new KAIPaddleOcrBackend(autoCfg);
            if (autoBackend.settings().detectorWidth() != 736 || autoBackend.settings().detectorHeight() != 736)
                throw new AssertionError("detector inference.yml resize_long auto-load");
            if (autoBackend.settings().recognizerHeight() != 48 || autoBackend.settings().recognizerWidth() != 320)
                throw new AssertionError("recognizer inference.yml image_shape auto-load");
            if (!autoBackend.dictionary().contains("A") || !autoBackend.dictionarySource().startsWith("EMBEDDED:"))
                throw new AssertionError("embedded character_dict auto-load source=" + autoBackend.dictionarySource());
            // Paddle BaseRecLabelDecode appends a space unconditionally when use_space_char=true.
            // The synthetic YAML already contains one space, so the effective dictionary must contain two.
            long spaces = autoBackend.dictionary().stream().filter(" "::equals).count();
            if (autoBackend.dictionaryBaseEntries() != 3 || autoBackend.dictionary().size() != 4 || spaces != 2 || !autoBackend.dictionarySpaceAppended())
                throw new AssertionError("Paddle use_space_char semantics base=" + autoBackend.dictionaryBaseEntries()
                        + " effective=" + autoBackend.dictionary().size() + " spaces=" + spaces);
            if (autoBackend.ctcExpectedClasses() != 5) throw new AssertionError("CTC expected classes=" + autoBackend.ctcExpectedClasses());
            if (!autoCfg.identity().contains("recAutoCfg=")) throw new AssertionError("auto config missing from identity");
            autoBackend.close();

            // Synthetic CTC sequence: blank,A,A,blank,B,C,D,1,2,blank -> ABCD12.
            int classes = 7; // blank + six dictionary entries
            int steps = 10;
            float[] logits = new float[steps * classes];
            for (int i=0;i<logits.length;i++) logits[i] = -8f;
            int[] path = {0,1,1,0,2,3,4,5,6,0};
            for (int t=0;t<steps;t++) logits[t*classes+path[t]] = 8f;
            Map<String,KAIYoloOnnxModel.Tensor> outputs = new LinkedHashMap<>();
            outputs.put("ctc", new KAIYoloOnnxModel.Tensor(new int[]{1,steps,classes}, logits));
            KAIPaddleOcrBackend.CtcResult cr = KAIPaddleOcrBackend.decodeBestCtc(
                    outputs, List.of("A","B","C","D","1","2"), 0, false);
            if (!"ABCD12".equals(cr.text())) throw new AssertionError("CTC=" + cr.text());
            if (cr.characterConfidence().length != 6) throw new AssertionError("char confidence");

            // Regression for the real PP-OCRv5 mobile output observed in production:
            // source dictionary 18,383 + use_space_char appended space + CTC blank = 18,385 classes.
            List<String> ppocr = new java.util.ArrayList<>(18_384);
            for (int i=0;i<18_383;i++) ppocr.add("C" + i);
            ppocr.add(" ");
            int ppSteps = 40, ppClasses = 18_385;
            float[] ppLogits = new float[ppSteps * ppClasses];
            java.util.Arrays.fill(ppLogits, -12f);
            for (int t=0;t<ppSteps;t++) ppLogits[t*ppClasses] = 12f; // blank
            ppLogits[3*ppClasses + 1] = 14f;
            ppLogits[3*ppClasses] = -12f;
            ppLogits[7*ppClasses + (ppClasses-1)] = 14f; // appended space class
            ppLogits[7*ppClasses] = -12f;
            KAIPaddleOcrBackend.CtcResult pp = KAIPaddleOcrBackend.decodeCtc(
                    new KAIYoloOnnxModel.Tensor(new int[]{1,40,18_385}, ppLogits), ppocr, 0, false);
            if (pp.classes() != 18_385 || pp.timesteps() != 40) throw new AssertionError("PP-OCRv5 CTC shape regression");

            // Fake ONNX files are configuration-valid but not runtime-valid; this verifies fail-closed status.
            KAIOcrEngine engine = new KAIOcrEngine().register(backend).select(backend.id());
            if (!engine.status().configured()) throw new AssertionError("backend not configured");
            if (engine.status().runtimeReady()) throw new AssertionError("fake ONNX must not become runtime-ready");

            System.out.println("[KAI-OCR-CORE-SELFTEST] PASS backend=" + engine.selectedBackend()
                    + " config=" + v.summary()
                    + " ctc=" + cr.text()
                    + " chars=" + cr.characterConfidence().length
                    + " runtimeReady.fakeModel=" + engine.status().runtimeReady()
                    + " profileCount=" + KAIOcrProfile.values().length
                    + " policy=" + KAIPaddleOcrBackend.POLICY
                    + " build=" + KAIPaddleOcrBackend.BUILD);
            backend.close();
        } finally {
            try (var walk = Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                    try { Files.deleteIfExists(p); } catch (Exception ignored) { }
                });
            }
        }
    }
}
