package cl.mc3d.kai.ocr;

import cl.mc3d.kai.vision.KAIYoloOnnxModel;

import java.nio.file.Files;
import java.nio.file.Path;

/** Focused V6.32.0 fail-closed compatibility/certification contract test. */
public final class KAIOcrCompatibilitySelfTest {
    private KAIOcrCompatibilitySelfTest() { }

    public static void main(String[] args) throws Exception {
        if (!KAIYoloOnnxModel.supportsOperation("LayerNormalization"))
            throw new AssertionError("LayerNormalization support disappeared");
        if (!KAIYoloOnnxModel.supportsOperation("ConvTranspose"))
            throw new AssertionError("ConvTranspose support disappeared");
        if (KAIYoloOnnxModel.supportsOperation("DefinitelyNotOnnx"))
            throw new AssertionError("unknown op must fail closed");

        Path dir = Files.createTempDirectory("kai-ocr-compat-");
        try {
            Path rec = Files.writeString(dir.resolve("en_PP-OCRv5_mobile_rec.onnx"), "not-an-onnx");
            Path dict = Files.writeString(dir.resolve("en_dict.txt"), "a\nb\nc\n");
            Path yaml = Files.writeString(dir.resolve("PP-OCRv5.yml"),
                    "character_dict_path: ./en_dict.txt\n" +
                    "use_space_char: true\n" +
                    "rec_image_shape: [3, 48, 320]\n");
            KAIOcrConfiguration c = new KAIOcrConfiguration(
                    "PADDLE_OCR_ONNX", null, rec, null, yaml, dict, null);
            KAIOcrCompatibilityReport.Report r = KAIOcrCompatibilityReport.inspect(c);
            if (!"PP-OCRv5".equals(r.family())) throw new AssertionError("family=" + r.family());
            if (r.staticReady()) throw new AssertionError("invalid ONNX must fail closed");
            if (r.dictionary().entries() != 3) throw new AssertionError("dictionary entries");
            if (!"PARSE_FAILED".equals(r.recognizer().status())) throw new AssertionError("recognizer status=" + r.recognizer().status());
            String formatted = r.format();
            if (!formatted.contains("policy=CUDA_FIRST_CPU_FALLBACK")) throw new AssertionError("policy output");
            if (!formatted.contains("recognizer.status=PARSE_FAILED")) throw new AssertionError("recognizer output");

            Path autoDir = Files.createDirectory(dir.resolve("rec"));
            Path autoRec = Files.writeString(autoDir.resolve("PP-OCRv5_mobile_rec_inference.onnx"), "not-an-onnx");
            Path autoYaml = Files.writeString(autoDir.resolve("model-metadata.yaml"),
                    "PreProcess:\n" +
                    "  transform_ops:\n" +
                    "    - RecResizeImg:\n" +
                    "        image_shape: [3, 48, 320]\n" +
                    "PostProcess:\n" +
                    "  name: CTCLabelDecode\n");
            Path autoDict = Files.writeString(autoDir.resolve("ppocrv5_dict.txt"), "0\n1\na\nb\n");
            if (!autoYaml.equals(KAIPaddleOcrBackend.companionConfig(autoRec))) throw new AssertionError("custom sibling YAML auto-discovery");
            if (!autoDict.equals(KAIPaddleOcrBackend.companionDictionary(autoRec))) throw new AssertionError("companion dictionary auto-discovery");
            KAIOcrConfiguration autoConfig = new KAIOcrConfiguration("PADDLE_OCR_ONNX", null, autoRec, null, null, null, null);
            KAIOcrCompatibilityReport.Report autoReport = KAIOcrCompatibilityReport.inspect(autoConfig);
            if (autoReport.dictionary().entries() != 4) throw new AssertionError("auto dictionary entries=" + autoReport.dictionary().entries());
            if (!autoConfig.identity().contains("autoDict=")) throw new AssertionError("auto dictionary identity");

            System.out.println("[KAI-OCR-COMPAT-SELFTEST] PASS family=" + r.family()
                    + " dictionary=" + r.dictionary().entries()
                    + " autoConfig=" + autoYaml.getFileName()
                    + " autoDictionary=" + autoDict.getFileName()
                    + " invalidModelFailClosed=true supportedOps=" + KAIYoloOnnxModel.supportedOperations().size()
                    + " build=" + KAIOcrCompatibilityReport.BUILD);
        } finally {
            try (var walk = Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                    try { Files.deleteIfExists(p); } catch (Exception ignored) { }
                });
            }
        }
    }
}
