package cl.mc3d.kai.ocr;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Properties;

/**
 * External-resource descriptor for the KAI OCR subsystem.
 *
 * The core intentionally does not bundle PaddleOCR weights or dictionaries.
 * All resources can be supplied from arbitrary paths. An external config may
 * be YAML/JSON/Properties; V6.32.0 validates and executes it through the general PaddleOCR ONNX
 * backend. Properties files may override runtime preprocessing directly; YAML/JSON
 * resources remain external and are interpreted conservatively by the backend.
 */
public record KAIOcrConfiguration(
        String backend,
        Path detectorModel,
        Path recognizerModel,
        Path orientationModel,
        Path externalConfig,
        Path dictionary,
        Path inputImage) {

    public static final String DEFAULT_BACKEND = "PADDLE_OCR_ONNX";

    public KAIOcrConfiguration {
        backend = backend == null || backend.isBlank()
                ? DEFAULT_BACKEND
                : backend.trim().toUpperCase(Locale.ROOT);
        detectorModel = normalize(detectorModel);
        recognizerModel = normalize(recognizerModel);
        orientationModel = normalize(orientationModel);
        externalConfig = normalize(externalConfig);
        dictionary = normalize(dictionary);
        inputImage = normalize(inputImage);
    }

    public Validation validate() {
        ArrayList<String> errors = new ArrayList<>();
        ArrayList<String> warnings = new ArrayList<>();
        requireFile(recognizerModel, "recognizer model", errors);
        optionalFile(detectorModel, "detector model", errors);
        optionalFile(orientationModel, "orientation model", errors);
        optionalFile(externalConfig, "external config", errors);
        optionalFile(dictionary, "dictionary", errors);
        optionalFile(inputImage, "input image", errors);

        if (detectorModel == null) warnings.add("detector model is not configured; recognition-only mode may still be possible");
        Path autoRecConfig = KAIPaddleOcrBackend.companionConfig(recognizerModel);
        if (dictionary == null) {
            List<String> embedded = autoRecConfig == null ? List.of() : KAIPaddleOcrBackend.parseCharacterDictionary(autoRecConfig);
            Path autoDict = KAIPaddleOcrBackend.companionDictionary(recognizerModel);
            if (!embedded.isEmpty()) warnings.add("dictionary auto-resolved from embedded character_dict in " + autoRecConfig);
            else if (autoDict != null) warnings.add("dictionary auto-resolved from companion file " + autoDict);
            else warnings.add("dictionary is not configured and no embedded/companion dictionary was auto-discovered; recognizer charset fallback will be used");
        }
        if (externalConfig == null) {
            if (autoRecConfig == null) warnings.add("external PaddleOCR config is not configured and inference.yml was not auto-discovered; model defaults must be used");
            else warnings.add("recognizer config auto-resolved from " + autoRecConfig);
        }
        return new Validation(errors.isEmpty(), List.copyOf(errors), List.copyOf(warnings));
    }

    /** Load arbitrary KAI-side overrides when the external config is a .properties file. */
    public Properties loadPropertiesOverrides() throws IOException {
        Properties p = new Properties();
        if (externalConfig == null || !Files.isRegularFile(externalConfig)) return p;
        String n = externalConfig.getFileName().toString().toLowerCase(Locale.ROOT);
        if (!n.endsWith(".properties")) return p;
        try (InputStream in = Files.newInputStream(externalConfig)) {
            p.load(in);
        }
        return p;
    }

    public String identity() {
        return backend + "|det=" + stamp(detectorModel)
                + "|rec=" + stamp(recognizerModel)
                + "|ori=" + stamp(orientationModel)
                + "|cfg=" + stamp(externalConfig)
                + "|detAutoCfg=" + stamp(KAIPaddleOcrBackend.companionConfig(detectorModel))
                + "|recAutoCfg=" + stamp(KAIPaddleOcrBackend.companionConfig(recognizerModel))
                + "|oriAutoCfg=" + stamp(KAIPaddleOcrBackend.companionConfig(orientationModel))
                + "|dict=" + stamp(dictionary)
                + "|autoDict=" + stamp(KAIPaddleOcrBackend.companionDictionary(recognizerModel));
    }

    private static Path normalize(Path p) {
        return p == null ? null : p.toAbsolutePath().normalize();
    }

    private static void requireFile(Path p, String label, List<String> errors) {
        if (p == null) {
            errors.add(label + " is required");
            return;
        }
        optionalFile(p, label, errors);
    }

    private static void optionalFile(Path p, String label, List<String> errors) {
        if (p != null && !Files.isRegularFile(p)) errors.add(label + " not found: " + p);
    }

    private static String stamp(Path p) {
        if (p == null) return "NONE";
        try {
            return p + "@" + Files.size(p) + ":" + Files.getLastModifiedTime(p).toMillis();
        } catch (IOException e) {
            return p + "@MISSING";
        }
    }

    public record Validation(boolean valid, List<String> errors, List<String> warnings) {
        public Validation {
            errors = Objects.requireNonNull(errors, "errors");
            warnings = Objects.requireNonNull(warnings, "warnings");
        }

        public String summary() {
            return "valid=" + valid + " errors=" + errors.size() + " warnings=" + warnings.size();
        }
    }
}
