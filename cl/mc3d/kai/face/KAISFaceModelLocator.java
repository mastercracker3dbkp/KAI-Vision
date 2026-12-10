package cl.mc3d.kai.face;

import cl.mc3d.kai.KAIHome;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Locates an already-downloaded SFace model; never downloads at runtime. */
public final class KAISFaceModelLocator {
    private KAISFaceModelLocator() { }

    public static Path locate(Path explicit) {
        List<Path> candidates = new ArrayList<>();
        if (explicit != null) candidates.add(explicit);
        String property = System.getProperty("kai.face.sface");
        if (property != null && !property.isBlank()) candidates.add(Path.of(property));
        String env = System.getenv("SFACE_ONNX");
        if (env != null && !env.isBlank()) candidates.add(Path.of(env));

        Path userHome = Path.of(System.getProperty("user.home", "."));
        candidates.add(userHome.resolve(".deepface/weights/" + KAISFaceOnnxModel.OFFICIAL_FILE));
        candidates.add(KAIHome.getModelsHome().resolve("face").resolve(KAISFaceOnnxModel.OFFICIAL_FILE));
        candidates.add(KAIHome.getSharedModelsHome().resolve("face").resolve(KAISFaceOnnxModel.OFFICIAL_FILE));
        // Non-destructive compatibility with the pre-instance layout.
        candidates.add(KAIHome.getBaseHome().resolve("models/face").resolve(KAISFaceOnnxModel.OFFICIAL_FILE));
        candidates.add(Path.of(KAISFaceOnnxModel.OFFICIAL_FILE));

        for (Path candidate : candidates) {
            try {
                if (Files.isRegularFile(candidate) && Files.size(candidate) > 1_000_000) {
                    return candidate.toAbsolutePath().normalize();
                }
            } catch (Exception ignored) { }
        }
        return null;
    }
}
