package cl.mc3d.kai.face;

import java.nio.file.Path;

/** Locates the OpenCV frontal-face cascade without requiring OpenCV at runtime. */
public final class KAIHaarCascadeLocator {
    private static final String FILE = "haarcascade_frontalface_default.xml";
    private KAIHaarCascadeLocator() { }

    public static Path locate() {
        return KAIFaceFileResourceLocator.locate(FILE, "kai.face.haar", "KAI_FACE_HAAR");
    }
}
