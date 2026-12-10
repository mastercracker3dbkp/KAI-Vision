package cl.mc3d.kai.face;

import java.nio.file.Path;

/** Locates the OpenCV haarcascade_eye.xml without requiring OpenCV at runtime. */
public final class KAIHaarEyeCascadeLocator {
    private static final String FILE = "haarcascade_eye.xml";
    private KAIHaarEyeCascadeLocator() { }

    public static Path locate() {
        return KAIFaceFileResourceLocator.locate(FILE, "kai.face.eyeHaar", "KAI_FACE_EYE_HAAR");
    }
}
