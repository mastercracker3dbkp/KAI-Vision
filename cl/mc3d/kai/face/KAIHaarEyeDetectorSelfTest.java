package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

public final class KAIHaarEyeDetectorSelfTest {
    private KAIHaarEyeDetectorSelfTest() {}

    public static void main(String[] args) throws Exception {
        Path eyePath = args.length > 0 ? Path.of(args[0]) : KAIHaarEyeCascadeLocator.locate();
        if (eyePath == null) throw new IllegalStateException("eye cascade not found");
        KAIHaarCascade eye = KAIHaarCascade.load(eyePath);
        if (eye.width() != 20 || eye.height() != 20 || eye.stageCount() < 20 || eye.featureCount() < 1000)
            throw new AssertionError("unexpected eye cascade metadata");
        System.out.println("[KAI-EYE-SELFTEST] cascade=PASS window=" + eye.width() + "x" + eye.height()
                + " stages=" + eye.stageCount() + " features=" + eye.featureCount());

        if (args.length > 2) {
            Path facePath = Path.of(args[1]);
            BufferedImage image = ImageIO.read(Path.of(args[2]).toFile());
            if (image == null) throw new IllegalArgumentException("unable to decode test image");
            KAIHaarCascade faceCascade = KAIHaarCascade.load(facePath);
            List<KAIHaarFaceDetector.Detection> faces = new KAIHaarFaceDetector(faceCascade, 1.1, 3, 20).detect(image);
            if (faces.isEmpty()) throw new AssertionError("test image face not detected");
            List<KAIHaarEyeDetector.EyeDetection> eyes = new KAIHaarEyeDetector(eye).detect(image, faces.get(0));
            System.out.println("[KAI-EYE-SELFTEST] face=" + faces.get(0) + " eyes=" + eyes.size() + " raw=" + eyes);
        }
        System.out.println("[KAI-EYE-SELFTEST] PASS version=V6.32.0");
    }
}
