package cl.mc3d.kai.face;

import java.nio.file.Files;
import java.nio.file.Path;

/** V6.32.0 regression for runtime cascade discovery. */
public final class KAIHaarCascadeLocatorSelfTest {
    public static void main(String[] args) throws Exception {
        Path face = KAIHaarCascadeLocator.locate();
        Path eye = KAIHaarEyeCascadeLocator.locate();
        if (face == null || !Files.isRegularFile(face)) throw new AssertionError("face cascade not located");
        if (eye == null || !Files.isRegularFile(eye)) throw new AssertionError("eye cascade not located");
        KAIHaarCascade f = KAIHaarCascade.load(face);
        KAIHaarCascade e = KAIHaarCascade.load(eye);
        if (f.stageCount() <= 0 || e.stageCount() <= 0) throw new AssertionError("cascade parse failed");
        System.out.println("[KAI-HAAR-LOCATOR-SELFTEST] PASS face=" + face + " eye=" + eye + " version=V6.32.0");
    }
}
