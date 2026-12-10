package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;

/** V6.32.0 size/sharpness/landmark geometry quality-gate regression test. */
public final class KAIFaceQualityGateSelfTest {
    private KAIFaceQualityGateSelfTest() { }

    public static void main(String[] args) {
        KAIFaceQualityGate gate = KAIFaceQualityGate.defaults();
        BufferedImage textured = checker(160, 160, 40, 220);

        KAISFaceLandmarks5 goodLm = new KAISFaceLandmarks5(
                62, 72, 98, 72, 80, 91, 67, 108, 93, 108);
        KAIFaceDetection good = new KAIFaceDetection(40, 40, 80, 88, 5, 0.99, "TEST", goodLm);
        KAIFaceQualityGate.Assessment a = gate.assess(textured, good);
        if (!a.accepted()) throw new AssertionError("good face rejected: " + a.summary());
        if (!a.landmarkGeometryEvaluated()) throw new AssertionError("landmarks not evaluated");

        KAISFaceLandmarks5 swappedEyeLabels = new KAISFaceLandmarks5(
                98, 72, 62, 72, 80, 91, 67, 108, 93, 108);
        KAIFaceQualityGate.Assessment swapped = gate.assess(textured,
                new KAIFaceDetection(40, 40, 80, 88, 5, 0.99, "TEST", swappedEyeLabels));
        if (!swapped.accepted()) throw new AssertionError("eye label ordering must not create 180-degree roll: " + swapped.summary());

        BufferedImage flat = new BufferedImage(160,160,BufferedImage.TYPE_INT_RGB);
        KAIFaceQualityGate.Assessment blurry = gate.assess(flat, good);
        if (blurry.accepted() || !blurry.reasons().contains(KAIFaceQualityGate.Reason.FACE_TOO_BLURRY)) {
            throw new AssertionError("flat face must be blurry: " + blurry.summary());
        }

        KAIFaceDetection small = new KAIFaceDetection(10,10,20,20,3,0.8,"TEST");
        KAIFaceQualityGate.Assessment tiny = gate.assess(textured, small);
        if (tiny.accepted() || !tiny.reasons().contains(KAIFaceQualityGate.Reason.FACE_TOO_SMALL)) {
            throw new AssertionError("small face must be rejected: " + tiny.summary());
        }

        KAISFaceLandmarks5 rolledLm = new KAISFaceLandmarks5(
                60, 60, 100, 105, 82, 94, 68, 111, 94, 111);
        KAIFaceDetection rolled = new KAIFaceDetection(40,40,80,88,5,0.99,"TEST",rolledLm);
        KAIFaceQualityGate.Assessment pose = gate.assess(textured, rolled);
        if (pose.accepted() || !pose.reasons().contains(KAIFaceQualityGate.Reason.EXCESSIVE_ROLL)) {
            throw new AssertionError("rolled face must be rejected: " + pose.summary());
        }

        KAIFaceDetection noLandmarks = new KAIFaceDetection(40,40,80,88,5,0.99,"HAAR_TEST");
        KAIFaceQualityGate.Assessment haar = gate.assess(textured, noLandmarks);
        if (!haar.accepted() || haar.landmarkGeometryEvaluated()) {
            throw new AssertionError("Haar face should use size+sharpness only: " + haar.summary());
        }

        System.out.println("[KAI-FACE-QUALITY-SELFTEST] PASS sharpness=" + a.sharpnessVariance()
                + " blurry=" + blurry.sharpnessVariance() + " tinyReasons=" + tiny.reasonText()
                + " poseReasons=" + pose.reasonText() + " haarLandmarks=" + haar.landmarkGeometryEvaluated()
                + " version=V6.32.0");
    }

    private static BufferedImage checker(int w, int h, int lo, int hi) {
        BufferedImage image = new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);
        for (int y=0;y<h;y++) for (int x=0;x<w;x++) {
            int v = (((x/2)+(y/2)) & 1) == 0 ? lo : hi;
            int rgb = (v<<16)|(v<<8)|v;
            image.setRGB(x,y,rgb);
        }
        return image;
    }
}
