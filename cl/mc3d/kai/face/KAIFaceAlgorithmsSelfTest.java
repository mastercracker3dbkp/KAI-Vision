package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.Locale;

/** Deterministic local validation for the V6.32.0 face foundation. */
public final class KAIFaceAlgorithmsSelfTest {
    private KAIFaceAlgorithmsSelfTest() { }

    public static void main(String[] args) {
        testConv2d();
        testDepthwise();
        testBatchNormPrelu();
        testPoolingDenseAndVectorOps();
        testSFaceIdentityAlignment();
        testVerification();
        System.out.println("[KAI-FACE-SELFTEST] PASS version=V6.32.0");
    }

    private static void testConv2d() {
        KAIFaceTensor x = new KAIFaceTensor(1, 3, 3, new float[]{1,2,3,4,5,6,7,8,9});
        float[] w = {1,0,0,1};
        KAIFaceTensor y = KAIFaceCpuPrimitives.conv2d(x, w, null, 1, 2,2, 1,1, 0,0,0,0, 1,1, 1);
        assertClose(y.data(), new float[]{6,8,12,14}, 1e-6f, "conv2d");
        System.out.println("[KAI-FACE-SELFTEST] conv2d maxAbs=0.0");
    }

    private static void testDepthwise() {
        KAIFaceTensor x = new KAIFaceTensor(2, 2, 2, new float[]{1,2,3,4, 10,20,30,40});
        float[] w = {2, 3}; // [2][1][1][1]
        KAIFaceTensor y = KAIFaceCpuPrimitives.depthwiseConv2d(x, w, null, 1, 1,1, 1,1, 0,0,0,0, 1,1);
        assertClose(y.data(), new float[]{2,4,6,8, 30,60,90,120}, 1e-6f, "depthwise");
        System.out.println("[KAI-FACE-SELFTEST] depthwise maxAbs=0.0");
    }

    private static void testBatchNormPrelu() {
        KAIFaceTensor x = new KAIFaceTensor(2, 1, 2, new float[]{-1,3, -2,6});
        KAIFaceTensor bn = KAIFaceCpuPrimitives.batchNorm(x,
                new float[]{2,1}, new float[]{1,-1}, new float[]{1,2}, new float[]{4,1}, 1e-5f);
        float[] expected = new float[4];
        expected[0] = (float)((-1-1) * (2/Math.sqrt(4.00001)) + 1);
        expected[1] = (float)((3-1) * (2/Math.sqrt(4.00001)) + 1);
        expected[2] = (float)((-2-2) / Math.sqrt(1.00001) - 1);
        expected[3] = (float)((6-2) / Math.sqrt(1.00001) - 1);
        assertClose(bn.data(), expected, 2e-5f, "batchNorm");
        KAIFaceTensor p = KAIFaceCpuPrimitives.prelu(x, new float[]{0.1f,0.2f});
        assertClose(p.data(), new float[]{-0.1f,3,-0.4f,6}, 1e-6f, "prelu");
        System.out.println("[KAI-FACE-SELFTEST] batchnorm+prelu PASS");
    }

    private static void testPoolingDenseAndVectorOps() {
        KAIFaceTensor x = new KAIFaceTensor(1,2,2,new float[]{1,2,3,4});
        float[] gap = KAIFaceCpuPrimitives.globalAveragePool(x);
        assertClose(gap, new float[]{2.5f}, 1e-6f, "gap");
        float[] dense = KAIFaceCpuPrimitives.dense(new float[]{1,2}, new float[]{1,0, 0,2}, new float[]{1,-1}, 2,2);
        assertClose(dense, new float[]{2,3}, 1e-6f, "dense");
        float[] n = KAIFaceCpuPrimitives.l2Normalize(new float[]{3,4});
        assertClose(n, new float[]{0.6f,0.8f}, 1e-6f, "l2");
        float sim = KAIFaceCpuPrimitives.cosineSimilarity(new float[]{1,0}, new float[]{1,0});
        if (Math.abs(sim - 1.0f) > 1e-6f) throw new AssertionError("cosine identity");
        System.out.println("[KAI-FACE-SELFTEST] pooling+dense+l2+cosine PASS");
    }

    private static void testSFaceIdentityAlignment() {
        BufferedImage image = new BufferedImage(112,112,BufferedImage.TYPE_INT_RGB);
        for (int y=0;y<112;y++) for (int x=0;x<112;x++) image.setRGB(x,y, ((x & 255)<<16)|((y & 255)<<8)|((x+y)&255));
        float[][] d = KAISFacePreprocessor.DESTINATION;
        KAISFaceLandmarks5 lm = new KAISFaceLandmarks5(
                d[0][0],d[0][1],d[1][0],d[1][1],d[2][0],d[2][1],d[3][0],d[3][1],d[4][0],d[4][1]);
        double[] m = KAISFacePreprocessor.similarityTransform(lm.points(), d);
        double maxMatrixErr = Math.max(Math.max(Math.abs(m[0]-1),Math.abs(m[4]-1)),
                Math.max(Math.max(Math.abs(m[1]),Math.abs(m[3])),Math.max(Math.abs(m[2]),Math.abs(m[5]))));
        if (maxMatrixErr > 2e-5) throw new AssertionError("SFace identity transform maxErr=" + maxMatrixErr);
        KAIFaceTensor t = KAISFacePreprocessor.alignAndPack(image,lm);
        float centerR = t.get(0,56,56), centerG = t.get(1,56,56), centerB = t.get(2,56,56);
        if (Math.abs(centerR-56)>1 || Math.abs(centerG-56)>1 || Math.abs(centerB-112)>1) {
            throw new AssertionError("SFace identity warp center=" + centerR + "," + centerG + "," + centerB);
        }
        System.out.printf(Locale.ROOT,"[KAI-FACE-SELFTEST] sface.align identity.maxMatrixErr=%.9g centerRGB=%.1f/%.1f/%.1f%n",
                maxMatrixErr,centerR,centerG,centerB);
    }

    private static void testVerification() {
        float[] a = {1,0,0,0};
        float[] b = {1,0,0,0};
        float[] c = {-1,0,0,0};
        KAIFaceVerificationResult same = KAISFaceVerifier.verifyDeepFaceCompatible(a,b);
        KAIFaceVerificationResult different = KAISFaceVerifier.verifyDeepFaceCompatible(a,c);
        if (!same.verified() || different.verified()) throw new AssertionError("verification threshold semantics");
        // DeepFace rounds distance to 6 decimals before threshold comparison.
        float simBoundary = 1.0f - 0.5930004f;
        KAIFaceVerificationResult roundedBoundary = KAISFaceVerifier.verifyDeepFaceCompatible(
                new float[]{1f,0f}, new float[]{simBoundary, (float)Math.sqrt(Math.max(0.0, 1.0 - simBoundary*simBoundary))});
        if (!roundedBoundary.verified() || Math.abs(roundedBoundary.cosineDistance()-0.593000f)>1e-6f)
            throw new AssertionError("DeepFace 6-decimal rounding parity: " + roundedBoundary);
        System.out.printf(Locale.ROOT,
                "[KAI-FACE-SELFTEST] verify deepface.threshold=%.3f same.distance=%.6f opposite.distance=%.6f%n",
                same.threshold(),same.cosineDistance(),different.cosineDistance());
    }

    private static void assertClose(float[] actual, float[] expected, float tol, String what) {
        if (actual.length != expected.length) throw new AssertionError(what + " length");
        float max=0;
        for(int i=0;i<actual.length;i++) max=Math.max(max,Math.abs(actual[i]-expected[i]));
        if(max>tol) throw new AssertionError(what+" maxAbs="+max+" tol="+tol);
    }
}
