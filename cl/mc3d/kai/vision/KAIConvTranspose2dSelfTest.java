package cl.mc3d.kai.vision;

import java.util.Arrays;

/** Focused V6.32.0 numerical checks for the ONNX ConvTranspose NCHW path. */
public final class KAIConvTranspose2dSelfTest {
    private KAIConvTranspose2dSelfTest() { }

    public static void main(String[] args) {
        if (!KAIYoloOnnxModel.supportsOperation("ConvTranspose"))
            throw new AssertionError("ConvTranspose must be advertised as supported");

        KAIYoloOnnxModel.Tensor x = new KAIYoloOnnxModel.Tensor(
                new int[]{1,1,2,2}, new float[]{1,2,3,4});
        KAIYoloOnnxModel.Tensor w = new KAIYoloOnnxModel.Tensor(
                new int[]{1,1,2,2}, new float[]{1,1,1,1});
        KAIYoloOnnxModel.Tensor y = KAIYoloOnnxModel.convTransposeReference(
                x, w, null, new int[]{2,2}, new int[]{0,0,0,0},
                new int[]{1,1}, 1, new int[]{0,0});
        assertShape(y.shape(), new int[]{1,1,4,4});
        assertClose(y.data(), new float[]{
                1,1,2,2,
                1,1,2,2,
                3,3,4,4,
                3,3,4,4}, 1e-6f);

        KAIYoloOnnxModel.Tensor gx = new KAIYoloOnnxModel.Tensor(
                new int[]{1,2,1,1}, new float[]{2,3});
        KAIYoloOnnxModel.Tensor gw = new KAIYoloOnnxModel.Tensor(
                new int[]{2,1,1,1}, new float[]{4,5});
        KAIYoloOnnxModel.Tensor gy = KAIYoloOnnxModel.convTransposeReference(
                gx, gw, new float[]{1,-1}, new int[]{1,1}, new int[]{0,0,0,0},
                new int[]{1,1}, 2, new int[]{0,0});
        assertShape(gy.shape(), new int[]{1,2,1,1});
        assertClose(gy.data(), new float[]{9,14}, 1e-6f);

        KAIYoloOnnxModel.Tensor ox = new KAIYoloOnnxModel.Tensor(
                new int[]{1,1,1,1}, new float[]{7});
        KAIYoloOnnxModel.Tensor ow = new KAIYoloOnnxModel.Tensor(
                new int[]{1,1,1,1}, new float[]{2});
        KAIYoloOnnxModel.Tensor oy = KAIYoloOnnxModel.convTransposeReference(
                ox, ow, null, new int[]{2,2}, new int[]{0,0,0,0},
                new int[]{1,1}, 1, new int[]{1,1});
        assertShape(oy.shape(), new int[]{1,1,2,2});
        assertClose(oy.data(), new float[]{14,0,0,0}, 1e-6f);

        System.out.println("[KAI-CONVTRANSPOSE2D-SELFTEST] PASS build=V6.32.0"
                + " supportedOps=" + KAIYoloOnnxModel.supportedOperations().size());
    }

    private static void assertShape(int[] got, int[] expected) {
        if (!Arrays.equals(got, expected)) throw new AssertionError("shape=" + Arrays.toString(got)
                + " expected=" + Arrays.toString(expected));
    }

    private static void assertClose(float[] got, float[] expected, float eps) {
        if (got.length != expected.length) throw new AssertionError("length");
        for (int i=0;i<got.length;i++) if (Math.abs(got[i]-expected[i]) > eps)
            throw new AssertionError("index="+i+" got="+got[i]+" expected="+expected[i]);
    }
}
