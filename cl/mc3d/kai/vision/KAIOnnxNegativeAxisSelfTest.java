package cl.mc3d.kai.vision;

import java.util.Arrays;

/** Focused V6.32.0 checks for ONNX negative-axis normalization and generic ReduceMean. */
public final class KAIOnnxNegativeAxisSelfTest {
    private KAIOnnxNegativeAxisSelfTest() {}

    public static void main(String[] args) {
        float[] data = new float[12];
        for (int i = 0; i < data.length; i++) data[i] = i + 1;
        KAIYoloOnnxModel.Tensor input = new KAIYoloOnnxModel.Tensor(new int[]{2,2,3}, data);

        KAIYoloOnnxModel.Tensor last = KAIYoloOnnxModel.reduceMeanReference(input, new long[]{-1}, false, false);
        assertShape(last, 2, 2);
        assertData(last, 2f, 5f, 8f, 11f);

        KAIYoloOnnxModel.Tensor lastKeep = KAIYoloOnnxModel.reduceMeanReference(input, new long[]{-1}, true, false);
        assertShape(lastKeep, 2, 2, 1);
        assertData(lastKeep, 2f, 5f, 8f, 11f);

        KAIYoloOnnxModel.Tensor suffix = KAIYoloOnnxModel.reduceMeanReference(input, new long[]{-2,-1}, false, false);
        assertShape(suffix, 2);
        assertData(suffix, 3.5f, 9.5f);

        KAIYoloOnnxModel.Tensor arbitrary = KAIYoloOnnxModel.reduceMeanReference(input, new long[]{0,-1}, false, false);
        assertShape(arbitrary, 2);
        assertData(arbitrary, 5f, 8f);

        KAIYoloOnnxModel.Tensor all = KAIYoloOnnxModel.reduceMeanReference(input, new long[0], false, false);
        assertShape(all);
        assertData(all, 6.5f);

        KAIYoloOnnxModel.Tensor noop = KAIYoloOnnxModel.reduceMeanReference(input, new long[0], false, true);
        assertShape(noop, 2,2,3);
        assertData(noop, data);

        KAIYoloOnnxModel.Tensor scalar = new KAIYoloOnnxModel.Tensor(new int[0], new float[]{7f});
        KAIYoloOnnxModel.Tensor scalarMean = KAIYoloOnnxModel.reduceMeanReference(scalar, new long[0], false, false);
        assertShape(scalarMean);
        assertData(scalarMean, 7f);

        KAIYoloOnnxModel.Tensor matA = new KAIYoloOnnxModel.Tensor(new int[]{2,2,3}, data);
        KAIYoloOnnxModel.Tensor matB = new KAIYoloOnnxModel.Tensor(new int[]{1,3,2}, new float[]{1,0, 0,1, 1,1});
        KAIYoloOnnxModel.Tensor mat = KAIYoloOnnxModel.matmulReference(matA, matB);
        assertShape(mat, 2,2,2);
        assertData(mat, 4,5,10,11,16,17,22,23);

        KAIYoloOnnxModel.Tensor dot = KAIYoloOnnxModel.matmulReference(
                new KAIYoloOnnxModel.Tensor(new int[]{3}, new float[]{1,2,3}),
                new KAIYoloOnnxModel.Tensor(new int[]{3}, new float[]{4,5,6}));
        assertShape(dot);
        assertData(dot, 32f);

        boolean duplicateRejected = false;
        try {
            KAIYoloOnnxModel.reduceMeanReference(input, new long[]{-1,2}, false, false);
        } catch (IllegalArgumentException expected) {
            duplicateRejected = true;
        }
        if (!duplicateRejected) throw new AssertionError("duplicate axes must fail closed");

        System.out.println("[KAI-ONNX-NEGATIVE-AXIS-SELFTEST] PASS build=V6.32.0"
                + " last=" + Arrays.toString(last.data())
                + " suffix=" + Arrays.toString(suffix.data())
                + " arbitrary=" + Arrays.toString(arbitrary.data())
                + " all=" + Arrays.toString(all.data())
                + " batchedMatMul=" + Arrays.toString(mat.data()));
    }

    private static void assertShape(KAIYoloOnnxModel.Tensor t, int... expected) {
        if (!Arrays.equals(t.shape(), expected)) {
            throw new AssertionError("shape expected="+Arrays.toString(expected)+" actual="+Arrays.toString(t.shape()));
        }
    }

    private static void assertData(KAIYoloOnnxModel.Tensor t, float... expected) {
        float[] actual = t.data();
        if (actual.length != expected.length) throw new AssertionError("length expected="+expected.length+" actual="+actual.length);
        for (int i=0;i<actual.length;i++) {
            if (Math.abs(actual[i]-expected[i]) > 1e-6f) throw new AssertionError("data["+i+"] expected="+expected[i]+" actual="+actual[i]);
        }
    }
}
