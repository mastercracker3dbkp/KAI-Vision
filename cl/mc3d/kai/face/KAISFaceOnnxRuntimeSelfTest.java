package cl.mc3d.kai.face;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Synthetic dependency-free ONNX runtime test.
 * V6.32.0 explicitly exercises the exact lightweight op family observed in
 * the official SFace graph, including its final rank-2 BatchNormalization:
 * Sub -> Mul -> ... -> Dropout -> Flatten -> Gemm -> BatchNormalization.
 */
public final class KAISFaceOnnxRuntimeSelfTest {
    public static void main(String[] args) throws Exception {
        float[] w = new float[3 * 128];
        for (int k = 0; k < 3; k++) {
            for (int j = 0; j < 128; j++) {
                w[k * 128 + j] = (j % 3) == k ? 1f : 0f;
            }
        }

        byte[] mean = tensor("Mean", new long[]{}, new float[]{1f});
        byte[] scale = tensor("Scale", new long[]{}, new float[]{2f});
        byte[] wt = tensor("B", new long[]{3, 128}, w);
        float[] gamma = new float[128], beta = new float[128], movingMean = new float[128], movingVar = new float[128];
        java.util.Arrays.fill(gamma, 1.5f);
        java.util.Arrays.fill(beta, 0.25f);
        java.util.Arrays.fill(movingVar, 4f);
        byte[] bnGamma = tensor("fc1_gamma", new long[]{128}, gamma);
        byte[] bnBeta = tensor("fc1_beta", new long[]{128}, beta);
        byte[] bnMean = tensor("fc1_moving_mean", new long[]{128}, movingMean);
        byte[] bnVar = tensor("fc1_moving_var", new long[]{128}, movingVar);

        byte[] sub = node(new String[]{"X", "Mean"}, new String[]{"S"}, "sub", "Sub");
        byte[] mul = node(new String[]{"S", "Scale"}, new String[]{"M"}, "mul", "Mul");
        byte[] gap = node(new String[]{"M"}, new String[]{"G"}, "gap", "GlobalAveragePool");
        byte[] drop = node(new String[]{"G"}, new String[]{"D"}, "drop", "Dropout");
        byte[] flat = node(new String[]{"D"}, new String[]{"F"}, "flat", "Flatten", attrI("axis", 1));
        byte[] gemm = node(new String[]{"F", "B"}, new String[]{"pre_fc1"}, "gemm", "Gemm");
        byte[] bn = node(new String[]{"pre_fc1", "fc1_gamma", "fc1_beta", "fc1_moving_mean", "fc1_moving_var"},
                new String[]{"fc1"}, "fc1", "BatchNormalization");

        byte[] graph = msg(
                bytes(1, sub), bytes(1, mul), bytes(1, gap), bytes(1, drop), bytes(1, flat), bytes(1, gemm), bytes(1, bn),
                str(2, "rt"), bytes(5, mean), bytes(5, scale), bytes(5, wt),
                bytes(5, bnGamma), bytes(5, bnBeta), bytes(5, bnMean), bytes(5, bnVar),
                bytes(11, msg(str(1, "X"))), bytes(12, msg(str(1, "fc1"))));
        byte[] modelBytes = msg(var(1, 7), bytes(7, graph), bytes(8, msg(str(1, ""), var(2, 13))));

        Path p = Files.createTempFile("kai-sface-rt-", ".onnx");
        try {
            Files.write(p, modelBytes);
            KAISFaceOnnxModel model = KAISFaceOnnxModel.load(p);
            float[] x = new float[3 * 112 * 112];
            int q = 112 * 112;
            java.util.Arrays.fill(x, 0, q, 1f);
            java.util.Arrays.fill(x, q, 2 * q, 2f);
            java.util.Arrays.fill(x, 2 * q, 3 * q, 3f);
            float[] y = model.embed(new KAIFaceTensor(3, 112, 112, x));
            float max = 0f;
            for (int j = 0; j < 128; j++) {
                float pre = 2f * (j % 3); // (channelMean - 1) * 2
                float expected = (float)(1.5 * pre / Math.sqrt(4.0 + 1e-5) + 0.25);
                max = Math.max(max, Math.abs(y[j] - expected));
            }
            if (max > 1e-5f) throw new AssertionError("max=" + max);
            System.out.printf("[KAI-SFACE-ONNX-RUNTIME-SELFTEST] PASS version=V6.32.0 dim=%d maxAbs=%.9f ops=Sub,Mul,GlobalAveragePool,Dropout,Flatten,Gemm,BatchNormalizationRank2%n", y.length, max);
        } finally {
            Files.deleteIfExists(p);
        }
    }

    static byte[] node(String[] in, String[] out, String name, String op, byte[]... attrs) {
        ByteArrayOutputStream o = new ByteArrayOutputStream();
        for (String s : in) o.writeBytes(str(1, s));
        for (String s : out) o.writeBytes(str(2, s));
        o.writeBytes(str(3, name));
        o.writeBytes(str(4, op));
        for (byte[] b : attrs) o.writeBytes(bytes(5, b));
        return o.toByteArray();
    }
    static byte[] attrI(String n, long v) { return msg(str(1, n), var(3, v)); }
    static byte[] tensor(String n, long[] d, float[] v) {
        ByteArrayOutputStream o = new ByteArrayOutputStream();
        for (long x : d) o.writeBytes(var(1, x));
        o.writeBytes(var(2, KAIOnnxLite.FLOAT));
        for (float x : v) o.writeBytes(f32(4, x));
        o.writeBytes(str(8, n));
        return o.toByteArray();
    }
    static byte[] msg(byte[]... x) { ByteArrayOutputStream o = new ByteArrayOutputStream(); for (byte[] b : x) o.writeBytes(b); return o.toByteArray(); }
    static byte[] str(int f, String s) { return bytes(f, s.getBytes(StandardCharsets.UTF_8)); }
    static byte[] bytes(int f, byte[] b) { ByteArrayOutputStream o = new ByteArrayOutputStream(); wv(o, ((long) f << 3) | 2); wv(o, b.length); o.writeBytes(b); return o.toByteArray(); }
    static byte[] var(int f, long v) { ByteArrayOutputStream o = new ByteArrayOutputStream(); wv(o, (long) f << 3); wv(o, v); return o.toByteArray(); }
    static byte[] f32(int f, float v) { ByteArrayOutputStream o = new ByteArrayOutputStream(); wv(o, ((long) f << 3) | 5); o.writeBytes(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(v).array()); return o.toByteArray(); }
    static void wv(ByteArrayOutputStream o, long v) { while ((v & ~127L) != 0) { o.write((int) ((v & 127) | 128)); v >>>= 7; } o.write((int) v); }
}
