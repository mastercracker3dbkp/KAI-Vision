package cl.mc3d.kai.face;

import java.util.Arrays;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveAction;

/**
 * V6.32.0 optimized CPU authority for compact face CNNs (SFace/MobileFaceNet
 * class). Numerical semantics remain auditable while hot SFace paths use
 * specialized 1x1/depthwise kernels, deterministic output-channel parallelism,
 * and zero-copy internal tensor handoff. This remains the numerical gate for
 * a later CUDA implementation.
 */
public final class KAIFaceCpuPrimitives {
    private KAIFaceCpuPrimitives() { }

    private static final int FACE_THREADS = Math.max(1, Integer.getInteger(
            "kai.face.threads", Math.min(8, Math.max(1, Runtime.getRuntime().availableProcessors() - 2))));
    private static final ForkJoinPool FACE_POOL = FACE_THREADS > 1 ? new ForkJoinPool(FACE_THREADS) : null;
    private static final int PARALLEL_MIN_WORK = Math.max(32768,
            Integer.getInteger("kai.face.parallelMinWork", 131072));

    public static int configuredThreads() { return FACE_THREADS; }
    public static int parallelMinWork() { return PARALLEL_MIN_WORK; }

    private static void forEachOutputChannel(int outChannels, long work, java.util.function.IntConsumer body) {
        if (FACE_POOL == null || outChannels < 4 || work < PARALLEL_MIN_WORK) {
            for (int oc = 0; oc < outChannels; oc++) body.accept(oc);
            return;
        }
        FACE_POOL.invoke(new ChannelTask(0, outChannels, body));
    }

    private static final class ChannelTask extends RecursiveAction {
        private static final int GRAIN = 4;
        final int lo, hi;
        final java.util.function.IntConsumer body;
        ChannelTask(int lo, int hi, java.util.function.IntConsumer body) { this.lo=lo; this.hi=hi; this.body=body; }
        @Override protected void compute() {
            if (hi - lo <= GRAIN) {
                for (int i=lo;i<hi;i++) body.accept(i);
            } else {
                int mid=(lo+hi)>>>1;
                invokeAll(new ChannelTask(lo,mid,body), new ChannelTask(mid,hi,body));
            }
        }
    }

    /**
     * ONNX-style Conv over one NCHW image.
     * weights layout: [outChannels][inChannels/groups][kernelH][kernelW].
     */
    public static KAIFaceTensor conv2d(
            KAIFaceTensor input,
            float[] weights,
            float[] bias,
            int outChannels,
            int kernelH, int kernelW,
            int strideH, int strideW,
            int padTop, int padLeft, int padBottom, int padRight,
            int dilationH, int dilationW,
            int groups) {
        require(input != null, "input");
        require(weights != null, "weights");
        require(outChannels > 0 && kernelH > 0 && kernelW > 0, "conv geometry");
        require(strideH > 0 && strideW > 0 && dilationH > 0 && dilationW > 0, "conv stride/dilation");
        require(groups > 0 && input.channels() % groups == 0 && outChannels % groups == 0, "conv groups");
        require(padTop >= 0 && padLeft >= 0 && padBottom >= 0 && padRight >= 0, "conv padding");
        int inPerGroup = input.channels() / groups;
        int outPerGroup = outChannels / groups;
        int expectedWeights = Math.multiplyExact(outChannels,
                Math.multiplyExact(inPerGroup, Math.multiplyExact(kernelH, kernelW)));
        require(weights.length == expectedWeights, "conv weights length");
        require(bias == null || bias.length == outChannels, "conv bias length");

        int effectiveKH = dilationH * (kernelH - 1) + 1;
        int effectiveKW = dilationW * (kernelW - 1) + 1;
        int outH = (input.height() + padTop + padBottom - effectiveKH) / strideH + 1;
        int outW = (input.width() + padLeft + padRight - effectiveKW) / strideW + 1;
        require(outH > 0 && outW > 0, "conv output geometry");

        float[] src = input.dataInternal();
        float[] out = new float[Math.multiplyExact(outChannels, Math.multiplyExact(outH, outW))];
        int inPlane = input.height() * input.width();
        int outPlane = outH * outW;
        int kernelPlane = kernelH * kernelW;
        long macs = (long) outChannels * outPlane * inPerGroup * kernelPlane;

        // SFace is dominated by 1x1 pointwise and 3x3 depthwise convolutions.
        // These paths preserve the original per-output accumulation order while
        // removing geometry/bounds work from the innermost loops.
        if (kernelH == 1 && kernelW == 1 && dilationH == 1 && dilationW == 1
                && padTop == 0 && padLeft == 0 && padBottom == 0 && padRight == 0) {
            forEachOutputChannel(outChannels, macs, oc -> {
                int group = oc / outPerGroup;
                int inBaseChannel = group * inPerGroup;
                int weightOcBase = oc * inPerGroup;
                float b = bias == null ? 0.0f : bias[oc];
                int outBase = oc * outPlane;
                for (int oy = 0; oy < outH; oy++) {
                    int iy = oy * strideH;
                    int srcRow = iy * input.width();
                    int outRow = outBase + oy * outW;
                    for (int ox = 0; ox < outW; ox++) {
                        int ix = ox * strideW;
                        int p = srcRow + ix;
                        double sum = b;
                        for (int icg = 0; icg < inPerGroup; icg++) {
                            sum += (double) src[(inBaseChannel + icg) * inPlane + p]
                                    * weights[weightOcBase + icg];
                        }
                        out[outRow + ox] = (float) sum;
                    }
                }
            });
            return KAIFaceTensor.wrapTrusted(outChannels, outH, outW, out);
        }

        if (groups == input.channels() && inPerGroup == 1) {
            forEachOutputChannel(outChannels, macs, oc -> {
                int group = oc / outPerGroup;
                int srcC = group * inPlane;
                int wBase = oc * kernelPlane;
                float b = bias == null ? 0.0f : bias[oc];
                int outBase = oc * outPlane;
                for (int oy = 0; oy < outH; oy++) {
                    int iy0 = oy * strideH - padTop;
                    int kyStart = Math.max(0, Math.floorDiv(-iy0 + dilationH - 1, dilationH));
                    int kyEnd = Math.min(kernelH, Math.floorDiv(input.height() - 1 - iy0, dilationH) + 1);
                    int outRow = outBase + oy * outW;
                    for (int ox = 0; ox < outW; ox++) {
                        int ix0 = ox * strideW - padLeft;
                        int kxStart = Math.max(0, Math.floorDiv(-ix0 + dilationW - 1, dilationW));
                        int kxEnd = Math.min(kernelW, Math.floorDiv(input.width() - 1 - ix0, dilationW) + 1);
                        double sum = b;
                        for (int ky = kyStart; ky < kyEnd; ky++) {
                            int srcY = srcC + (iy0 + ky * dilationH) * input.width();
                            int wY = wBase + ky * kernelW;
                            for (int kx = kxStart; kx < kxEnd; kx++) {
                                sum += (double) src[srcY + ix0 + kx * dilationW] * weights[wY + kx];
                            }
                        }
                        out[outRow + ox] = (float) sum;
                    }
                }
            });
            return KAIFaceTensor.wrapTrusted(outChannels, outH, outW, out);
        }

        forEachOutputChannel(outChannels, macs, oc -> {
            int group = oc / outPerGroup;
            int inBaseChannel = group * inPerGroup;
            int weightOcBase = oc * inPerGroup * kernelPlane;
            float b = bias == null ? 0.0f : bias[oc];
            int outBase = oc * outPlane;
            for (int oy = 0; oy < outH; oy++) {
                int iy0 = oy * strideH - padTop;
                for (int ox = 0; ox < outW; ox++) {
                    int ix0 = ox * strideW - padLeft;
                    double sum = b;
                    for (int icg = 0; icg < inPerGroup; icg++) {
                        int ic = inBaseChannel + icg;
                        int srcC = ic * inPlane;
                        int wC = weightOcBase + icg * kernelPlane;
                        for (int ky = 0; ky < kernelH; ky++) {
                            int iy = iy0 + ky * dilationH;
                            if (iy < 0 || iy >= input.height()) continue;
                            int srcY = srcC + iy * input.width();
                            int wY = wC + ky * kernelW;
                            for (int kx = 0; kx < kernelW; kx++) {
                                int ix = ix0 + kx * dilationW;
                                if (ix < 0 || ix >= input.width()) continue;
                                sum += (double) src[srcY + ix] * weights[wY + kx];
                            }
                        }
                    }
                    out[outBase + oy * outW + ox] = (float) sum;
                }
            }
        });
        return KAIFaceTensor.wrapTrusted(outChannels, outH, outW, out);
    }

    /** Depthwise Conv2D, multiplier >= 1. Weight layout [C*multiplier][1][kH][kW]. */
    public static KAIFaceTensor depthwiseConv2d(
            KAIFaceTensor input,
            float[] weights,
            float[] bias,
            int multiplier,
            int kernelH, int kernelW,
            int strideH, int strideW,
            int padTop, int padLeft, int padBottom, int padRight,
            int dilationH, int dilationW) {
        require(multiplier > 0, "depthwise multiplier");
        return conv2d(input, weights, bias, input.channels() * multiplier,
                kernelH, kernelW, strideH, strideW,
                padTop, padLeft, padBottom, padRight,
                dilationH, dilationW, input.channels());
    }

    /** BatchNormalization inference: y = scale*(x-mean)/sqrt(var+eps)+bias. */
    public static KAIFaceTensor batchNorm(
            KAIFaceTensor input, float[] scale, float[] bias,
            float[] mean, float[] variance, float epsilon) {
        require(input != null, "input");
        int c = input.channels();
        require(scale != null && scale.length == c, "bn scale");
        require(bias != null && bias.length == c, "bn bias");
        require(mean != null && mean.length == c, "bn mean");
        require(variance != null && variance.length == c, "bn variance");
        require(epsilon > 0.0f && Float.isFinite(epsilon), "bn epsilon");
        float[] src = input.dataInternal();
        float[] out = new float[src.length];
        int plane = input.height() * input.width();
        for (int ch = 0; ch < c; ch++) {
            double inv = 1.0 / Math.sqrt(variance[ch] + epsilon);
            float mul = (float) (scale[ch] * inv);
            float add = bias[ch] - mean[ch] * mul;
            int base = ch * plane;
            for (int i = 0; i < plane; i++) out[base + i] = src[base + i] * mul + add;
        }
        return KAIFaceTensor.wrapTrusted(c, input.height(), input.width(), out);
    }

    /** ONNX PRelu channel broadcasting. slope may be scalar or one value per channel. */
    public static KAIFaceTensor prelu(KAIFaceTensor input, float[] slope) {
        require(input != null, "input");
        require(slope != null && (slope.length == 1 || slope.length == input.channels()), "prelu slope");
        float[] src = input.dataInternal();
        float[] out = new float[src.length];
        int plane = input.height() * input.width();
        for (int ch = 0; ch < input.channels(); ch++) {
            float s = slope.length == 1 ? slope[0] : slope[ch];
            int base = ch * plane;
            for (int i = 0; i < plane; i++) {
                float v = src[base + i];
                out[base + i] = v >= 0.0f ? v : v * s;
            }
        }
        return KAIFaceTensor.wrapTrusted(input.channels(), input.height(), input.width(), out);
    }

    public static KAIFaceTensor relu(KAIFaceTensor input) {
        require(input != null, "input");
        float[] out = input.data();
        for (int i = 0; i < out.length; i++) if (out[i] < 0.0f) out[i] = 0.0f;
        return KAIFaceTensor.wrapTrusted(input.channels(), input.height(), input.width(), out);
    }

    public static KAIFaceTensor add(KAIFaceTensor a, KAIFaceTensor b) {
        requireSameShape(a, b, "add");
        float[] aa = a.dataInternal(), bb = b.dataInternal(), out = new float[aa.length];
        for (int i = 0; i < out.length; i++) out[i] = aa[i] + bb[i];
        return KAIFaceTensor.wrapTrusted(a.channels(), a.height(), a.width(), out);
    }

    public static KAIFaceTensor multiply(KAIFaceTensor a, KAIFaceTensor b) {
        requireSameShape(a, b, "multiply");
        float[] aa = a.dataInternal(), bb = b.dataInternal(), out = new float[aa.length];
        for (int i = 0; i < out.length; i++) out[i] = aa[i] * bb[i];
        return KAIFaceTensor.wrapTrusted(a.channels(), a.height(), a.width(), out);
    }

    public static KAIFaceTensor maxPool2d(KAIFaceTensor input,
            int kernelH, int kernelW, int strideH, int strideW,
            int padTop, int padLeft, int padBottom, int padRight) {
        require(input != null, "input");
        require(kernelH > 0 && kernelW > 0 && strideH > 0 && strideW > 0, "maxpool geometry");
        int outH = (input.height() + padTop + padBottom - kernelH) / strideH + 1;
        int outW = (input.width() + padLeft + padRight - kernelW) / strideW + 1;
        require(outH > 0 && outW > 0, "maxpool output");
        float[] src = input.dataInternal();
        float[] out = new float[input.channels() * outH * outW];
        int inPlane = input.height() * input.width(), outPlane = outH * outW;
        for (int c = 0; c < input.channels(); c++) {
            for (int oy = 0; oy < outH; oy++) for (int ox = 0; ox < outW; ox++) {
                float max = -Float.MAX_VALUE;
                boolean any = false;
                int iy0 = oy * strideH - padTop, ix0 = ox * strideW - padLeft;
                for (int ky = 0; ky < kernelH; ky++) {
                    int iy = iy0 + ky;
                    if (iy < 0 || iy >= input.height()) continue;
                    for (int kx = 0; kx < kernelW; kx++) {
                        int ix = ix0 + kx;
                        if (ix < 0 || ix >= input.width()) continue;
                        max = Math.max(max, src[c * inPlane + iy * input.width() + ix]);
                        any = true;
                    }
                }
                out[c * outPlane + oy * outW + ox] = any ? max : 0.0f;
            }
        }
        return KAIFaceTensor.wrapTrusted(input.channels(), outH, outW, out);
    }

    public static KAIFaceTensor avgPool2d(KAIFaceTensor input,
            int kernelH, int kernelW, int strideH, int strideW,
            int padTop, int padLeft, int padBottom, int padRight,
            boolean countIncludePad) {
        require(input != null, "input");
        require(kernelH > 0 && kernelW > 0 && strideH > 0 && strideW > 0, "avgpool geometry");
        int outH = (input.height() + padTop + padBottom - kernelH) / strideH + 1;
        int outW = (input.width() + padLeft + padRight - kernelW) / strideW + 1;
        require(outH > 0 && outW > 0, "avgpool output");
        float[] src = input.dataInternal();
        float[] out = new float[input.channels() * outH * outW];
        int inPlane = input.height() * input.width(), outPlane = outH * outW;
        for (int c = 0; c < input.channels(); c++) {
            for (int oy = 0; oy < outH; oy++) for (int ox = 0; ox < outW; ox++) {
                double sum = 0.0;
                int count = 0;
                int iy0 = oy * strideH - padTop, ix0 = ox * strideW - padLeft;
                for (int ky = 0; ky < kernelH; ky++) {
                    int iy = iy0 + ky;
                    for (int kx = 0; kx < kernelW; kx++) {
                        int ix = ix0 + kx;
                        if (iy >= 0 && iy < input.height() && ix >= 0 && ix < input.width()) {
                            sum += src[c * inPlane + iy * input.width() + ix];
                            count++;
                        } else if (countIncludePad) {
                            count++;
                        }
                    }
                }
                out[c * outPlane + oy * outW + ox] = count == 0 ? 0.0f : (float) (sum / count);
            }
        }
        return KAIFaceTensor.wrapTrusted(input.channels(), outH, outW, out);
    }

    public static float[] globalAveragePool(KAIFaceTensor input) {
        require(input != null, "input");
        int plane = input.height() * input.width();
        float[] src = input.dataInternal();
        float[] out = new float[input.channels()];
        for (int c = 0; c < input.channels(); c++) {
            double sum = 0.0;
            int base = c * plane;
            for (int i = 0; i < plane; i++) sum += src[base + i];
            out[c] = (float) (sum / plane);
        }
        return out;
    }

    /** NCHW flatten in storage order. */
    public static float[] flatten(KAIFaceTensor input) {
        require(input != null, "input");
        return input.data();
    }

    /** Dense/GEMM: weights [out][in]. */
    public static float[] dense(float[] input, float[] weights, float[] bias, int out, int in) {
        require(input != null && input.length == in, "dense input");
        require(weights != null && weights.length == Math.multiplyExact(out, in), "dense weights");
        require(bias == null || bias.length == out, "dense bias");
        float[] y = new float[out];
        for (int r = 0; r < out; r++) {
            double sum = bias == null ? 0.0 : bias[r];
            int w = r * in;
            for (int c = 0; c < in; c++) sum += (double) weights[w + c] * input[c];
            y[r] = (float) sum;
        }
        return y;
    }

    /** Generic 2-D transpose for flattened row-major matrices. */
    public static float[] transpose2d(float[] input, int rows, int cols) {
        require(input != null && input.length == Math.multiplyExact(rows, cols), "transpose input");
        float[] out = new float[input.length];
        for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) out[c * rows + r] = input[r * cols + c];
        return out;
    }

    /** Reshape is metadata-only semantically; return a defensive copy for public safety. */
    public static float[] reshape(float[] input, int... dimensions) {
        require(input != null && dimensions != null && dimensions.length > 0, "reshape input");
        long product = 1L;
        for (int d : dimensions) { require(d > 0, "reshape dimension"); product *= d; }
        require(product == input.length, "reshape element count");
        return input.clone();
    }

    /** Squeeze validates that every requested axis has dimension one. */
    public static int[] squeezeShape(int[] shape, int... axes) {
        require(shape != null, "squeeze shape");
        boolean[] remove = new boolean[shape.length];
        if (axes == null || axes.length == 0) {
            for (int i = 0; i < shape.length; i++) remove[i] = shape[i] == 1;
        } else {
            for (int axis : axes) {
                int a = axis < 0 ? axis + shape.length : axis;
                require(a >= 0 && a < shape.length && shape[a] == 1, "squeeze axis");
                remove[a] = true;
            }
        }
        int n = 0;
        for (boolean r : remove) if (!r) n++;
        int[] out = new int[n];
        for (int i = 0, j = 0; i < shape.length; i++) if (!remove[i]) out[j++] = shape[i];
        return out;
    }

    public static float[] concat1d(float[]... arrays) {
        require(arrays != null && arrays.length > 0, "concat arrays");
        int n = 0;
        for (float[] a : arrays) { require(a != null, "concat member"); n = Math.addExact(n, a.length); }
        float[] out = new float[n];
        int p = 0;
        for (float[] a : arrays) { System.arraycopy(a, 0, out, p, a.length); p += a.length; }
        return out;
    }

    public static float[] l2Normalize(float[] input) {
        require(input != null && input.length > 0, "l2 input");
        double ss = 0.0;
        for (float v : input) ss += (double) v * v;
        require(ss > 0.0 && Double.isFinite(ss), "l2 norm");
        float inv = (float) (1.0 / Math.sqrt(ss));
        float[] out = new float[input.length];
        for (int i = 0; i < input.length; i++) out[i] = input[i] * inv;
        return out;
    }

    public static float cosineSimilarity(float[] a, float[] b) {
        require(a != null && b != null && a.length == b.length && a.length > 0, "cosine input");
        double dot = 0.0, aa = 0.0, bb = 0.0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
            aa += (double) a[i] * a[i];
            bb += (double) b[i] * b[i];
        }
        require(aa > 0.0 && bb > 0.0, "cosine zero norm");
        return (float) (dot / Math.sqrt(aa * bb));
    }

    /** DeepFace's cosine metric: lower is more similar. */
    public static float cosineDistance(float[] a, float[] b) {
        return 1.0f - cosineSimilarity(a, b);
    }

    public static float euclidean(float[] a, float[] b) {
        require(a != null && b != null && a.length == b.length && a.length > 0, "euclidean input");
        double ss = 0.0;
        for (int i = 0; i < a.length; i++) { double d = a[i] - b[i]; ss += d * d; }
        return (float) Math.sqrt(ss);
    }

    public static float maxAbsDiff(float[] a, float[] b) {
        require(a != null && b != null && a.length == b.length, "diff input");
        float max = 0.0f;
        for (int i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
        return max;
    }

    private static void requireSameShape(KAIFaceTensor a, KAIFaceTensor b, String op) {
        require(a != null && b != null && a.channels() == b.channels()
                && a.height() == b.height() && a.width() == b.width(), op + " shape");
    }

    private static void require(boolean condition, String what) {
        if (!condition) throw new IllegalArgumentException("invalid " + what);
    }
}
