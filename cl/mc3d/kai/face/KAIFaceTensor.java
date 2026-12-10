package cl.mc3d.kai.face;

import java.util.Arrays;

/**
 * Dense float tensor for the face/compact-CNN path. Layout is always NCHW with
 * batch=1 omitted from storage: [channels][height][width], width contiguous.
 *
 * V6.32.0 keeps a small, dependency-free CPU numerical authority that
 * can later be promoted to Phoenix CUDA without changing SFace semantics.
 */
public final class KAIFaceTensor {
    private final int channels;
    private final int height;
    private final int width;
    private final float[] data;

    public KAIFaceTensor(int channels, int height, int width, float[] data) {
        this(channels, height, width, data, true);
    }

    private KAIFaceTensor(int channels, int height, int width, float[] data, boolean copy) {
        if (channels <= 0 || height <= 0 || width <= 0) {
            throw new IllegalArgumentException("invalid face tensor shape");
        }
        int expected = Math.multiplyExact(channels, Math.multiplyExact(height, width));
        if (data == null || data.length != expected) {
            throw new IllegalArgumentException("face tensor data length mismatch: expected="
                    + expected + " actual=" + (data == null ? -1 : data.length));
        }
        this.channels = channels;
        this.height = height;
        this.width = width;
        this.data = copy ? data.clone() : data;
    }

    /**
     * Package-private zero-copy constructor for arrays freshly allocated by the
     * KAI face runtime. Callers must never mutate the array after wrapping it.
     * Public callers retain the defensive-copy semantics of the normal ctor.
     */
    static KAIFaceTensor wrapTrusted(int channels, int height, int width, float[] data) {
        return new KAIFaceTensor(channels, height, width, data, false);
    }

    public int channels() { return channels; }
    public int height() { return height; }
    public int width() { return width; }
    public int elements() { return data.length; }
    public float[] data() { return data.clone(); }

    float[] dataInternal() { return data; }

    public float get(int c, int y, int x) {
        if (c < 0 || c >= channels || y < 0 || y >= height || x < 0 || x >= width) {
            throw new IndexOutOfBoundsException();
        }
        return data[(c * height + y) * width + x];
    }

    public KAIFaceTensor copy() {
        return new KAIFaceTensor(channels, height, width, data);
    }

    @Override public String toString() {
        return "KAIFaceTensor[1x" + channels + "x" + height + "x" + width
                + ", elements=" + data.length + "]";
    }

    @Override public boolean equals(Object o) {
        if (!(o instanceof KAIFaceTensor t)) return false;
        return channels == t.channels && height == t.height && width == t.width
                && Arrays.equals(data, t.data);
    }

    @Override public int hashCode() {
        int h = 31 * (31 * channels + height) + width;
        return 31 * h + Arrays.hashCode(data);
    }
}
