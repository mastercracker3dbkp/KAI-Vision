package cl.mc3d.kai.vision.marqo;

/** Per-image server-only dense CUDA adapter. Returning null means CPU executes the op. */
interface KAIMarqoDenseBackend extends AutoCloseable {
    float[][] linear(String layer, float[][] rows, float[] weights, float[] bias, int in, int out) throws Exception;
    /** True only if a real GPU kernel completed successfully for this image. */
    boolean usedAccelerator();
    @Override void close() throws Exception;
}
