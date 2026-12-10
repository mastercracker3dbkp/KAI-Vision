package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;

/**
 * SFace 1:1 verification semantics. This layer deliberately separates model
 * inference from matching so Python/DeepFace parity can be measured embedding
 * by embedding before the ONNX execution backend is promoted.
 */
public final class KAISFaceVerifier {
    /** DeepFace current SFace cosine-distance threshold used by verify(). */
    public static final float DEEPFACE_SFACE_COSINE_DISTANCE_THRESHOLD = 0.593f;
    /** OpenCV Zoo SFace cosine-similarity sample threshold. */
    public static final float OPENCV_SFACE_COSINE_SIMILARITY_THRESHOLD = 0.363f;

    private KAISFaceVerifier() { }

    public static KAIFaceVerificationResult verifyDeepFaceCompatible(float[] embeddingA, float[] embeddingB) {
        float simRaw = KAIFaceCpuPrimitives.cosineSimilarity(embeddingA, embeddingB);
        // DeepFace find_distance() rounds the metric to 6 decimals before verify()
        // applies the model threshold. Preserve that behavior for boundary parity.
        float dist = round6(1.0f - simRaw);
        float sim = 1.0f - dist;
        return new KAIFaceVerificationResult(
                dist <= DEEPFACE_SFACE_COSINE_DISTANCE_THRESHOLD,
                sim, dist, DEEPFACE_SFACE_COSINE_DISTANCE_THRESHOLD,
                KAIFaceVerificationResult.ThresholdPolicy.DEEPFACE_SFACE_COSINE_DISTANCE,
                embeddingA.length);
    }

    private static float round6(float v) {
        if (!Float.isFinite(v)) return v;
        return (float) (Math.round((double) v * 1_000_000.0d) / 1_000_000.0d);
    }

    public static KAIFaceVerificationResult verifyOpenCvCompatible(float[] embeddingA, float[] embeddingB) {
        float sim = KAIFaceCpuPrimitives.cosineSimilarity(embeddingA, embeddingB);
        float dist = 1.0f - sim;
        return new KAIFaceVerificationResult(
                sim >= OPENCV_SFACE_COSINE_SIMILARITY_THRESHOLD,
                sim, dist, OPENCV_SFACE_COSINE_SIMILARITY_THRESHOLD,
                KAIFaceVerificationResult.ThresholdPolicy.OPENCV_SFACE_COSINE_SIMILARITY,
                embeddingA.length);
    }

    public static KAIFaceVerificationResult verifyCosineDistance(float[] embeddingA, float[] embeddingB, float threshold) {
        if (!(threshold >= 0.0f) || !Float.isFinite(threshold)) throw new IllegalArgumentException("invalid threshold");
        float sim = KAIFaceCpuPrimitives.cosineSimilarity(embeddingA, embeddingB);
        float dist = 1.0f - sim;
        return new KAIFaceVerificationResult(
                dist <= threshold, sim, dist, threshold,
                KAIFaceVerificationResult.ThresholdPolicy.CUSTOM_COSINE_DISTANCE,
                embeddingA.length);
    }

    public static KAIFaceVerificationResult verifyAligned(
            BufferedImage alignedA, BufferedImage alignedB,
            KAIFaceEmbeddingModel model, float distanceThreshold) {
        if (model == null) throw new IllegalArgumentException("face embedding model required");
        float[] a = model.embed(KAISFacePreprocessor.packAligned(alignedA));
        float[] b = model.embed(KAISFacePreprocessor.packAligned(alignedB));
        return verifyCosineDistance(a, b, distanceThreshold);
    }
}
