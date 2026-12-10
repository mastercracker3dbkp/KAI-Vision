package cl.mc3d.kai.face;

/** Immutable 1:1 verification result. */
public record KAIFaceVerificationResult(
        boolean verified,
        float cosineSimilarity,
        float cosineDistance,
        float threshold,
        ThresholdPolicy thresholdPolicy,
        int embeddingDimensions) {

    public enum ThresholdPolicy {
        /** DeepFace verify(model_name=SFace, distance_metric=cosine): distance <= threshold. */
        DEEPFACE_SFACE_COSINE_DISTANCE,
        /** OpenCV SFace sample/API: cosine similarity >= threshold. */
        OPENCV_SFACE_COSINE_SIMILARITY,
        /** Caller supplied distance threshold: cosine distance <= threshold. */
        CUSTOM_COSINE_DISTANCE
    }
}
