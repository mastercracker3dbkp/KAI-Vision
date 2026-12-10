package cl.mc3d.kai.face;

import java.util.ArrayList;
import java.util.List;

/** Runtime contract for SFace-compatible or other compact face embedding models. */
@FunctionalInterface
public interface KAIFaceEmbeddingModel {
    /** Input is normally 1x3x112x112 for SFace. Return the raw model embedding. */
    float[] embed(KAIFaceTensor alignedFace);

    /**
     * V6.32.0 multi-face contract. Implementations may override this with a native
     * Nx3x112x112 path. The default preserves compatibility and executes the batch
     * as bounded individual embeddings.
     */
    default List<float[]> embedBatch(List<KAIFaceTensor> alignedFaces) {
        if (alignedFaces == null) throw new IllegalArgumentException("alignedFaces required");
        List<float[]> out = new ArrayList<>(alignedFaces.size());
        for (KAIFaceTensor face : alignedFaces) out.add(embed(face));
        return out;
    }

    /** Maximum preferred batch size. 1 means scalar-only backend. */
    default int preferredBatchSize() { return 1; }

    /** Human-readable batch route used in telemetry. */
    default String batchBackend() { return preferredBatchSize() > 1 ? "NATIVE_BATCH" : "SCALAR_FALLBACK"; }
}
