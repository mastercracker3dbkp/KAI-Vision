package cl.mc3d.kai.face;

/** V6.32.0 bounded batch planner for crowd/video face embeddings. */
public final class KAIFaceBatchPlanner {
    private KAIFaceBatchPlanner() {}

    public static int choose(int faces, KAIFaceEmbeddingModel model) {
        if (faces <= 0) return 0;
        int configured = Integer.getInteger("kai.face.batch.max", 16);
        int preferred = model == null ? 1 : Math.max(1, model.preferredBatchSize());
        int cap = Math.max(1, Math.min(configured, preferred));
        return Math.min(faces, cap);
    }
}
