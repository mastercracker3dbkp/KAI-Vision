package cl.mc3d.kai.vision.marqo;

import java.nio.file.Path;
import java.io.IOException;

/** Offline model-file compatibility probe for server administrators (no inference). */
public final class KAIMarqoVisionPreflight {
    private KAIMarqoVisionPreflight() { }
    public static void main(String[] args) throws Exception {
        if(args.length!=1) throw new IllegalArgumentException(
            "Usage: KAIMarqoVisionPreflight <directory-with-original-Marqo-weights>");
        try (KAIMarqoModelWeights weights=KAIMarqoModelWeights.open(Path.of(args[0]))) {
            KAIMarqoVisionEncoder.inspect(weights);
            System.out.println("[KAI-MARQO-VISUAL-PREFLIGHT] result=LAYOUT_ACCEPTED"
                + " model="+weights.profile().modelId()
                + " source="+weights.sourceFormat()
                + " tensorCount="+weights.tensorCount()
                + " imageSize="+weights.profile().imageSize()
                + " embedding="+weights.profile().embeddingDimensions()
                + " certified=false status=CPU_PARITY_PENDING_AND_CUDA_PENDING"
                + " csfPublished=false");
        }catch(IOException x){
            System.err.println("[KAI-MARQO-VISUAL-PREFLIGHT] result=REJECTED reason="+x.getMessage());
            throw x;
        }
    }
}
