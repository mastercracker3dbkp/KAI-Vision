package cl.mc3d.kai.vision;

import java.awt.image.BufferedImage;
import java.util.Objects;

/** 1:1 Vehicle Re-ID primitive. V6.32.0 also reuses the same embedding model on YOLOX detector bboxes. */
public final class KAIVehicleReIdComparator {
    public record Result(float cosineSimilarity,float cosineDistance,int embeddingDimensions,double probeMs,double targetMs,String probeBackend,String targetBackend){}
    private final KAIVehicleReIdModel model;
    public KAIVehicleReIdComparator(KAIVehicleReIdModel model){this.model=Objects.requireNonNull(model);}
    public Result compare(BufferedImage probe,BufferedImage target){
        long p0=System.nanoTime();var p=model.embed(probe);double pms=(System.nanoTime()-p0)/1e6;
        long t0=System.nanoTime();var t=model.embed(target);double tms=(System.nanoTime()-t0)/1e6;
        float sim=KAIVehicleReIdModel.cosine(p.vector(),t.vector());return new Result(sim,1f-sim,p.vector().length,pms,tms,p.backend(),t.backend());
    }
}
