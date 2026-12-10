package cl.mc3d.kai.vision.learning;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Additive compatibility layer: preserve every already-filtered known YOLOX
 * detection while appending unclassified general-image candidate regions.
 * Unknown class is -1 ONLY in this read-only result, never a YOLOX class ID,
 * Marqo identity or KAIVisualLearningRepository.RegionProposal entry.
 */
public final class KAIVisualLearningGeneralRegionFusion {
    public enum Origin { YOLOX_KNOWN, GENERAL_UNCLASSIFIED }
    public record KnownRegion(int classId, double confidence,int x,int y,int width,int height) {
        public KnownRegion {
            if (classId<0 || !Double.isFinite(confidence) || confidence<0 || confidence>1 ||
                    x<0 || y<0 || width<1 || height<1)
                throw new IllegalArgumentException("GENERAL_FUSION_INVALID_KNOWN_DETECTION");
        }
    }
    public record Region(int classId, double evidence,int x,int y,int width,int height,
                         Origin origin) {
        public Region {
            if (classId < -1 || !Double.isFinite(evidence) || evidence<0 || evidence>1 ||
                    x<0 || y<0 || width<1 || height<1 || origin==null ||
                    (origin==Origin.GENERAL_UNCLASSIFIED && classId!=-1) ||
                    (origin==Origin.YOLOX_KNOWN && classId<0))
                throw new IllegalArgumentException("GENERAL_FUSION_INVALID_REGION");
        }
        public boolean identifiedByMarqo(){return false;}
        public String sku(){return "";}
    }
    private KAIVisualLearningGeneralRegionFusion() {}

    /** Known detections remain in input order. No weights, annotations or SKUs are modified. */
    public static List<Region> combine(List<KnownRegion> known,
            List<KAIVisualLearningGeneralRegionProposer.Candidate> general,
            int imageWidth,int imageHeight,int maxTotal,double exclusionOverlap) {
        Objects.requireNonNull(known,"known"); Objects.requireNonNull(general,"general");
        if (imageWidth<1 || imageHeight<1 || maxTotal<1 || maxTotal>1024 ||
                !Double.isFinite(exclusionOverlap) || exclusionOverlap<=0 || exclusionOverlap>=1)
            throw new IllegalArgumentException("GENERAL_FUSION_INVALID_POLICY");
        if (known.size()>maxTotal)
            throw new IllegalArgumentException("GENERAL_FUSION_TOO_MANY_KNOWN_REGIONS");
        var output=new ArrayList<Region>();
        for (KnownRegion r:known) {
            Objects.requireNonNull(r,"known region");
            validateBounds(r.x(),r.y(),r.width(),r.height(),imageWidth,imageHeight);
            output.add(new Region(r.classId(),r.confidence(),r.x(),r.y(),r.width(),r.height(),Origin.YOLOX_KNOWN));
        }
        for (var r:general) {
            Objects.requireNonNull(r,"general region");
            validateBounds(r.x(),r.y(),r.width(),r.height(),imageWidth,imageHeight);
            if (output.size()>=maxTotal)break;
            Region next=new Region(-1,r.evidence(),r.x(),r.y(),r.width(),r.height(),Origin.GENERAL_UNCLASSIFIED);
            boolean duplicate=false;
            for (Region prior:output) {
                long x=Math.max(next.x(),prior.x()),y=Math.max(next.y(),prior.y());
                long right=Math.min((long)next.x()+next.width(),(long)prior.x()+prior.width());
                long bottom=Math.min((long)next.y()+next.height(),(long)prior.y()+prior.height());
                long intersection=Math.max(0,right-x)*Math.max(0,bottom-y);
                long a=(long)next.width()*next.height(), b=(long)prior.width()*prior.height();
                double iou=(double)intersection/(a+b-intersection);
                // A generic box largely covering or contained within an existing
                // YOLOX detection is not a separate novel object hypothesis.
                double containment=(double)intersection/Math.min(a,b);
                if (iou>=exclusionOverlap || (prior.origin()==Origin.YOLOX_KNOWN && containment>=.9)) {
                    duplicate=true;break;
                }
            }
            if(!duplicate)output.add(next);
        }
        return List.copyOf(output);
    }
    private static void validateBounds(int x,int y,int w,int h,int imageWidth,int imageHeight){
        if ((long)x+w>imageWidth || (long)y+h>imageHeight)
            throw new IllegalArgumentException("GENERAL_FUSION_REGION_OUTSIDE_IMAGE");
    }
}
