package cl.mc3d.kai.vision.learning;

import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;

/**
 * Iteration 6/18: bounded, read-only geometric evidence filter for general
 * region hypotheses. An optional stage before Marqo candidate retrieval.
 *
 * A visually distinctive region is NOT a recognized object. This is a CPU
 * heuristic, not a trained open-world object detector. The pre-existing YOLOX
 * detections are never rescored, relabeled or omitted, and no SKU is assigned.
 */
public final class KAIVisualLearningGeneralRegionSelector {
    public record Policy(int minimumSidePixels, int maxInputRegions, int maxUnknown,
                         int maxTotal, long maxFramePixels, double minimumEvidence,
                         double minimumColorSeparation, double minimumTextureLift,
                         double maximumFrameCoverage, double duplicateIou) {
        public Policy {
            if (minimumSidePixels < 2 || minimumSidePixels > 1024 ||
                    maxInputRegions < 1 || maxInputRegions > 256 ||
                    maxUnknown < 1 || maxUnknown > 256 ||
                    maxTotal < 1 || maxTotal > 1024 ||
                    maxUnknown > maxTotal || maxFramePixels < 1 || maxFramePixels > 64_000_000L ||
                    !unit(minimumEvidence) || !unit(minimumColorSeparation) ||
                    !unit(minimumTextureLift) || !unit(maximumFrameCoverage) ||
                    maximumFrameCoverage <= 0 || maximumFrameCoverage >= 1 ||
                    !unit(duplicateIou) || duplicateIou <= 0 || duplicateIou >= 1)
                throw new IllegalArgumentException("GENERAL_SELECTOR_INVALID_POLICY");
        }
        public static Policy defaults() {
            return new Policy(12, 256, 24, 64, 32_000_000L,
                    .25, .12, .11, .80, .55);
        }
    }

    public record Report(List<KAIVisualLearningGeneralRegionFusion.Region> regions,
                         int knownPreserved, int inputUnknown, int visuallyRejected,
                         int geometryRejected, int duplicatesOrCapacityRejected,
                         String backend) {
        public Report { regions = List.copyOf(regions); }
        public int unknownAccepted() { return regions.size() - knownPreserved; }
        public boolean identitiesCertified() { return false; }
    }

    private record Scored(KAIVisualLearningGeneralRegionProposer.Candidate candidate,
                          double rank) { }
    private record Metrics(double colorSeparation, double textureLift) { }
    private final Policy policy;

    public KAIVisualLearningGeneralRegionSelector() { this(Policy.defaults()); }
    public KAIVisualLearningGeneralRegionSelector(Policy policy) {
        this.policy = Objects.requireNonNull(policy, "policy");
    }

    /** Full scan of a live frame; does not affect repositories, indices, model weights, or cameras. */
    public Report proposeAndSelect(BufferedImage frame,
            List<KAIVisualLearningGeneralRegionFusion.KnownRegion> known,
            KAIVisualLearningGeneralRegionProposer proposer) {
        Objects.requireNonNull(proposer, "proposer");
        return select(frame, known, proposer.propose(frame));
    }

    /**
     * Known YOLOX boxes are preserved in their original order and with exact
     * class ID/confidence; unknown hypotheses are accepted only when visually
     * distinct from their surrounding neighborhood or have excess texture.
     */
    public Report select(BufferedImage frame,
            List<KAIVisualLearningGeneralRegionFusion.KnownRegion> known,
            List<KAIVisualLearningGeneralRegionProposer.Candidate> proposals) {
        Objects.requireNonNull(frame,"frame");
        Objects.requireNonNull(known,"known");
        Objects.requireNonNull(proposals,"proposals");
        int width = frame.getWidth(), height = frame.getHeight();
        if (width < 1 || height < 1 || (long)width * height > policy.maxFramePixels())
            throw new IllegalArgumentException("GENERAL_SELECTOR_FRAME_LIMIT");
        if (proposals.size() > policy.maxInputRegions() || known.size() > policy.maxTotal())
            throw new IllegalArgumentException("GENERAL_SELECTOR_REGION_LIMIT");
        // Validate known boxes before doing expensive image work; preserve every one.
        KAIVisualLearningGeneralRegionFusion.combine(known,List.of(),width,height,
                policy.maxTotal(),policy.duplicateIou());
        List<Scored> scored = new ArrayList<>();
        int visualRejected=0, geometryRejected=0;
        for (var candidate:proposals) {
            Objects.requireNonNull(candidate,"candidate");
            if ((long)candidate.x()+candidate.width()>width ||
                    (long)candidate.y()+candidate.height()>height)
                throw new IllegalArgumentException("GENERAL_SELECTOR_OUTSIDE_IMAGE");
            if (candidate.width()<policy.minimumSidePixels() ||
                    candidate.height()<policy.minimumSidePixels() ||
                    candidate.evidence()<policy.minimumEvidence() ||
                    (double)candidate.width()*candidate.height() / ((double)width*height)
                            > policy.maximumFrameCoverage()) {
                geometryRejected++; continue;
            }
            Metrics metrics = measure(frame,candidate);
            if (metrics.colorSeparation()<policy.minimumColorSeparation() &&
                    metrics.textureLift()<policy.minimumTextureLift()) {
                visualRejected++;continue;
            }
            // Rank is only a sampling priority, not a class probability.
            double quality=Math.max(metrics.colorSeparation(),metrics.textureLift());
            scored.add(new Scored(candidate,.65*candidate.evidence()+.35*quality));
        }
        scored.sort(Comparator.comparingDouble(Scored::rank).reversed()
                .thenComparingInt(s -> s.candidate().y())
                .thenComparingInt(s -> s.candidate().x())
                .thenComparingInt(s -> s.candidate().width())
                .thenComparingInt(s -> s.candidate().height()));
        List<KAIVisualLearningGeneralRegionProposer.Candidate> ordered = new ArrayList<>();
        for (var item:scored) ordered.add(item.candidate());
        int cap = Math.min(policy.maxTotal(), known.size()+policy.maxUnknown());
        List<KAIVisualLearningGeneralRegionFusion.Region> combined =
                KAIVisualLearningGeneralRegionFusion.combine(known,ordered,width,height,
                        cap,policy.duplicateIou());
        int accepted=combined.size()-known.size();
        return new Report(combined,known.size(),proposals.size(),visualRejected,
                geometryRejected,scored.size()-accepted,"PURE_JAVA_GENERAL_SELECTOR_V1");
    }

    /**
     * Sample at most 16x16 pixels from both the rectangle and an exterior ring.
     * Pixel and edge samples are deterministic and dimension-independent; this
     * never creates a full-frame second buffer or unbounded work per box.
     */
    private static Metrics measure(BufferedImage frame,
            KAIVisualLearningGeneralRegionProposer.Candidate c) {
        int w=frame.getWidth(),h=frame.getHeight();
        int band=Math.max(3,Math.min(24,Math.min(c.width(),c.height())/4));
        int left=Math.max(0,c.x()-band),top=Math.max(0,c.y()-band);
        int right=Math.min(w,c.x()+c.width()+band);
        int bottom=Math.min(h,c.y()+c.height()+band);
        long[] inner = new long[4];
        long[] outer = new long[4];
        int inCount=0,outCount=0;
        double inEdges=0,outEdges=0;
        // The interior and ring are sampled independently so that narrow rings
        // do not disappear on larger objects with a coarse global sampling step.
        for(int iy=0;iy<16;iy++) for(int ix=0;ix<16;ix++) {
            int x=c.x()+(int)((long)(ix*2+1)*c.width()/32);
            int y=c.y()+(int)((long)(iy*2+1)*c.height()/32);
            x=Math.min(w-1,x);y=Math.min(h-1,y);
            int rgb=frame.getRGB(x,y);
            add(inner,rgb);inCount++;
            inEdges+=edge(frame,x,y);
        }
        // Four bands outside the candidate, if present. A region covering the
        // complete frame has no reliable surrounding evidence and is rejected.
        for(int i=0;i<16;i++) {
            int x=c.x()+(int)((long)(i*2+1)*c.width()/32);
            int y=c.y()+(int)((long)(i*2+1)*c.height()/32);
            x=Math.min(w-1,x);y=Math.min(h-1,y);
            if(top<c.y()) {int yy=top+(c.y()-top)/2;add(outer,frame.getRGB(x,yy));outEdges+=edge(frame,x,yy);outCount++;}
            if(bottom>c.y()+c.height()) {int yy=c.y()+c.height()+(bottom-c.y()-c.height())/2;add(outer,frame.getRGB(x,yy));outEdges+=edge(frame,x,yy);outCount++;}
            if(left<c.x()) {int xx=left+(c.x()-left)/2;add(outer,frame.getRGB(xx,y));outEdges+=edge(frame,xx,y);outCount++;}
            if(right>c.x()+c.width()) {int xx=c.x()+c.width()+(right-c.x()-c.width())/2;add(outer,frame.getRGB(xx,y));outEdges+=edge(frame,xx,y);outCount++;}
        }
        if(outCount==0)return new Metrics(0,0);
        double rgbSeparation=(Math.abs((double)inner[0]/inCount-(double)outer[0]/outCount)
                +Math.abs((double)inner[1]/inCount-(double)outer[1]/outCount)
                +Math.abs((double)inner[2]/inCount-(double)outer[2]/outCount))/765.0;
        double textureLift=Math.max(0,inEdges/inCount-outEdges/outCount);
        return new Metrics(clamp(rgbSeparation),clamp(textureLift));
    }
    private static void add(long[] sum,int rgb) {
        sum[0]+=(rgb>>16)&255;sum[1]+=(rgb>>8)&255;sum[2]+=rgb&255;
    }
    private static double edge(BufferedImage image,int x,int y) {
        int rgb=image.getRGB(x,y);
        int right=image.getRGB(Math.min(image.getWidth()-1,x+1),y);
        int below=image.getRGB(x,Math.min(image.getHeight()-1,y+1));
        return Math.max(delta(rgb,right),delta(rgb,below))/255.0;
    }
    private static int delta(int a,int b) {
        return Math.max(Math.max(Math.abs(((a>>16)&255)-((b>>16)&255)),
                Math.abs(((a>>8)&255)-((b>>8)&255))),Math.abs((a&255)-(b&255)));
    }
    private static boolean unit(double value) {return Double.isFinite(value)&&value>=0&&value<=1;}
    private static double clamp(double value) {return Math.max(0,Math.min(1,value));}
}
