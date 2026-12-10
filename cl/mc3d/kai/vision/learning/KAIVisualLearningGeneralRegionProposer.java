package cl.mc3d.kai.vision.learning;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;

/**
 * General-purpose, CPU/Java-only region hypotheses for visual learning.
 *
 * Unlike a YOLOX object detection, a region hypothesis is NOT evidence that an
 * object is present, and never carries a class, Marqo SKU, make or model.
 * There is no dependence on known YOLOX classes, OpenCV, JNI, CSF or Python.
 *
 * Iteration 4/18: background-contrast components plus multiscale appearance
 * windows. This is a proposal generator, not a pretrained open-world detector;
 * cluttered backgrounds may produce false positives and missed objects.
 */
public final class KAIVisualLearningGeneralRegionProposer {
    public enum Source { BORDER_CONTRAST, APPEARANCE_WINDOW }

    public record Policy(int minSidePixels, int maxProposals, int maxAnalysisDimension,
                         long maxInputPixels, int minBackgroundDifference,
                         double minWindowEvidence, double suppressionIou,
                         int maxAppearanceWindows) {
        public Policy {
            if (minSidePixels < 2 || minSidePixels > 2048 || maxProposals < 1 || maxProposals > 256 ||
                    maxAnalysisDimension < 64 || maxAnalysisDimension > 1024 ||
                    maxInputPixels < 1 || maxInputPixels > 64_000_000L ||
                    minBackgroundDifference < 10 || minBackgroundDifference > 200 ||
                    !Double.isFinite(minWindowEvidence) || minWindowEvidence <= 0 || minWindowEvidence > 1 ||
                    !Double.isFinite(suppressionIou) || suppressionIou <= 0 || suppressionIou >= 1 ||
                    maxAppearanceWindows < 0 || maxAppearanceWindows > 256)
                throw new IllegalArgumentException("GENERAL_REGION_INVALID_POLICY");
        }
        public static Policy defaults() {
            return new Policy(12, 64, 512, 32_000_000L, 40, .14, .55, 32);
        }
    }

    /** Pixel coordinates in the ORIGINAL image. Confidence is heuristic evidence, not a probability. */
    public record Candidate(int x, int y, int width, int height, double evidence, Source source) {
        public Candidate {
            if (x < 0 || y < 0 || width < 1 || height < 1 ||
                    !Double.isFinite(evidence) || evidence < 0 || evidence > 1 || source == null)
                throw new IllegalArgumentException("GENERAL_REGION_INVALID_CANDIDATE");
        }
        public boolean hasCertifiedClass() { return false; }
        public String sku() { return ""; }
    }

    public record Result(long repositoryRevision, String imageId, String imageSha256,
                         int originalWidth, int originalHeight, int analyzedWidth, int analyzedHeight,
                         List<Candidate> candidates, String backend) {
        public Result { candidates = List.copyOf(candidates); }
        public int count() { return candidates.size(); }
    }

    private final Policy policy;
    public KAIVisualLearningGeneralRegionProposer(Policy policy) {
        this.policy = Objects.requireNonNull(policy, "policy");
    }
    public KAIVisualLearningGeneralRegionProposer() { this(Policy.defaults()); }

    /**
     * Read-only evaluation of a learning sample; no revisions are created.
     * Validation/test/approved images are intentionally excluded from the
     * annotation proposal workflow, to avoid leaking holdouts to training.
     */
    public Result scan(KAIVisualLearningRepository repository, String imageId) throws IOException {
        Objects.requireNonNull(repository, "repository");
        Objects.requireNonNull(imageId, "imageId");
        var snapshot = repository.current();
        var sample = snapshot.samples().stream().filter(s -> s.id().equals(imageId)).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("GENERAL_REGION_IMAGE_NOT_FOUND"));
        if (sample.review() == KAIVisualLearningRepository.Review.APPROVED ||
                sample.split() == KAIVisualLearningRepository.Split.VALIDATION ||
                sample.split() == KAIVisualLearningRepository.Split.TEST)
            throw new IllegalStateException("GENERAL_REGION_HOLDOUT_OR_APPROVED");
        checkDimensions(sample.width(), sample.height());
        repository.verifyAssets(snapshot);
        Path path = repository.assetPath(sample);
        BufferedImage frame = ImageIO.read(path.toFile());
        if (frame == null || frame.getWidth() != sample.width() || frame.getHeight() != sample.height())
            throw new IOException("GENERAL_REGION_INVALID_IMAGE_BYTES");
        List<Candidate> candidates = propose(frame);
        // Fail closed if a concurrent importer or editor changed the dataset.
        if (repository.current().revision() != snapshot.revision())
            throw new IOException("GENERAL_REGION_REPOSITORY_CHANGED");
        repository.verifyAssets(snapshot);
        return new Result(snapshot.revision(), imageId, sample.sha256(), frame.getWidth(),
                frame.getHeight(), sampledWidth(frame.getWidth(), samplingStep(frame.getWidth(), frame.getHeight())),
                sampledWidth(frame.getHeight(), samplingStep(frame.getWidth(), frame.getHeight())),
                candidates, "PURE_JAVA_GENERAL_REGION_V1");
    }

    /** Raw image mode for later combination with the existing YOLOX detector. */
    public List<Candidate> propose(BufferedImage frame) {
        Objects.requireNonNull(frame, "frame");
        int width = frame.getWidth(), height = frame.getHeight();
        checkDimensions(width,height);
        int step = samplingStep(width,height);
        int w = sampledWidth(width,step), h = sampledWidth(height,step);
        int[] pixels = new int[w*h];
        for (int y=0;y<h;y++) for (int x=0;x<w;x++)
            pixels[y*w+x] = frame.getRGB(Math.min(width-1,x*step),Math.min(height-1,y*step)) & 0xffffff;
        var output = new ArrayList<Candidate>();
        appendBorderContrast(pixels,w,h,step,width,height,output);
        appendAppearanceWindows(pixels,w,h,step,width,height,output);
        output.sort(Comparator.comparingDouble(Candidate::evidence).reversed()
                .thenComparing(Candidate::source).thenComparingInt(Candidate::y)
                .thenComparingInt(Candidate::x).thenComparingInt(Candidate::width));
        var selected = new ArrayList<Candidate>();
        for (Candidate item : output) {
            boolean suppressed = false;
            for (Candidate kept : selected) if (iou(item,kept) >= policy.suppressionIou()) {
                suppressed = true; break;
            }
            if (!suppressed) selected.add(item);
            if (selected.size() >= policy.maxProposals()) break;
        }
        return List.copyOf(selected);
    }

    private void appendBorderContrast(int[] pixels, int w, int h, int step,
                                       int fullW, int fullH, List<Candidate> output) {
        int[] rr = new int[2*(w+h)], gg=new int[rr.length], bb=new int[rr.length];
        int n=0;
        for (int x=0;x<w;x++) {
            int a=pixels[x], b=pixels[(h-1)*w+x];
            rr[n]=(a>>16)&255;gg[n]=(a>>8)&255;bb[n++]=a&255;
            rr[n]=(b>>16)&255;gg[n]=(b>>8)&255;bb[n++]=b&255;
        }
        for (int y=0;y<h;y++) {
            int a=pixels[y*w], b=pixels[y*w+w-1];
            rr[n]=(a>>16)&255;gg[n]=(a>>8)&255;bb[n++]=a&255;
            rr[n]=(b>>16)&255;gg[n]=(b>>8)&255;bb[n++]=b&255;
        }
        Arrays.sort(rr,0,n); Arrays.sort(gg,0,n); Arrays.sort(bb,0,n);
        int r=rr[n/2],g=gg[n/2],b=bb[n/2];
        int[] deviations = new int[n];
        int k=0;
        for(int x=0;x<w;x++) { deviations[k++]=difference(pixels[x],r,g,b);
                              deviations[k++]=difference(pixels[(h-1)*w+x],r,g,b); }
        for(int y=0;y<h;y++) { deviations[k++]=difference(pixels[y*w],r,g,b);
                              deviations[k++]=difference(pixels[y*w+w-1],r,g,b); }
        Arrays.sort(deviations);
        // A varied border has no reliable dominant background. Do not pretend it does.
        if (deviations[n/2] > 28) return;
        int threshold = Math.min(220, Math.max(policy.minBackgroundDifference(), deviations[n/2]*3+16));
        boolean[] foreground = new boolean[w*h], visited = new boolean[w*h];
        for(int i=0;i<pixels.length;i++) foreground[i]=difference(pixels[i],r,g,b)>threshold;
        int[] queue = new int[w*h];
        for (int i=0;i<pixels.length;i++) {
            if (!foreground[i] || visited[i]) continue;
            int head=0, tail=1; queue[0]=i; visited[i]=true;
            int minX=i%w,maxX=minX,minY=i/w,maxY=minY;
            long contrastSum=0;
            while (head<tail) {
                int p=queue[head++],x=p%w,y=p/w;
                minX=Math.min(x,minX);maxX=Math.max(x,maxX);
                minY=Math.min(y,minY);maxY=Math.max(y,maxY);
                contrastSum+=difference(pixels[p],r,g,b);
                if (x>0 && foreground[p-1] && !visited[p-1]) {visited[p-1]=true;queue[tail++]=p-1;}
                if (x+1<w && foreground[p+1] && !visited[p+1]) {visited[p+1]=true;queue[tail++]=p+1;}
                if (y>0 && foreground[p-w] && !visited[p-w]) {visited[p-w]=true;queue[tail++]=p-w;}
                if (y+1<h && foreground[p+w] && !visited[p+w]) {visited[p+w]=true;queue[tail++]=p+w;}
            }
            int bw=maxX-minX+1, bh=maxY-minY+1;
            int x=minX*step,y=minY*step;
            int realW=Math.min(fullW-x,bw*step), realH=Math.min(fullH-y,bh*step);
            if (realW<policy.minSidePixels() || realH<policy.minSidePixels() || tail<4 ||
                    (long)realW*realH > (long)fullW*fullH*9/10) continue;
            double fill = (double)tail/(bw*bh);
            if (fill<.08) continue;
            double contrast=(double)contrastSum/tail/255;
            double evidence = clamp(.35 + .45*contrast + .18*Math.min(1,fill));
            output.add(new Candidate(x,y,realW,realH,evidence,Source.BORDER_CONTRAST));
        }
    }

    private void appendAppearanceWindows(int[] p, int w, int h, int step,
                                          int fullW,int fullH,List<Candidate> output) {
        if(policy.maxAppearanceWindows()==0) return;
        // Integral image of a local color-gradient magnitude. No external runtime.
        long[] integral = new long[(w+1)*(h+1)];
        for (int y=0;y<h;y++) {
            long row=0;
            for(int x=0;x<w;x++) {
                int v=p[y*w+x];
                int dx=x+1<w ? colorDistance(v,p[y*w+x+1]) : 0;
                int dy=y+1<h ? colorDistance(v,p[(y+1)*w+x]) : 0;
                row+=Math.max(dx,dy);
                integral[(y+1)*(w+1)+x+1]=integral[y*(w+1)+x+1]+row;
            }
        }
        var windows = new ArrayList<Candidate>();
        for (int grid : new int[]{2,3,4,6}) {
            int bw=Math.max(2,w/grid), bh=Math.max(2,h/grid);
            int strideX=Math.max(1,bw/2), strideY=Math.max(1,bh/2);
            for (int y=0;y+bh<=h;y+=strideY) for (int x=0;x+bw<=w;x+=strideX) {
                int rx=x*step,ry=y*step;
                int rw=Math.min(fullW-rx,bw*step),rh=Math.min(fullH-ry,bh*step);
                if(rw<policy.minSidePixels() || rh<policy.minSidePixels())continue;
                long gradient=integral[(y+bh)*(w+1)+x+bw]-integral[y*(w+1)+x+bw]
                        -integral[(y+bh)*(w+1)+x]+integral[y*(w+1)+x];
                double mean=(double)gradient/(bw*bh);
                // Mean color discontinuity is only a weak objectness cue.
                double strength=clamp((mean-8)/72.0);
                if(strength>=policy.minWindowEvidence())
                    windows.add(new Candidate(rx,ry,rw,rh,Math.min(.69,.18+.51*strength),
                            Source.APPEARANCE_WINDOW));
            }
        }
        windows.sort(Comparator.comparingDouble(Candidate::evidence).reversed()
                .thenComparingInt(Candidate::y).thenComparingInt(Candidate::x));
        for (int i=0;i<Math.min(policy.maxAppearanceWindows(),windows.size());i++)
            output.add(windows.get(i));
    }

    private void checkDimensions(int width,int height) {
        if (width<1||height<1||(long)width*height>policy.maxInputPixels())
            throw new IllegalArgumentException("GENERAL_REGION_IMAGE_PIXEL_LIMIT");
    }
    private int samplingStep(int w,int h){return Math.max(1,(Math.max(w,h)+policy.maxAnalysisDimension()-1)/policy.maxAnalysisDimension());}
    private static int sampledWidth(int n,int step){return (n+step-1)/step;}
    private static int difference(int rgb,int r,int g,int b){
        return Math.max(Math.max(Math.abs(((rgb>>16)&255)-r),Math.abs(((rgb>>8)&255)-g)),Math.abs((rgb&255)-b));
    }
    private static int colorDistance(int a,int b){
        return Math.max(Math.max(Math.abs(((a>>16)&255)-((b>>16)&255)),
                                 Math.abs(((a>>8)&255)-((b>>8)&255))),
                        Math.abs((a&255)-(b&255)));
    }
    private static double clamp(double value){return Math.max(0,Math.min(1,value));}
    private static double iou(Candidate a,Candidate b){
        long left=Math.max(a.x(),b.x()), top=Math.max(a.y(),b.y());
        long right=Math.min((long)a.x()+a.width(),(long)b.x()+b.width());
        long bottom=Math.min((long)a.y()+a.height(),(long)b.y()+b.height());
        long intersection=Math.max(0,right-left)*Math.max(0,bottom-top);
        long union=(long)a.width()*a.height()+(long)b.width()*b.height()-intersection;
        return union==0?0:(double)intersection/union;
    }
}
