package cl.mc3d.kai.vision;

import java.awt.*;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 pure-Java plate geometry/quality normalization.
 *
 * <p>The stage is deliberately independent from identity inference. It only
 * transforms pixels from a detected plate candidate before OCR. The original
 * source bbox/evidence remains unchanged in the caller.</p>
 *
 * <p>Pipeline: robust contrast stretch -> small-angle deskew search ->
 * trapezoid/perspective rectification search -> optional mild deblur/sharpen ->
 * OCR-size upscale. No native dependency is required, so this remains a
 * portable CPU fallback stage when CUDA/ONNX OCR is unavailable.</p>
 */
public final class KAIPlateGeometryNormalizer {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final String BACKEND = "KAI_PLATE_GEOMETRY_JAVA_V1";

    public record Config(boolean enabled,
                         boolean contrastNormalize,
                         boolean perspectiveEnabled,
                         boolean sharpenEnabled,
                         double maxDeskewDegrees,
                         double deskewStepDegrees,
                         double maxSideCompression,
                         double minTransformGain,
                         int targetHeight,
                         int maxTargetWidth,
                         double blurSharpenThreshold) {
        public Config {
            maxDeskewDegrees = clamp(maxDeskewDegrees, 0.0, 25.0);
            deskewStepDegrees = clamp(deskewStepDegrees, 0.25, 5.0);
            maxSideCompression = clamp(maxSideCompression, 0.0, 0.25);
            minTransformGain = clamp(minTransformGain, 1.0, 1.50);
            targetHeight = Math.max(24, Math.min(256, targetHeight));
            maxTargetWidth = Math.max(96, Math.min(2048, maxTargetWidth));
            blurSharpenThreshold = clamp(blurSharpenThreshold, 0.0, 1.0);
        }

        public static Config defaults() {
            return new Config(
                    boolProp("kai.vehicle.anpr.geometry.enabled", true),
                    boolProp("kai.vehicle.anpr.geometry.contrast", true),
                    boolProp("kai.vehicle.anpr.geometry.perspective", true),
                    boolProp("kai.vehicle.anpr.geometry.sharpen", true),
                    doubleProp("kai.vehicle.anpr.geometry.maxDeskewDegrees", 12.0),
                    doubleProp("kai.vehicle.anpr.geometry.deskewStepDegrees", 1.0),
                    doubleProp("kai.vehicle.anpr.geometry.maxSideCompression", 0.16),
                    doubleProp("kai.vehicle.anpr.geometry.minTransformGain", 1.035),
                    intProp("kai.vehicle.anpr.geometry.targetHeight", 64, 24, 256),
                    intProp("kai.vehicle.anpr.geometry.maxTargetWidth", 512, 96, 2048),
                    doubleProp("kai.vehicle.anpr.geometry.blurSharpenThreshold", 0.58));
        }
    }

    public record Result(BufferedImage image,
                         double deskewDegrees,
                         double leftCompression,
                         double rightCompression,
                         boolean perspectiveApplied,
                         boolean contrastApplied,
                         boolean sharpenApplied,
                         double alignmentBefore,
                         double alignmentAfter,
                         double visualQualityBefore,
                         double visualQualityAfter,
                         String backend) {
        public Result {
            Objects.requireNonNull(image, "image");
            backend = backend == null || backend.isBlank() ? BACKEND : backend;
        }

        public String routeTag() {
            return String.format(Locale.ROOT,
                    "GEOM[deskew=%.1f,perspective=%s,L=%.3f,R=%.3f,contrast=%s,sharpen=%s,q=%.3f->%.3f]",
                    deskewDegrees, perspectiveApplied, leftCompression, rightCompression,
                    contrastApplied, sharpenApplied, visualQualityBefore, visualQualityAfter);
        }
    }

    private final Config config;

    public KAIPlateGeometryNormalizer() { this(Config.defaults()); }
    public KAIPlateGeometryNormalizer(Config config) { this.config = Objects.requireNonNull(config, "config"); }
    public Config config() { return config; }
    public String cacheIdentity() { return BACKEND + "|" + config; }

    public Result normalize(BufferedImage source) {
        Objects.requireNonNull(source, "source");
        double qualityBefore = visualQuality(source);
        double alignmentBefore = textAlignmentScore(source);
        if (!config.enabled() || source.getWidth() < 16 || source.getHeight() < 8) {
            return new Result(copy(source), 0.0, 0.0, 0.0, false, false, false,
                    alignmentBefore, alignmentBefore, qualityBefore, qualityBefore, BACKEND + "/DISABLED");
        }

        BufferedImage working = config.contrastNormalize() ? robustContrast(source) : copy(source);
        boolean contrastApplied = config.contrastNormalize();

        // Deskew: choose the angle that maximizes character-stroke projection
        // concentration. Applying the inverse rotation rectifies the plate.
        double baseScore = textAlignmentScore(working);
        double bestScore = baseScore;
        double bestCorrection = 0.0;
        BufferedImage bestImage = working;
        if (config.maxDeskewDegrees() >= config.deskewStepDegrees()) {
            for (double a = -config.maxDeskewDegrees(); a <= config.maxDeskewDegrees() + 1e-9; a += config.deskewStepDegrees()) {
                if (Math.abs(a) < 1e-9) continue;
                BufferedImage candidate = rotate(working, a);
                double score = textAlignmentScore(candidate);
                if (score > bestScore) {
                    bestScore = score;
                    bestCorrection = a;
                    bestImage = candidate;
                }
            }
            if (bestScore < baseScore * config.minTransformGain()) {
                bestScore = baseScore;
                bestCorrection = 0.0;
                bestImage = working;
            }
        }

        // Perspective/keystone correction. A horizontally viewed plate often
        // has one vertical side compressed. Search a small, bounded family of
        // source quadrilaterals and keep it only when OCR proxy quality improves.
        double bestLeft = 0.0, bestRight = 0.0;
        boolean perspective = false;
        if (config.perspectiveEnabled() && config.maxSideCompression() >= 0.03) {
            BufferedImage base = bestImage;
            double perspectiveBase = bestScore;
            double step = Math.max(0.035, config.maxSideCompression() / 4.0);
            List<Double> values = new ArrayList<>();
            values.add(0.0);
            for (double v = step; v <= config.maxSideCompression() + 1e-9; v += step) values.add(v);
            for (double left : values) {
                for (double right : values) {
                    if (left == 0.0 && right == 0.0) continue;
                    // Equal compression is mostly a crop/scale rather than a
                    // perspective correction, so require asymmetric candidates.
                    if (Math.abs(left - right) < step * 0.45) continue;
                    BufferedImage candidate = rectifySideCompression(base, left, right);
                    double score = textAlignmentScore(candidate);
                    if (score > bestScore) {
                        bestScore = score;
                        bestLeft = left;
                        bestRight = right;
                        bestImage = candidate;
                    }
                }
            }
            if (bestScore >= perspectiveBase * config.minTransformGain() && (bestLeft > 0.0 || bestRight > 0.0)) {
                perspective = true;
            } else {
                bestImage = base;
                bestScore = perspectiveBase;
                bestLeft = bestRight = 0.0;
            }
        }

        boolean sharpen = false;
        double q = visualQuality(bestImage);
        if (config.sharpenEnabled() && q < config.blurSharpenThreshold()) {
            BufferedImage s = mildUnsharp(bestImage);
            // Keep sharpening only if it improves the alignment proxy and does
            // not materially degrade general visual quality.
            double ss = textAlignmentScore(s);
            double sq = visualQuality(s);
            if (ss >= bestScore * 0.995 && sq >= q * 0.97) {
                bestImage = s;
                bestScore = Math.max(bestScore, ss);
                sharpen = true;
            }
        }

        bestImage = upscaleForOcr(bestImage, config.targetHeight(), config.maxTargetWidth());
        double qualityAfter = visualQuality(bestImage);
        double alignmentAfter = textAlignmentScore(bestImage);
        return new Result(bestImage, bestCorrection, bestLeft, bestRight, perspective,
                contrastApplied, sharpen, alignmentBefore, alignmentAfter,
                qualityBefore, qualityAfter, BACKEND);
    }

    /** General sharpness/contrast/exposure score used for selecting video frames. */
    public static double visualQuality(BufferedImage image) {
        if (image == null || image.getWidth() < 3 || image.getHeight() < 3) return 0.0;
        int w = image.getWidth(), h = image.getHeight();
        int sx = Math.max(1, w / 160), sy = Math.max(1, h / 100);
        double sum = 0, sum2 = 0, lapSum = 0, lap2 = 0;
        int n = 0;
        for (int y = 1; y < h - 1; y += sy) {
            for (int x = 1; x < w - 1; x += sx) {
                int c = gray(image.getRGB(x,y));
                int lap = 4*c - gray(image.getRGB(x-1,y)) - gray(image.getRGB(x+1,y))
                        - gray(image.getRGB(x,y-1)) - gray(image.getRGB(x,y+1));
                sum += c; sum2 += c*(double)c;
                lapSum += lap; lap2 += lap*(double)lap;
                n++;
            }
        }
        if (n == 0) return 0.0;
        double mean = sum/n;
        double variance = Math.max(0.0, sum2/n - mean*mean);
        double lapMean = lapSum/n;
        double lapVar = Math.max(0.0, lap2/n - lapMean*lapMean);
        double sharp = 1.0 - Math.exp(-lapVar / 950.0);
        double contrast = 1.0 - Math.exp(-variance / 1600.0);
        double exposure = Math.max(0.0, 1.0 - Math.abs(mean - 132.0) / 132.0);
        return clamp(0.56*sharp + 0.29*contrast + 0.15*exposure, 0.0, 1.0);
    }

    static double textAlignmentScore(BufferedImage image) {
        int w=image.getWidth(), h=image.getHeight();
        if (w<5 || h<5) return 0.0;
        int x0=Math.max(1,w/14), x1=Math.min(w-1,w-w/14);
        int y0=Math.max(1,h/9), y1=Math.min(h-1,h-h/9);
        double[] cols=new double[Math.max(1,x1-x0)];
        double total=0.0;
        for(int y=y0;y<y1;y++){
            for(int x=x0;x<x1;x++){
                int gx=Math.abs(gray(image.getRGB(Math.min(w-1,x+1),y))-gray(image.getRGB(Math.max(0,x-1),y)));
                cols[x-x0]+=gx; total+=gx;
            }
        }
        if(total<=1e-6)return 0.0;
        double sq=0.0;
        for(double v:cols)sq+=v*v;
        double concentration=sq/(total*total)*cols.length;
        // Reward useful contrast but keep the score predominantly geometric.
        return concentration*(0.75+0.25*visualQuality(image));
    }

    static BufferedImage rectifySideCompression(BufferedImage src, double left, double right) {
        int w=src.getWidth(), h=src.getHeight();
        left=clamp(left,0.0,0.25); right=clamp(right,0.0,0.25);
        double[][] source={{0,left*(h-1)},{w-1,right*(h-1)},{w-1,(1.0-right)*(h-1)},{0,(1.0-left)*(h-1)}};
        double[][] dest={{0,0},{w-1,0},{w-1,h-1},{0,h-1}};
        double[] H=homography(dest,source); // destination -> source for sampling
        if(H==null)return copy(src);
        BufferedImage out=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            double den=H[6]*x+H[7]*y+1.0;
            if(Math.abs(den)<1e-9){out.setRGB(x,y,0xFFFFFF);continue;}
            double sx=(H[0]*x+H[1]*y+H[2])/den;
            double sy=(H[3]*x+H[4]*y+H[5])/den;
            out.setRGB(x,y,bilinear(src,sx,sy));
        }
        return out;
    }

    private static BufferedImage robustContrast(BufferedImage src) {
        int[] hist=new int[256];
        int w=src.getWidth(),h=src.getHeight();
        int[] vals=new int[w*h];int p=0;
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){int g=gray(src.getRGB(x,y));vals[p++]=g;hist[g]++;}
        int total=vals.length, loCount=(int)Math.round(total*0.02), hiCount=(int)Math.round(total*0.98);
        int acc=0,lo=0,hi=255;
        for(int i=0;i<256;i++){acc+=hist[i];if(acc>=loCount){lo=i;break;}}
        acc=0;for(int i=0;i<256;i++){acc+=hist[i];if(acc>=hiCount){hi=i;break;}}
        if(hi-lo<24){lo=Math.max(0,lo-12);hi=Math.min(255,hi+12);}
        BufferedImage out=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);
        double scale=255.0/Math.max(1,hi-lo);
        p=0;for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int v=(int)Math.round((vals[p++]-lo)*scale);v=Math.max(0,Math.min(255,v));
            out.setRGB(x,y,(v<<16)|(v<<8)|v);
        }
        return out;
    }

    private static BufferedImage rotate(BufferedImage src,double degrees){
        int w=src.getWidth(),h=src.getHeight();
        BufferedImage out=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=out.createGraphics();
        try{
            g.setColor(Color.WHITE);g.fillRect(0,0,w,h);
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            AffineTransform tx=AffineTransform.getRotateInstance(Math.toRadians(degrees),w/2.0,h/2.0);
            g.drawImage(src,tx,null);
        }finally{g.dispose();}
        return out;
    }

    private static BufferedImage mildUnsharp(BufferedImage src){
        int w=src.getWidth(),h=src.getHeight();BufferedImage out=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int c=gray(src.getRGB(x,y));
            if(x==0||y==0||x==w-1||y==h-1){out.setRGB(x,y,(c<<16)|(c<<8)|c);continue;}
            int sum=0;for(int yy=-1;yy<=1;yy++)for(int xx=-1;xx<=1;xx++)sum+=gray(src.getRGB(x+xx,y+yy));
            int blur=sum/9;int v=(int)Math.round(c*1.45-blur*0.45);v=Math.max(0,Math.min(255,v));
            out.setRGB(x,y,(v<<16)|(v<<8)|v);
        }
        return out;
    }

    private static BufferedImage upscaleForOcr(BufferedImage src,int targetH,int maxW){
        if(src.getHeight()>=targetH)return src;
        double scale=targetH/(double)Math.max(1,src.getHeight());
        int w=Math.max(1,Math.min(maxW,(int)Math.round(src.getWidth()*scale)));
        int h=Math.max(1,(int)Math.round(src.getHeight()*scale));
        BufferedImage out=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);Graphics2D g=out.createGraphics();
        try{g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BICUBIC);g.drawImage(src,0,0,w,h,null);}finally{g.dispose();}
        return out;
    }

    private static int bilinear(BufferedImage src,double x,double y){
        int w=src.getWidth(),h=src.getHeight();
        if(x<0||y<0||x>w-1||y>h-1)return 0xFFFFFF;
        int x0=(int)Math.floor(x),y0=(int)Math.floor(y),x1=Math.min(w-1,x0+1),y1=Math.min(h-1,y0+1);
        double fx=x-x0,fy=y-y0;
        int c00=src.getRGB(x0,y0),c10=src.getRGB(x1,y0),c01=src.getRGB(x0,y1),c11=src.getRGB(x1,y1);
        int r=interp((c00>>>16)&255,(c10>>>16)&255,(c01>>>16)&255,(c11>>>16)&255,fx,fy);
        int g=interp((c00>>>8)&255,(c10>>>8)&255,(c01>>>8)&255,(c11>>>8)&255,fx,fy);
        int b=interp(c00&255,c10&255,c01&255,c11&255,fx,fy);
        return (r<<16)|(g<<8)|b;
    }
    private static int interp(int a,int b,int c,int d,double fx,double fy){double v=a*(1-fx)*(1-fy)+b*fx*(1-fy)+c*(1-fx)*fy+d*fx*fy;return Math.max(0,Math.min(255,(int)Math.round(v)));}

    /** Solve an 8-parameter homography mapping p[i] -> q[i]. */
    private static double[] homography(double[][] p,double[][] q){
        double[][] a=new double[8][9];
        for(int i=0;i<4;i++){
            double x=p[i][0],y=p[i][1],u=q[i][0],v=q[i][1];int r=2*i;
            a[r][0]=x;a[r][1]=y;a[r][2]=1;a[r][6]=-u*x;a[r][7]=-u*y;a[r][8]=u;
            a[r+1][3]=x;a[r+1][4]=y;a[r+1][5]=1;a[r+1][6]=-v*x;a[r+1][7]=-v*y;a[r+1][8]=v;
        }
        for(int c=0;c<8;c++){
            int pivot=c;for(int r=c+1;r<8;r++)if(Math.abs(a[r][c])>Math.abs(a[pivot][c]))pivot=r;
            if(Math.abs(a[pivot][c])<1e-10)return null;
            double[] tmp=a[c];a[c]=a[pivot];a[pivot]=tmp;
            double div=a[c][c];for(int j=c;j<=8;j++)a[c][j]/=div;
            for(int r=0;r<8;r++)if(r!=c){double f=a[r][c];if(f==0)continue;for(int j=c;j<=8;j++)a[r][j]-=f*a[c][j];}
        }
        double[] h=new double[8];for(int i=0;i<8;i++)h[i]=a[i][8];return h;
    }

    private static BufferedImage copy(BufferedImage src){BufferedImage out=new BufferedImage(src.getWidth(),src.getHeight(),BufferedImage.TYPE_INT_RGB);Graphics2D g=out.createGraphics();try{g.drawImage(src,0,0,null);}finally{g.dispose();}return out;}
    private static int gray(int rgb){int r=(rgb>>>16)&255,g=(rgb>>>8)&255,b=rgb&255;return (77*r+150*g+29*b)>>>8;}
    private static double clamp(double v,double lo,double hi){return Math.max(lo,Math.min(hi,v));}
    private static boolean boolProp(String k,boolean d){String s=System.getProperty(k);return s==null||s.isBlank()?d:Boolean.parseBoolean(s.trim());}
    private static double doubleProp(String k,double d){try{double v=Double.parseDouble(System.getProperty(k,Double.toString(d)).trim());return Double.isFinite(v)?v:d;}catch(Exception e){return d;}}
    private static int intProp(String k,int d,int lo,int hi){try{return Math.max(lo,Math.min(hi,Integer.parseInt(System.getProperty(k,Integer.toString(d)).trim())));}catch(Exception e){return d;}}
}
