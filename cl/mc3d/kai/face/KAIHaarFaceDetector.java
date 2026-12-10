package cl.mc3d.kai.face;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.util.*;

/** Pure-Java Viola-Jones / OpenCV HAAR frontal-face detector. No OpenCV runtime. */
public final class KAIHaarFaceDetector implements KAIFaceDetector {
    public record Detection(int x,int y,int width,int height,int neighbors,double score) {
        public double centerX(){return x+width*0.5;} public double centerY(){return y+height*0.5;}
    }
    private final KAIHaarCascade cascade;
    private final double scaleFactor;
    private final int minNeighbors;
    private final int minSize;
    private final int scanStep;
    private final int fastMaxDimension;

    public KAIHaarFaceDetector(KAIHaarCascade cascade){this(cascade,1.1,10,20);}
    public KAIHaarFaceDetector(KAIHaarCascade cascade,double scaleFactor,int minNeighbors,int minSize){
        this(cascade, scaleFactor, minNeighbors, minSize,
                Math.max(1, Integer.getInteger("kai.face.haar.step", 2)),
                Math.max(320, Integer.getInteger("kai.face.haar.fast.maxDimension", 1280)));
    }
    public KAIHaarFaceDetector(KAIHaarCascade cascade,double scaleFactor,int minNeighbors,int minSize,int scanStep,int fastMaxDimension){
        this.cascade=Objects.requireNonNull(cascade); if(scaleFactor<=1.0)throw new IllegalArgumentException("scaleFactor must be > 1");
        this.scaleFactor=scaleFactor;this.minNeighbors=Math.max(0,minNeighbors);this.minSize=Math.max(1,minSize);
        this.scanStep=Math.max(1,scanStep);this.fastMaxDimension=Math.max(320,fastMaxDimension);
    }


    @Override
    public DetectionBatch detectFaces(BufferedImage image) {
        Objects.requireNonNull(image, "image");
        long t = System.nanoTime();

        // V6.32.0: pure-Java Haar is accurate enough as a fallback but scanning a
        // multi-megapixel photo at step=2 is unnecessarily expensive.  Run a bounded
        // resolution first pass and project boxes back to the original image.  If the
        // bounded pass finds nothing, retry the original image so the optimization is
        // fail-open for small faces.
        boolean fastEnabled = Boolean.parseBoolean(System.getProperty("kai.face.haar.fast.enabled", "true"));
        int maxDimension = fastMaxDimension;
        boolean retryOriginal = Boolean.parseBoolean(System.getProperty("kai.face.haar.fast.retryOriginalOnEmpty", "true"));
        int sourceMax = Math.max(image.getWidth(), image.getHeight());
        double resizeScale = fastEnabled && sourceMax > maxDimension ? (double) maxDimension / sourceMax : 1.0;
        boolean scaledPass = resizeScale < 0.999999;
        boolean originalRetry = false;

        List<Detection> legacy;
        if (scaledPass) {
            BufferedImage scaled = resize(image, resizeScale);
            List<Detection> small = detect(scaled);
            if (small.isEmpty() && retryOriginal) {
                legacy = detect(image);
                originalRetry = true;
            } else {
                legacy = project(small, 1.0 / resizeScale, image.getWidth(), image.getHeight());
            }
        } else {
            legacy = detect(image);
        }

        List<KAIFaceDetection> converted = new ArrayList<>(legacy.size());
        for (Detection d : legacy) converted.add(KAIFaceDetection.fromHaar(d));
        double nmsIou = Double.parseDouble(System.getProperty("kai.face.detector.nmsIou", "0.65"));
        KAIFaceDetectionPolicy.SuppressionResult nms =
                KAIFaceDetectionPolicy.suppressDuplicates(converted, nmsIou);
        double ms = (System.nanoTime() - t) / 1e6;
        return new DetectionBatch(nms.detections(), backendId(), image.getWidth(), image.getHeight(), ms,
                nms.suppressed(), String.format(Locale.ROOT,
                        "scaleFactor=%.4f,minNeighbors=%d,minSize=%d,step=%d,nmsIou=%.3f,fast=%s,maxDimension=%d,resizeScale=%.5f,originalRetry=%s",
                        scaleFactor, minNeighbors, minSize, scanStep, nmsIou, fastEnabled, maxDimension, resizeScale, originalRetry));
    }

    private static BufferedImage resize(BufferedImage src, double scale) {
        int w = Math.max(1, (int)Math.round(src.getWidth() * scale));
        int h = Math.max(1, (int)Math.round(src.getHeight() * scale));
        BufferedImage out = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = out.createGraphics();
        try {
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_SPEED);
            g.drawImage(src, 0, 0, w, h, null);
        } finally {
            g.dispose();
        }
        return out;
    }

    private static List<Detection> project(List<Detection> detections, double invScale, int sourceW, int sourceH) {
        if (detections.isEmpty()) return List.of();
        List<Detection> out = new ArrayList<>(detections.size());
        for (Detection d : detections) {
            int x = Math.max(0, Math.min(sourceW - 1, (int)Math.round(d.x() * invScale)));
            int y = Math.max(0, Math.min(sourceH - 1, (int)Math.round(d.y() * invScale)));
            int w = Math.max(1, (int)Math.round(d.width() * invScale));
            int h = Math.max(1, (int)Math.round(d.height() * invScale));
            if (x + w > sourceW) w = Math.max(1, sourceW - x);
            if (y + h > sourceH) h = Math.max(1, sourceH - y);
            out.add(new Detection(x, y, w, h, d.neighbors(), d.score()));
        }
        return out;
    }

    @Override
    public String backendId() { return "HAAR_JAVA"; }

    public List<Detection> detect(BufferedImage image){
        int w=image.getWidth(),h=image.getHeight(); if(w<minSize||h<minSize)return List.of();
        Integral ii=Integral.of(image); List<Detection> raw=new ArrayList<>();
        double scale=Math.max((double)minSize/cascade.width(),(double)minSize/cascade.height());
        for(;cascade.width()*scale<=w && cascade.height()*scale<=h;scale*=scaleFactor){
            int ww=Math.max(1,(int)Math.round(cascade.width()*scale)),hh=Math.max(1,(int)Math.round(cascade.height()*scale));
            int step=scanStep;
            for(int y=0;y+hh<=h;y+=step) for(int x=0;x+ww<=w;x+=step){
                double variance=ii.stddev(x,y,ww,hh); if(variance<1e-9)variance=1.0;
                double score=evaluate(ii,x,y,scale,variance); if(!Double.isNaN(score)) raw.add(new Detection(x,y,ww,hh,1,score));
            }
        }
        return group(raw,minNeighbors,0.2);
    }

    private double evaluate(Integral ii,int ox,int oy,double scale,double stddev){
        double margin=Double.POSITIVE_INFINITY;
        for(int si=0;si<cascade.stageCount();si++){
            KAIHaarCascade.Stage st=cascade.stage(si); double sum=0;
            for(KAIHaarCascade.Weak wk:st.weak()){
                KAIHaarCascade.Feature f=cascade.feature(wk.featureIndex()); double feature=0;
                for(KAIHaarCascade.Rect r:f.rects()){
                    int x=ox+(int)Math.round(r.x()*scale),y=oy+(int)Math.round(r.y()*scale);
                    int rw=Math.max(1,(int)Math.round(r.w()*scale)),rh=Math.max(1,(int)Math.round(r.h()*scale));
                    if(x+rw>ii.w)x=ii.w-rw;if(y+rh>ii.h)y=ii.h-rh;
                    feature += ii.sum(x,y,rw,rh)*r.weight();
                }
                // OpenCV normalizes Haar feature sums by window area and compares to threshold * stddev.
                double invArea=1.0/Math.max(1.0,(cascade.width()*scale)*(cascade.height()*scale));
                feature*=invArea;
                sum += feature < wk.threshold()*stddev ? wk.leftValue() : wk.rightValue();
            }
            double d=sum-st.threshold(); if(d<0)return Double.NaN; margin=Math.min(margin,d);
        }
        return margin;
    }

    static List<Detection> group(List<Detection> raw,int minNeighbors,double eps){
        if(raw.isEmpty())return List.of(); boolean[] used=new boolean[raw.size()]; List<Detection> out=new ArrayList<>();
        for(int i=0;i<raw.size();i++) if(!used[i]){
            ArrayDeque<Integer> q=new ArrayDeque<>(); q.add(i);used[i]=true; long sx=0,sy=0,sw=0,sh=0;double ss=0;int n=0;
            while(!q.isEmpty()){
                int a=q.removeFirst(); Detection da=raw.get(a);sx+=da.x();sy+=da.y();sw+=da.width();sh+=da.height();ss+=da.score();n++;
                for(int j=0;j<raw.size();j++) if(!used[j]&&similar(da,raw.get(j),eps)){used[j]=true;q.addLast(j);}
            }
            if(n>=Math.max(1,minNeighbors)) out.add(new Detection((int)Math.round((double)sx/n),(int)Math.round((double)sy/n),(int)Math.round((double)sw/n),(int)Math.round((double)sh/n),n,ss/n));
        }
        out.sort((a,b)->{int c=Integer.compare(b.neighbors(),a.neighbors());return c!=0?c:Double.compare(b.score(),a.score());});
        return out;
    }
    private static boolean similar(Detection a,Detection b,double eps){
        double delta=eps*(Math.min(a.width(),b.width())+Math.min(a.height(),b.height()))*0.5;
        return Math.abs(a.x()-b.x())<=delta&&Math.abs(a.y()-b.y())<=delta&&Math.abs((a.x()+a.width())-(b.x()+b.width()))<=delta&&Math.abs((a.y()+a.height())-(b.y()+b.height()))<=delta;
    }

    private static final class Integral{
        final int w,h,stride;final double[] sum,sq;
        Integral(int w,int h,double[] sum,double[] sq){this.w=w;this.h=h;this.stride=w+1;this.sum=sum;this.sq=sq;}
        static Integral of(BufferedImage img){int w=img.getWidth(),h=img.getHeight(),s=w+1;double[] a=new double[(w+1)*(h+1)],q=new double[a.length];
            for(int y=1;y<=h;y++){double rs=0,rq=0;for(int x=1;x<=w;x++){int rgb=img.getRGB(x-1,y-1);int r=(rgb>>>16)&255,g=(rgb>>>8)&255,b=rgb&255;double v=(77*r+150*g+29*b)/256.0;rs+=v;rq+=v*v;int k=y*s+x;a[k]=a[k-s]+rs;q[k]=q[k-s]+rq;}}return new Integral(w,h,a,q);}
        double sum(int x,int y,int ww,int hh){int x2=x+ww,y2=y+hh;return sum[y2*stride+x2]-sum[y*stride+x2]-sum[y2*stride+x]+sum[y*stride+x];}
        double sq(int x,int y,int ww,int hh){int x2=x+ww,y2=y+hh;return sq[y2*stride+x2]-sq[y*stride+x2]-sq[y2*stride+x]+sq[y*stride+x];}
        double stddev(int x,int y,int ww,int hh){double n=(double)ww*hh,m=sum(x,y,ww,hh)/n,v=sq(x,y,ww,hh)/n-m*m;return Math.sqrt(Math.max(v,1.0));}
    }
}
