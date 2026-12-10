package cl.mc3d.kai.ocr;

import cl.mc3d.kai.vision.KAIYoloOnnxModel;

import java.awt.Graphics2D;
import java.awt.Polygon;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Properties;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * General-purpose PaddleOCR-compatible ONNX backend for KAI.
 *
 * V6.32.0 executes detector -> optional orientation -> recognizer entirely
 * through KAI's dependency-free ONNX runtime. KAIYoloOnnxModel owns the existing
 * CUDA-first / CPU-fallback numerical gate, therefore this class never selects
 * CPU as the preferred inference route itself.
 *
 * Supported detector contract in this iteration: DB/DB++ style probability map
 * [1,1,H,W], [1,H,W], [H,W] (NHWC single-channel variants are also accepted).
 * Supported recognizer contract: CTC logits/probabilities [1,T,C], [T,C],
 * [1,C,T] or [C,T]. Optional orientation/classification output may be [1,C]
 * or [C].
 */
public final class KAIPaddleOcrBackend implements KAIOcrBackend, AutoCloseable {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final String POLICY = "CUDA_FIRST_CPU_FALLBACK";

    private final KAIOcrConfiguration configuration;
    private final RuntimeSettings settings;
    private final List<String> dictionary;
    private final String dictionarySource;
    private final int dictionaryBaseEntries;
    private final boolean dictionarySpaceAppended;

    private KAIYoloOnnxModel detectorModel;
    private KAIYoloOnnxModel recognizerModel;
    private KAIYoloOnnxModel orientationModel;
    private String openError = "";
    private boolean openAttempted;
    private int modelLoads;
    private final AtomicLong runtimeRuns = new AtomicLong();

    public KAIPaddleOcrBackend(KAIOcrConfiguration configuration) {
        this.configuration = Objects.requireNonNull(configuration, "configuration");
        this.settings = RuntimeSettings.load(configuration);
        DictionaryLoad dl = loadDictionary(configuration, settings);
        this.dictionary = dl.entries();
        this.dictionarySource = dl.source();
        this.dictionaryBaseEntries = dl.baseEntries();
        this.dictionarySpaceAppended = dl.spaceAppended();
    }

    public KAIOcrConfiguration configuration() { return configuration; }
    public RuntimeSettings settings() { return settings; }
    public List<String> dictionary() { return List.copyOf(dictionary); }
    public String dictionarySource() { return dictionarySource; }
    public int dictionaryBaseEntries() { return dictionaryBaseEntries; }
    public boolean dictionarySpaceAppended() { return dictionarySpaceAppended; }
    public int ctcExpectedClasses() { return settings.dictionaryIncludesBlank() ? dictionary.size() : dictionary.size() + 1; }

    @Override public String id() { return "PADDLE_OCR_ONNX"; }

    @Override
    public synchronized Status status() {
        KAIOcrConfiguration.Validation v = configuration.validate();
        if (!v.valid()) return new Status(false, false, v.summary() + " policy=" + POLICY + " build=" + BUILD);
        ensureOpen();
        boolean ready = recognizerModel != null
                && (configuration.detectorModel() == null || detectorModel != null)
                && (configuration.orientationModel() == null || orientationModel != null);
        String detail = v.summary()
                + " detector=" + modelStatus(configuration.detectorModel(), detectorModel)
                + " recognizer=" + modelStatus(configuration.recognizerModel(), recognizerModel)
                + " orientation=" + modelStatus(configuration.orientationModel(), orientationModel)
                + " dictionary=" + dictionary.size() + " dictionaryBase=" + dictionaryBaseEntries
                + " dictionarySource=" + dictionarySource
                + " useSpaceChar=" + settings.useSpaceChar() + " spaceAppended=" + dictionarySpaceAppended
                + " ctcExpectedClasses=" + ctcExpectedClasses()
                + " policy=" + POLICY
                + (openError.isBlank() ? "" : " error=" + openError)
                + " build=" + BUILD;
        return new Status(true, ready, detail);
    }

    @Override
    public KAIOcrResult recognize(BufferedImage image, KAIOcrProfile profile) {
        Objects.requireNonNull(image, "image");
        profile = profile == null ? KAIOcrProfile.GENERAL : profile;
        ensureOpen();
        Status st = status();
        if (!st.runtimeReady()) throw new IllegalStateException("PaddleOCR runtime is not ready: " + st.detail());

        long totalStart = System.nanoTime();
        long runtimeRun = runtimeRuns.incrementAndGet();
        double detectionMs = 0.0, orientationMs = 0.0, recognitionMs = 0.0;
        double detectorPreprocessMs = 0.0, detectorInferenceMs = 0.0, detectorPostprocessMs = 0.0;
        double recognizerPreprocessMs = 0.0, recognizerInferenceMs = 0.0, recognizerDecodeMs = 0.0;
        LinkedHashSet<String> routes = new LinkedHashSet<>();
        routes.add("runtime=PERSISTENT");
        routes.add("run=" + runtimeRun);
        routes.add("modelLoads=" + modelLoads);

        List<TextBox> boxes;
        if (detectorModel != null) {
            long t = System.nanoTime();
            DetectionResult dr = detect(image);
            detectionMs = ms(t);
            detectorPreprocessMs = dr.preprocessMs();
            detectorInferenceMs = dr.inferenceMs();
            detectorPostprocessMs = dr.postprocessMs();
            routes.add("det=" + dr.backend());
            routes.add("detInput=" + dr.inputWidth() + "x" + dr.inputHeight());
            boxes = dr.boxes();
        } else {
            boxes = List.of(TextBox.fullImage(image));
            routes.add("det=WHOLE_IMAGE");
        }

        ArrayList<KAIOcrRegion> regions = new ArrayList<>();
        int maxRegions = settings.maxRegions();
        for (TextBox box : boxes) {
            if (regions.size() >= maxRegions) break;
            BufferedImage crop = crop(image, box);
            int orientation = 0;
            if (orientationModel != null) {
                long t = System.nanoTime();
                OrientationResult or = classifyOrientation(crop);
                orientationMs += ms(t);
                routes.add("ori=" + or.backend());
                if (or.confidence() >= settings.orientationMinConfidence()) {
                    orientation = or.degrees();
                    crop = rotate(crop, orientation);
                }
            }

            long t = System.nanoTime();
            RecognitionResult rr = recognizeCrop(crop);
            recognitionMs += ms(t);
            recognizerPreprocessMs += rr.preprocessMs();
            recognizerInferenceMs += rr.inferenceMs();
            recognizerDecodeMs += rr.decodeMs();
            routes.add("rec=" + rr.backend());
            if (rr.text().isBlank()) continue;
            if (rr.confidence() < settings.recognitionMinConfidence()) continue;
            regions.add(new KAIOcrRegion(box.polygon(), rr.text(), rr.confidence(), orientation, rr.characterConfidence()));
        }

        sortReadingOrder(regions);
        return new KAIOcrResult(regions, id(), String.join(";", routes),
                detectionMs, orientationMs, recognitionMs, ms(totalStart),
                detectorPreprocessMs, detectorInferenceMs, detectorPostprocessMs,
                recognizerPreprocessMs, recognizerInferenceMs, recognizerDecodeMs,
                modelLoads, runtimeRun);
    }

    private synchronized void ensureOpen() {
        if (openAttempted) return;
        openAttempted = true;
        ArrayList<String> errors = new ArrayList<>();
        try {
            if (configuration.detectorModel() != null) { detectorModel = KAIYoloOnnxModel.load(configuration.detectorModel(), "ocr-paddle-detector"); modelLoads++; }
        } catch (Throwable t) { errors.add("detector=" + oneLine(t)); }
        try {
            recognizerModel = KAIYoloOnnxModel.load(configuration.recognizerModel(), "ocr-paddle-recognizer"); modelLoads++;
        } catch (Throwable t) { errors.add("recognizer=" + oneLine(t)); }
        try {
            if (configuration.orientationModel() != null) { orientationModel = KAIYoloOnnxModel.load(configuration.orientationModel(), "ocr-paddle-orientation"); modelLoads++; }
        } catch (Throwable t) { errors.add("orientation=" + oneLine(t)); }
        openError = String.join(" | ", errors);
        System.out.printf(Locale.ROOT,
                "[KAI-OCR-PADDLE] init detector=%s recognizer=%s orientation=%s dictionary=%d dictionaryBase=%d dictionarySource=%s useSpaceChar=%s spaceAppended=%s ctcExpectedClasses=%d detectorConfig=%s recognizerConfig=%s policy=%s error=%s build=%s%n",
                detectorModel == null ? "NONE" : detectorModel.backendId(),
                recognizerModel == null ? "NONE" : recognizerModel.backendId(),
                orientationModel == null ? "NONE" : orientationModel.backendId(),
                dictionary.size(), dictionaryBaseEntries, dictionarySource, settings.useSpaceChar(), dictionarySpaceAppended, ctcExpectedClasses(),
                displayPath(companionConfig(configuration.detectorModel())),
                displayPath(companionConfig(configuration.recognizerModel())),
                POLICY, openError.isBlank() ? "NONE" : openError, BUILD);
    }

    private DetectionResult detect(BufferedImage image) {
        int[] size = detectorInputSize(image.getWidth(), image.getHeight(),
                settings.detectorWidth(), settings.detectorHeight(), settings.detectorStride(),
                settings.detectorPreserveAspect(), settings.detectorUpscale());
        int iw = size[0], ih = size[1];
        long p0 = System.nanoTime();
        float[] input = preprocessFixed(image, iw, ih, settings.detectorChannelOrder(),
                settings.detectorScale(), settings.detectorMean(), settings.detectorStd(), false);
        double preprocessMs = ms(p0);
        KAIYoloOnnxModel.Run run = detectorModel.run(input, iw, ih);
        long post0 = System.nanoTime();
        DetectionMap map = chooseProbabilityMap(run.outputs());
        List<TextBox> boxes = boxesFromMap(map, image.getWidth(), image.getHeight());
        if (boxes.isEmpty() && settings.detectorFallbackWholeImage()) boxes = List.of(TextBox.fullImage(image));
        double postprocessMs = ms(post0);
        return new DetectionResult(boxes, run.backend(), iw, ih, preprocessMs, run.inferenceMs(), postprocessMs);
    }

    /** Paddle DetResizeForTest-style bounded aspect-preserving input, aligned to the network stride. */
    static int[] detectorInputSize(int sourceWidth, int sourceHeight, int maxWidth, int maxHeight,
                                   int stride, boolean preserveAspect, boolean upscale) {
        if (sourceWidth <= 0 || sourceHeight <= 0) throw new IllegalArgumentException("invalid source dimensions");
        if (!preserveAspect) return new int[]{maxWidth, maxHeight};
        stride = Math.max(1, stride);
        double limit = Math.min(maxWidth / (double) sourceWidth, maxHeight / (double) sourceHeight);
        double scale = upscale ? limit : Math.min(1.0, limit);
        int w = align(Math.max(stride, (int) Math.round(sourceWidth * scale)), stride, maxWidth);
        int h = align(Math.max(stride, (int) Math.round(sourceHeight * scale)), stride, maxHeight);
        return new int[]{w, h};
    }

    private static int align(int value, int stride, int max) {
        if (stride <= 1) return Math.max(1, Math.min(max, value));
        int rounded = Math.max(stride, (int) Math.round(value / (double) stride) * stride);
        int alignedMax = Math.max(stride, (max / stride) * stride);
        return Math.min(alignedMax, rounded);
    }

    private DetectionMap chooseProbabilityMap(Map<String,KAIYoloOnnxModel.Tensor> outputs) {
        DetectionMap best = null;
        String bestName = null;
        for (var e : outputs.entrySet()) {
            DetectionMap m = probabilityMap(e.getValue());
            if (m == null) continue;
            if (best == null || m.width() * m.height() > best.width() * best.height()) {
                best = m; bestName = e.getKey();
            }
        }
        if (best == null) throw new IllegalArgumentException("No Paddle DB probability-map output found: " + shapes(outputs));
        return new DetectionMap(best.width(), best.height(), best.probabilities(), bestName);
    }

    private static DetectionMap probabilityMap(KAIYoloOnnxModel.Tensor tensor) {
        int[] s = tensor.shape();
        float[] raw = tensor.data();
        int h, w;
        if (s.length == 4 && s[0] == 1 && s[1] == 1) { h=s[2]; w=s[3]; }
        else if (s.length == 4 && s[0] == 1 && s[3] == 1) { h=s[1]; w=s[2]; }
        else if (s.length == 3 && s[0] == 1) { h=s[1]; w=s[2]; }
        else if (s.length == 3 && s[2] == 1) { h=s[0]; w=s[1]; }
        else if (s.length == 2) { h=s[0]; w=s[1]; }
        else return null;
        if (h < 4 || w < 4 || raw.length != h*w) return null;
        float[] p = new float[raw.length];
        boolean probabilities = true;
        for (float v : raw) if (!Float.isFinite(v) || v < -0.0001f || v > 1.0001f) { probabilities=false; break; }
        for (int i=0;i<raw.length;i++) p[i] = probabilities ? clamp01(raw[i]) : sigmoid(raw[i]);
        return new DetectionMap(w,h,p,"");
    }

    private List<TextBox> boxesFromMap(DetectionMap map, int originalW, int originalH) {
        int w=map.width(), h=map.height();
        float[] p=map.probabilities();
        float threshold=settings.detectorThreshold();
        boolean[] seen=new boolean[p.length];
        ArrayList<Component> comps=new ArrayList<>();
        int[] dx={-1,0,1,-1,1,-1,0,1};
        int[] dy={-1,-1,-1,0,0,1,1,1};
        ArrayDeque<Integer> q=new ArrayDeque<>();
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            int start=y*w+x;
            if(seen[start] || p[start] < threshold) continue;
            seen[start]=true; q.clear(); q.add(start);
            int minX=x,maxX=x,minY=y,maxY=y,count=0; double score=0;
            while(!q.isEmpty()) {
                int idx=q.removeFirst(), cy=idx/w, cx=idx-cy*w;
                count++; score+=p[idx];
                if(cx<minX)minX=cx;if(cx>maxX)maxX=cx;if(cy<minY)minY=cy;if(cy>maxY)maxY=cy;
                for(int k=0;k<8;k++) {
                    int nx=cx+dx[k],ny=cy+dy[k];
                    if(nx<0||nx>=w||ny<0||ny>=h)continue;
                    int ni=ny*w+nx;
                    if(!seen[ni]&&p[ni]>=threshold){seen[ni]=true;q.addLast(ni);}
                }
            }
            if(count < settings.detectorMinPixels()) continue;
            float avg=(float)(score/count);
            if(avg < settings.detectorBoxThreshold()) continue;
            comps.add(new Component(minX,minY,maxX,maxY,count,avg));
        }
        comps.sort(Comparator.comparingDouble(Component::score).reversed());
        ArrayList<TextBox> out=new ArrayList<>();
        for(Component c:comps) {
            if(out.size()>=settings.maxRegions())break;
            double factor=Math.max(1.0,settings.detectorUnclipRatio());
            double cx=(c.minX()+c.maxX()+1)/2.0,cy=(c.minY()+c.maxY()+1)/2.0;
            double bw=(c.maxX()-c.minX()+1)*factor,bh=(c.maxY()-c.minY()+1)*factor;
            int x1=(int)Math.floor((cx-bw/2.0)*originalW/w);
            int y1=(int)Math.floor((cy-bh/2.0)*originalH/h);
            int x2=(int)Math.ceil((cx+bw/2.0)*originalW/w);
            int y2=(int)Math.ceil((cy+bh/2.0)*originalH/h);
            x1=clamp(x1,0,Math.max(0,originalW-1)); y1=clamp(y1,0,Math.max(0,originalH-1));
            x2=clamp(x2,x1+1,originalW); y2=clamp(y2,y1+1,originalH);
            if((x2-x1)*(y2-y1) < settings.detectorMinBoxArea())continue;
            TextBox candidate=new TextBox(x1,y1,x2-x1,y2-y1,c.score());
            boolean duplicate=false;
            for(TextBox kept:out) if(iou(candidate,kept)>=settings.detectorNmsIou()){duplicate=true;break;}
            if(!duplicate)out.add(candidate);
        }
        out.sort(Comparator.comparingInt(TextBox::y).thenComparingInt(TextBox::x));
        return List.copyOf(out);
    }

    private OrientationResult classifyOrientation(BufferedImage crop) {
        int iw=settings.orientationWidth(),ih=settings.orientationHeight();
        float[] input=preprocessFixed(crop,iw,ih,settings.orientationChannelOrder(),
                settings.orientationScale(),settings.orientationMean(),settings.orientationStd(),false);
        KAIYoloOnnxModel.Run run=orientationModel.run(input,iw,ih);
        float[] vector=chooseClassificationVector(run.outputs());
        float[] probs=softmaxIfNeeded(vector);
        int best=0;for(int i=1;i<probs.length;i++)if(probs[i]>probs[best])best=i;
        int[] labels=settings.orientationLabels();
        int degrees=best<labels.length?labels[best]:0;
        return new OrientationResult(degrees,probs[best],run.backend());
    }

    private RecognitionResult recognizeCrop(BufferedImage crop) {
        int iw=settings.recognizerWidth(),ih=settings.recognizerHeight();
        long p0=System.nanoTime();
        float[] input=preprocessRecognizer(crop,iw,ih,settings.recognizerChannelOrder(),
                settings.recognizerScale(),settings.recognizerMean(),settings.recognizerStd());
        double preprocessMs=ms(p0);
        KAIYoloOnnxModel.Run run=recognizerModel.run(input,iw,ih);
        long d0=System.nanoTime();
        CtcResult decoded=decodeBestCtc(run.outputs(),dictionary,settings.ctcBlankIndex(),settings.dictionaryIncludesBlank());
        double decodeMs=ms(d0);
        return new RecognitionResult(decoded.text(),decoded.confidence(),decoded.characterConfidence(),run.backend(),
                preprocessMs,run.inferenceMs(),decodeMs);
    }

    static CtcResult decodeBestCtc(Map<String,KAIYoloOnnxModel.Tensor> outputs,
                                   List<String> dictionary, int blankIndex, boolean dictionaryIncludesBlank) {
        CtcResult best=null;
        ArrayList<String> rejected=new ArrayList<>();
        for(var e:outputs.entrySet()) {
            try {
                CtcResult c=decodeCtc(e.getValue(),dictionary,blankIndex,dictionaryIncludesBlank);
                if(best==null||c.confidence()>best.confidence()||
                        (c.confidence()==best.confidence()&&c.text().length()>best.text().length())) best=c;
            } catch(IllegalArgumentException ex) {
                rejected.add(e.getKey()+"="+oneLine(ex));
            }
        }
        if(best==null)throw new IllegalArgumentException("No CTC-compatible Paddle recognizer output: "+shapes(outputs)
                +" dictionary="+dictionary.size()+" blankIndex="+blankIndex+" dictionaryIncludesBlank="+dictionaryIncludesBlank
                +" rejected="+rejected);
        return best;
    }

    static CtcResult decodeCtc(KAIYoloOnnxModel.Tensor tensor,
                               List<String> dictionary, int blankIndex, boolean dictionaryIncludesBlank) {
        Objects.requireNonNull(tensor,"tensor"); Objects.requireNonNull(dictionary,"dictionary");
        int[] rawShape=tensor.shape(); int[] s=squeeze(rawShape); float[] data=tensor.data();
        if(s.length!=2)throw new IllegalArgumentException("CTC output must squeeze to rank2: "+Arrays.toString(rawShape));
        int expected=dictionaryIncludesBlank?dictionary.size():dictionary.size()+1;
        boolean transposed;int timesteps,classes;
        if(s[1]==expected){timesteps=s[0];classes=s[1];transposed=false;}
        else if(s[0]==expected){timesteps=s[1];classes=s[0];transposed=true;}
        else throw new IllegalArgumentException("CTC shape="+Arrays.toString(rawShape)+" dictionary="+dictionary.size()+" expectedClasses="+expected
                +" blankIndex="+blankIndex+" dictionaryIncludesBlank="+dictionaryIncludesBlank);
        if(blankIndex<0||blankIndex>=classes)throw new IllegalArgumentException("blankIndex="+blankIndex+" classes="+classes);
        StringBuilder text=new StringBuilder();ArrayList<Float> confs=new ArrayList<>();int prev=-1;
        for(int t=0;t<timesteps;t++) {
            int best=0;float max=Float.NEGATIVE_INFINITY;
            for(int c=0;c<classes;c++){float v=value(data,t,c,timesteps,classes,transposed);if(v>max){max=v;best=c;}}
            float prob=classProbability(data,t,best,timesteps,classes,transposed);
            if(best!=blankIndex&&best!=prev) {
                int di=dictionaryIncludesBlank?best:(best<blankIndex?best:best-1);
                if(di>=0&&di<dictionary.size()) { text.append(dictionary.get(di));confs.add(prob); }
            }
            prev=best;
        }
        float[] cc=new float[confs.size()];double log=0;
        for(int i=0;i<cc.length;i++){cc[i]=confs.get(i);log+=Math.log(Math.max(1e-6,cc[i]));}
        float confidence=cc.length==0?0f:(float)Math.exp(log/cc.length);
        return new CtcResult(text.toString(),confidence,cc,timesteps,classes);
    }

    private static float[] chooseClassificationVector(Map<String,KAIYoloOnnxModel.Tensor> outputs) {
        float[] best=null;
        for(var e:outputs.entrySet()) {
            int[] s=squeeze(e.getValue().shape());
            if(s.length!=1||s[0]<2||s[0]>16)continue;
            float[] d=e.getValue().data();
            if(best==null||d.length>best.length)best=d;
        }
        if(best==null)throw new IllegalArgumentException("No classification output found: "+shapes(outputs));
        return best;
    }

    private static float[] preprocessRecognizer(BufferedImage src,int width,int height,String order,float scale,float[] mean,float[] std) {
        double ratio=src.getWidth()/(double)Math.max(1,src.getHeight());
        int resizedWidth=Math.max(1,Math.min(width,(int)Math.ceil(height*ratio)));
        BufferedImage resized=resize(src,resizedWidth,height);
        int plane=width*height;float[] out=new float[3*plane];
        int[] rgb=resized.getRGB(0,0,resizedWidth,height,null,0,resizedWidth);
        boolean bgr="BGR".equalsIgnoreCase(order);
        for(int y=0;y<height;y++)for(int x=0;x<resizedWidth;x++){
            int v=rgb[y*resizedWidth+x],r=(v>>>16)&255,g=(v>>>8)&255,b=v&255;
            float c0=(bgr?b:r)*scale,c1=g*scale,c2=(bgr?r:b)*scale;int i=y*width+x;
            out[i]=(c0-mean[0])/std[0];out[plane+i]=(c1-mean[1])/std[1];out[2*plane+i]=(c2-mean[2])/std[2];
        }
        return out;
    }

    private static float[] preprocessFixed(BufferedImage src,int width,int height,String order,float scale,float[] mean,float[] std,boolean preserveAspect) {
        BufferedImage resized=resize(src,width,height);int plane=width*height;float[] out=new float[3*plane];
        int[] rgb=resized.getRGB(0,0,width,height,null,0,width);boolean bgr="BGR".equalsIgnoreCase(order);
        for(int i=0;i<rgb.length;i++){
            int v=rgb[i],r=(v>>>16)&255,g=(v>>>8)&255,b=v&255;
            float c0=(bgr?b:r)*scale,c1=g*scale,c2=(bgr?r:b)*scale;
            out[i]=(c0-mean[0])/std[0];out[plane+i]=(c1-mean[1])/std[1];out[2*plane+i]=(c2-mean[2])/std[2];
        }
        return out;
    }

    private static BufferedImage resize(BufferedImage src,int w,int h) {
        BufferedImage out=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);Graphics2D g=out.createGraphics();
        try{g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR);g.drawImage(src,0,0,w,h,null);}finally{g.dispose();}
        return out;
    }

    private static BufferedImage crop(BufferedImage image,TextBox b) {
        BufferedImage out=new BufferedImage(b.width(),b.height(),BufferedImage.TYPE_INT_RGB);Graphics2D g=out.createGraphics();
        try{g.drawImage(image,0,0,b.width(),b.height(),b.x(),b.y(),b.x()+b.width(),b.y()+b.height(),null);}finally{g.dispose();}
        return out;
    }

    private static BufferedImage rotate(BufferedImage src,int degrees) {
        int d=((degrees%360)+360)%360;if(d==0)return src;
        if(d==180){BufferedImage out=new BufferedImage(src.getWidth(),src.getHeight(),BufferedImage.TYPE_INT_RGB);Graphics2D g=out.createGraphics();try{g.rotate(Math.PI,src.getWidth()/2.0,src.getHeight()/2.0);g.drawImage(src,0,0,null);}finally{g.dispose();}return out;}
        int nw=src.getHeight(),nh=src.getWidth();BufferedImage out=new BufferedImage(nw,nh,BufferedImage.TYPE_INT_RGB);Graphics2D g=out.createGraphics();
        try{if(d==90){g.translate(nw,0);g.rotate(Math.PI/2);}else if(d==270){g.translate(0,nh);g.rotate(-Math.PI/2);}else return src;g.drawImage(src,0,0,null);}finally{g.dispose();}return out;
    }

    private static void sortReadingOrder(List<KAIOcrRegion> regions) {
        regions.sort((a,b)->{
            java.awt.Rectangle ra=a.polygon().getBounds(),rb=b.polygon().getBounds();
            int tolerance=Math.max(4,Math.min(ra.height,rb.height)/2);
            if(Math.abs(ra.y-rb.y)<=tolerance)return Integer.compare(ra.x,rb.x);
            return Integer.compare(ra.y,rb.y);
        });
    }

    private record DictionaryLoad(List<String> entries,String source,int baseEntries,boolean spaceAppended){
        DictionaryLoad{entries=List.copyOf(entries);source=source==null?"UNKNOWN":source;}
    }

    /**
     * PaddleOCR BaseRecLabelDecode semantics are intentionally preserved here:
     * when use_space_char=true Paddle appends one extra ASCII space to the
     * dictionary unconditionally, even if the source dictionary already
     * contains a space. CTCLabelDecode then prepends the blank class.
     */
    private static DictionaryLoad finalizePaddleDictionary(List<String> entries,String source,RuntimeSettings settings){
        ArrayList<String> out=new ArrayList<>(entries);
        int base=out.size();
        boolean appendSpace=settings.useSpaceChar();
        if(appendSpace)out.add(" ");
        return new DictionaryLoad(out,source,base,appendSpace);
    }

    private static DictionaryLoad loadDictionary(KAIOcrConfiguration configuration,RuntimeSettings settings) {
        ArrayList<String> out=new ArrayList<>();
        Path explicit=configuration.dictionary();
        if(explicit!=null&&Files.isRegularFile(explicit)){
            readDictionaryFile(explicit,out);
            if(!out.isEmpty())return finalizePaddleDictionary(out,"EXPLICIT:"+explicit,settings);
        }
        ArrayList<Path> configs=new ArrayList<>();
        if(configuration.externalConfig()!=null&&Files.isRegularFile(configuration.externalConfig()))configs.add(configuration.externalConfig());
        Path auto=companionConfig(configuration.recognizerModel());if(auto!=null&&!configs.contains(auto))configs.add(auto);
        for(Path cfg:configs){
            List<String> embedded=parseCharacterDictionary(cfg);
            if(!embedded.isEmpty())return finalizePaddleDictionary(embedded,"EMBEDDED:"+cfg,settings);
            Path referenced=referencedDictionary(cfg);
            if(referenced!=null&&Files.isRegularFile(referenced)){
                readDictionaryFile(referenced,out);
                if(!out.isEmpty())return finalizePaddleDictionary(out,"REFERENCED:"+referenced,settings);
            }
        }
        Path autoDictionary=companionDictionary(configuration.recognizerModel());
        if(autoDictionary!=null){
            readDictionaryFile(autoDictionary,out);
            if(!out.isEmpty())return finalizePaddleDictionary(out,"AUTO_COMPANION:"+autoDictionary,settings);
        }
        String charset=settings.recognizerCharset();
        charset.codePoints().forEach(cp->out.add(new String(Character.toChars(cp))));
        return finalizePaddleDictionary(out,"FALLBACK_CHARSET",settings);
    }

    private static void readDictionaryFile(Path path,List<String> out){
        try{
            for(String line:Files.readAllLines(path,StandardCharsets.UTF_8)){
                if(!line.isEmpty()&&line.charAt(0)=='\ufeff')line=line.substring(1);
                if(!line.isEmpty())out.add(line);
            }
        }catch(IOException e){throw new IllegalArgumentException("Cannot read OCR dictionary: "+path,e);}
    }

    public static Path companionConfig(Path model){
        if(model==null)return null;Path dir=model.toAbsolutePath().normalize().getParent();if(dir==null)return null;
        for(String n:List.of("inference.yml","inference.yaml","inference.json","config.yml","config.yaml","config.json","model.yml","model.yaml")){Path c=dir.resolve(n);if(Files.isRegularFile(c))return c;}
        // Export tools sometimes preserve a custom YAML name. Accept it only when
        // there is a single plausible config beside the ONNX model, avoiding an
        // ambiguous choice when the directory contains several configs.
        try(var stream=Files.list(dir)){List<Path>candidates=stream.filter(Files::isRegularFile).filter(KAIPaddleOcrBackend::isPaddleConfigCandidate).sorted().toList();if(candidates.size()==1)return candidates.get(0);}catch(IOException ignored){}
        return null;
    }

    public static Path companionDictionary(Path model){
        if(model==null)return null;Path dir=model.toAbsolutePath().normalize().getParent();if(dir==null)return null;
        for(String n:List.of("ppocrv5_dict.txt","ppocr_keys_v1.txt","character_dict.txt","dictionary.txt","dict.txt","charset.txt","keys.txt")){Path c=dir.resolve(n);if(Files.isRegularFile(c))return c;}
        try(var stream=Files.list(dir)){List<Path>candidates=stream.filter(Files::isRegularFile).filter(KAIPaddleOcrBackend::isDictionaryCandidate).sorted().toList();if(candidates.size()==1)return candidates.get(0);}catch(IOException ignored){}
        return null;
    }

    private static boolean isPaddleConfigCandidate(Path p){String n=p.getFileName().toString().toLowerCase(Locale.ROOT);return n.endsWith(".yml")||n.endsWith(".yaml")||n.endsWith(".json");}
    private static boolean isDictionaryCandidate(Path p){String n=p.getFileName().toString().toLowerCase(Locale.ROOT);if(!(n.endsWith(".txt")||n.endsWith(".dict")||n.endsWith(".keys")))return false;return n.contains("dict")||n.contains("key")||n.contains("char")||n.contains("charset");}

    private static String displayPath(Path p){return p==null?"NONE":p.toString();}

    static List<String> parseCharacterDictionary(Path cfg){
        if(cfg==null||!Files.isRegularFile(cfg))return List.of();
        String name=cfg.getFileName().toString().toLowerCase(Locale.ROOT);
        if(name.endsWith(".properties"))return List.of();
        try{
            List<String> lines=Files.readAllLines(cfg,StandardCharsets.UTF_8);ArrayList<String> out=new ArrayList<>();boolean active=false;
            for(String line:lines){String t=line.strip();if(t.startsWith("character_dict:")){active=true;String inline=t.substring(t.indexOf(':')+1).trim();if(inline.startsWith("[")&&inline.endsWith("]"))for(String v:inline.substring(1,inline.length()-1).split(",")){String q=yamlScalar(v.trim());if(!q.isEmpty())out.add(q);}continue;}
                if(!active)continue;if(t.isEmpty()||t.startsWith("#"))continue;
                if(t.startsWith("-")){String raw=t.substring(1).stripLeading();String q=yamlScalar(raw);out.add(q.isEmpty()?" ":q);continue;}
                break;
            }
            return List.copyOf(out);
        }catch(IOException e){throw new IllegalArgumentException("Cannot read Paddle character_dict: "+cfg,e);}
    }

    static Path referencedDictionary(Path cfg){
        if(cfg==null||!Files.isRegularFile(cfg))return null;
        try{for(String line:Files.readAllLines(cfg,StandardCharsets.UTF_8)){String t=line.strip();if(t.startsWith("character_dict_path:")){String raw=yamlScalar(t.substring(t.indexOf(':')+1).trim());if(raw.isBlank())return null;Path p=Path.of(raw);if(!p.isAbsolute()&&cfg.getParent()!=null)p=cfg.getParent().resolve(p);return p.normalize();}}}catch(Exception ignored){}
        return null;
    }

    private static String yamlScalar(String raw){
        String v=raw==null?"":raw.trim();if(v.equals("null")||v.equals("~"))return "";
        if(v.length()>=2&&v.startsWith("'")&&v.endsWith("'"))return v.substring(1,v.length()-1).replace("''", "'");
        if(v.length()>=2&&v.startsWith("\"")&&v.endsWith("\""))return v.substring(1,v.length()-1).replace("\\\"","\"").replace("\\\\","\\");
        return v;
    }

    private static String modelStatus(Path configured,KAIYoloOnnxModel model){if(configured==null)return"NOT_CONFIGURED";return model==null?"FAILED":"READY/"+model.backendId();}
    private static float value(float[]d,int t,int c,int T,int C,boolean tr){return tr?d[c*T+t]:d[t*C+c];}
    private static float classProbability(float[]d,int t,int selected,int T,int C,boolean tr){boolean probs=true;double sum=0;for(int c=0;c<C;c++){float v=value(d,t,c,T,C,tr);if(!Float.isFinite(v)||v<0||v>1.0001f)probs=false;sum+=v;}float sv=value(d,t,selected,T,C,tr);if(probs&&Math.abs(sum-1.0)<0.08)return clamp01(sv);float max=-Float.MAX_VALUE;for(int c=0;c<C;c++)max=Math.max(max,value(d,t,c,T,C,tr));double den=0;for(int c=0;c<C;c++)den+=Math.exp(Math.max(-80,Math.min(80,value(d,t,c,T,C,tr)-max)));return den<=0?0f:(float)(Math.exp(sv-max)/den);}
    private static float[] softmaxIfNeeded(float[]x){boolean p=true;double s=0;for(float v:x){if(!Float.isFinite(v)||v<0||v>1.0001f)p=false;s+=v;}if(p&&Math.abs(s-1)<0.08)return x.clone();float m=-Float.MAX_VALUE;for(float v:x)m=Math.max(m,v);float[]o=new float[x.length];double den=0;for(int i=0;i<x.length;i++){o[i]=(float)Math.exp(Math.max(-80,Math.min(80,x[i]-m)));den+=o[i];}for(int i=0;i<o.length;i++)o[i]/=(float)Math.max(1e-12,den);return o;}
    private static int[] squeeze(int[]s){int n=0;for(int v:s)if(v!=1)n++;int[]o=new int[n];int j=0;for(int v:s)if(v!=1)o[j++]=v;return o;}
    private static float sigmoid(float v){return(float)(1.0/(1.0+Math.exp(-v)));}
    private static float clamp01(float v){return Math.max(0f,Math.min(1f,v));}
    private static int clamp(int v,int lo,int hi){return Math.max(lo,Math.min(hi,v));}
    private static double iou(TextBox a,TextBox b){int x1=Math.max(a.x,b.x),y1=Math.max(a.y,b.y),x2=Math.min(a.x+a.width,b.x+b.width),y2=Math.min(a.y+a.height,b.y+b.height);double inter=Math.max(0,x2-x1)*(double)Math.max(0,y2-y1);if(inter<=0)return 0;double aa=a.width*(double)a.height,bb=b.width*(double)b.height;return inter/(aa+bb-inter);}
    private static double ms(long start){return(System.nanoTime()-start)/1e6;}
    private static String oneLine(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return(r.getClass().getSimpleName()+":"+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');}
    private static String shapes(Map<String,KAIYoloOnnxModel.Tensor>o){Map<String,String>m=new LinkedHashMap<>();for(var e:o.entrySet())m.put(e.getKey(),Arrays.toString(e.getValue().shape()));return m.toString();}

    @Override public synchronized void close(){if(detectorModel!=null)try{detectorModel.close();}catch(Throwable ignored){}if(recognizerModel!=null)try{recognizerModel.close();}catch(Throwable ignored){}if(orientationModel!=null)try{orientationModel.close();}catch(Throwable ignored){}detectorModel=recognizerModel=orientationModel=null;openAttempted=false;}

    record DetectionMap(int width,int height,float[] probabilities,String outputName){}
    record Component(int minX,int minY,int maxX,int maxY,int pixels,float score){}
    record DetectionResult(List<TextBox> boxes,String backend,int inputWidth,int inputHeight,double preprocessMs,double inferenceMs,double postprocessMs){}
    record OrientationResult(int degrees,float confidence,String backend){}
    record RecognitionResult(String text,float confidence,float[] characterConfidence,String backend,double preprocessMs,double inferenceMs,double decodeMs){}
    public record CtcResult(String text,float confidence,float[] characterConfidence,int timesteps,int classes){public CtcResult{characterConfidence=characterConfidence==null?new float[0]:characterConfidence.clone();}@Override public float[]characterConfidence(){return characterConfidence.clone();}}

    record TextBox(int x,int y,int width,int height,float confidence){
        static TextBox fullImage(BufferedImage i){return new TextBox(0,0,i.getWidth(),i.getHeight(),1f);}
        Polygon polygon(){return new Polygon(new int[]{x,x+width,x+width,x},new int[]{y,y,y+height,y+height},4);}
    }

    /** Runtime options resolved from external config, JVM properties and safe defaults. */
    public record RuntimeSettings(
            int detectorWidth,int detectorHeight,float detectorThreshold,float detectorBoxThreshold,int detectorMinPixels,int detectorMinBoxArea,double detectorUnclipRatio,double detectorNmsIou,boolean detectorFallbackWholeImage,boolean detectorPreserveAspect,boolean detectorUpscale,int detectorStride,
            String detectorChannelOrder,float detectorScale,float[] detectorMean,float[] detectorStd,
            int recognizerWidth,int recognizerHeight,String recognizerChannelOrder,float recognizerScale,float[] recognizerMean,float[] recognizerStd,String recognizerCharset,int ctcBlankIndex,boolean dictionaryIncludesBlank,boolean useSpaceChar,float recognitionMinConfidence,
            int orientationWidth,int orientationHeight,String orientationChannelOrder,float orientationScale,float[] orientationMean,float[] orientationStd,int[] orientationLabels,float orientationMinConfidence,
            int maxRegions) {
        public RuntimeSettings { detectorMean=detectorMean.clone();detectorStd=detectorStd.clone();recognizerMean=recognizerMean.clone();recognizerStd=recognizerStd.clone();orientationMean=orientationMean.clone();orientationStd=orientationStd.clone();orientationLabels=orientationLabels.clone(); }
        @Override public float[]detectorMean(){return detectorMean.clone();}@Override public float[]detectorStd(){return detectorStd.clone();}@Override public float[]recognizerMean(){return recognizerMean.clone();}@Override public float[]recognizerStd(){return recognizerStd.clone();}@Override public float[]orientationMean(){return orientationMean.clone();}@Override public float[]orientationStd(){return orientationStd.clone();}@Override public int[]orientationLabels(){return orientationLabels.clone();}

        static RuntimeSettings load(KAIOcrConfiguration c){
            LinkedHashMap<String,String> p=new LinkedHashMap<>();
            loadPaddleMetadata(companionConfig(c.detectorModel()),"DETECTOR",p);
            loadPaddleMetadata(companionConfig(c.recognizerModel()),"RECOGNIZER",p);
            loadPaddleMetadata(companionConfig(c.orientationModel()),"ORIENTATION",p);
            loadPaddleMetadata(c.externalConfig(),"AUTO",p);
            p.putAll(loadExplicitOverrides(c.externalConfig()));
            return new RuntimeSettings(
                    integer(p,"ocr.paddle.detector.inputWidth",960,32,4096),integer(p,"ocr.paddle.detector.inputHeight",960,32,4096),
                    decimal(p,"ocr.paddle.detector.threshold",0.30f,0,1),decimal(p,"ocr.paddle.detector.boxThreshold",0.55f,0,1),integer(p,"ocr.paddle.detector.minPixels",8,1,1000000),integer(p,"ocr.paddle.detector.minBoxArea",16,1,10000000),
                    dbl(p,"ocr.paddle.detector.unclipRatio",1.5,1,5),dbl(p,"ocr.paddle.detector.nmsIou",0.30,0,1),bool(p,"ocr.paddle.detector.fallbackWholeImage",false),
                    bool(p,"ocr.paddle.detector.preserveAspect",true),bool(p,"ocr.paddle.detector.upscale",false),integer(p,"ocr.paddle.detector.stride",32,1,256),
                    string(p,"ocr.paddle.detector.channelOrder","BGR"),decimal(p,"ocr.paddle.detector.scale",1f/255f,1e-8f,255f),vec3(p,"ocr.paddle.detector.mean",new float[]{0.485f,0.456f,0.406f}),vec3(p,"ocr.paddle.detector.std",new float[]{0.229f,0.224f,0.225f}),
                    integer(p,"ocr.paddle.recognizer.inputWidth",320,16,4096),integer(p,"ocr.paddle.recognizer.inputHeight",48,8,1024),string(p,"ocr.paddle.recognizer.channelOrder","BGR"),decimal(p,"ocr.paddle.recognizer.scale",1f/255f,1e-8f,255f),vec3(p,"ocr.paddle.recognizer.mean",new float[]{0.5f,0.5f,0.5f}),vec3(p,"ocr.paddle.recognizer.std",new float[]{0.5f,0.5f,0.5f}),
                    string(p,"ocr.paddle.recognizer.charset","0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"),integer(p,"ocr.paddle.recognizer.blankIndex",0,0,100000),bool(p,"ocr.paddle.recognizer.dictionaryIncludesBlank",false),bool(p,"ocr.paddle.recognizer.useSpaceChar",true),decimal(p,"ocr.paddle.recognizer.minConfidence",0.0f,0,1),
                    integer(p,"ocr.paddle.orientation.inputWidth",192,16,2048),integer(p,"ocr.paddle.orientation.inputHeight",48,8,1024),string(p,"ocr.paddle.orientation.channelOrder","BGR"),decimal(p,"ocr.paddle.orientation.scale",1f/255f,1e-8f,255f),vec3(p,"ocr.paddle.orientation.mean",new float[]{0.5f,0.5f,0.5f}),vec3(p,"ocr.paddle.orientation.std",new float[]{0.5f,0.5f,0.5f}),ints(p,"ocr.paddle.orientation.labels",new int[]{0,180}),decimal(p,"ocr.paddle.orientation.minConfidence",0.80f,0,1),
                    integer(p,"ocr.paddle.maxRegions",256,1,10000));
        }
        private static Map<String,String>loadExplicitOverrides(Path path){LinkedHashMap<String,String>m=new LinkedHashMap<>();if(path==null||!Files.isRegularFile(path))return m;try{String name=path.getFileName().toString().toLowerCase(Locale.ROOT);if(name.endsWith(".properties")){Properties pr=new Properties();try(var in=Files.newInputStream(path)){pr.load(in);}for(String k:pr.stringPropertyNames())m.put(k,pr.getProperty(k));}else{for(String line:Files.readAllLines(path,StandardCharsets.UTF_8)){String q=line.trim();if(q.isEmpty()||q.startsWith("#")||q.startsWith("//"))continue;int colon=q.indexOf(':');if(colon>0){String k=q.substring(0,colon).trim().replace("\"","");String v=yamlScalar(q.substring(colon+1).trim());if(k.startsWith("ocr."))m.put(k,v);}}}}catch(Exception e){throw new IllegalArgumentException("Cannot read OCR external config: "+path,e);}return m;}

        private static void loadPaddleMetadata(Path path,String role,Map<String,String>m){
            if(path==null||!Files.isRegularFile(path))return;String name=path.getFileName().toString().toLowerCase(Locale.ROOT);if(name.endsWith(".properties"))return;
            try{
                List<String> lines=Files.readAllLines(path,StandardCharsets.UTF_8);String all=String.join("\n",lines);
                boolean rec="RECOGNIZER".equals(role)||("AUTO".equals(role)&&all.contains("RecResizeImg"));
                boolean det="DETECTOR".equals(role)||("AUTO".equals(role)&&(all.contains("DBPostProcess")||all.contains("DetResizeForTest")));
                boolean ori="ORIENTATION".equals(role)||("AUTO".equals(role)&&all.contains("label_list"));
                String imgMode=findScalar(lines,"img_mode");
                if(det){
                    if(!imgMode.isBlank())m.put("ocr.paddle.detector.channelOrder",imgMode);
                    String resize=findScalar(lines,"resize_long");if(resize.isBlank())resize=findScalar(lines,"limit_side_len");if(!resize.isBlank()){m.put("ocr.paddle.detector.inputWidth",resize);m.put("ocr.paddle.detector.inputHeight",resize);}
                    putIf(m,"ocr.paddle.detector.threshold",findScalar(lines,"thresh"));putIf(m,"ocr.paddle.detector.boxThreshold",findScalar(lines,"box_thresh"));putIf(m,"ocr.paddle.detector.unclipRatio",findScalar(lines,"unclip_ratio"));
                    String max=findScalar(lines,"max_candidates");if(!max.isBlank())m.put("ocr.paddle.maxRegions",max);
                    List<String>mean=findListAfter(lines,"mean",3),std=findListAfter(lines,"std",3);if(mean.size()==3)m.put("ocr.paddle.detector.mean",String.join(",",mean));if(std.size()==3)m.put("ocr.paddle.detector.std",String.join(",",std));
                    String scale=findScalar(lines,"scale");if(!scale.isBlank())m.put("ocr.paddle.detector.scale",Float.toString(parseNumber(scale,1f/255f)));
                }
                if(rec){
                    if(!imgMode.isBlank())m.put("ocr.paddle.recognizer.channelOrder",imgMode);
                    List<String>shape=findListInBlock(lines,"RecResizeImg","image_shape",3);if(shape.size()==3){m.put("ocr.paddle.recognizer.inputHeight",shape.get(1));m.put("ocr.paddle.recognizer.inputWidth",shape.get(2));}
                    String space=findScalar(lines,"use_space_char");if(!space.isBlank())m.put("ocr.paddle.recognizer.useSpaceChar",space);
                }
                if(ori){if(!imgMode.isBlank())m.put("ocr.paddle.orientation.channelOrder",imgMode);List<String>labels=findListAfter(lines,"label_list",16);if(!labels.isEmpty()){ArrayList<String>degrees=new ArrayList<>();for(String x:labels){String q=yamlScalar(x);if(q.contains("180"))degrees.add("180");else if(q.contains("0"))degrees.add("0");}if(!degrees.isEmpty())m.put("ocr.paddle.orientation.labels",String.join(",",degrees));}}
            }catch(Exception e){throw new IllegalArgumentException("Cannot read Paddle metadata: "+path,e);}
        }
        private static void putIf(Map<String,String>m,String k,String v){if(v!=null&&!v.isBlank())m.put(k,v);}
        private static String findScalar(List<String>lines,String key){for(String line:lines){String t=line.strip();if(t.startsWith(key+":"))return yamlScalar(t.substring(t.indexOf(':')+1).trim());}return "";}
        private static List<String>findListAfter(List<String>lines,String key,int max){for(int i=0;i<lines.size();i++){String t=lines.get(i).strip();if(!t.startsWith(key+":"))continue;String inline=t.substring(t.indexOf(':')+1).trim();if(inline.startsWith("[")&&inline.endsWith("]"))return parseInlineList(inline);ArrayList<String>o=new ArrayList<>();for(int j=i+1;j<lines.size()&&o.size()<max;j++){String q=lines.get(j).strip();if(q.startsWith("-"))o.add(yamlScalar(q.substring(1).trim()));else if(!q.isBlank())break;}return o;}return List.of();}
        private static List<String>findListInBlock(List<String>lines,String block,String key,int max){for(int i=0;i<lines.size();i++){String head=lines.get(i).strip();if(!head.startsWith("- "+block+":")&&!head.startsWith(block+":"))continue;for(int j=i+1;j<Math.min(lines.size(),i+20);j++){String t=lines.get(j).strip();if(j>i+1&&t.startsWith("- ")&&t.endsWith(":"))break;if(t.startsWith(key+":")){String inline=t.substring(t.indexOf(':')+1).trim();if(inline.startsWith("[")&&inline.endsWith("]"))return parseInlineList(inline);ArrayList<String>o=new ArrayList<>();for(int k=j+1;k<lines.size()&&o.size()<max;k++){String q=lines.get(k).strip();if(q.startsWith("-"))o.add(yamlScalar(q.substring(1).trim()));else if(!q.isBlank())break;}return o;}}}return List.of();}
        private static List<String>parseInlineList(String s){String body=s.substring(1,s.length()-1).trim();if(body.isEmpty())return List.of();ArrayList<String>o=new ArrayList<>();for(String q:body.split(","))o.add(yamlScalar(q.trim()));return o;}
        private static float parseNumber(String s,float d){String q=s.trim().replace(" ","");try{if(q.contains("/")){String[]parts=q.split("/");if(parts.length==2){float av=parseLooseFloat(parts[0],1f),bv=parseLooseFloat(parts[1],1f);return av/bv;}}return parseLooseFloat(q,d);}catch(Exception e){return d;}}
        private static float parseLooseFloat(String s,float d){String q=s.trim();while(q.endsWith(".")&&q.length()>1)q=q.substring(0,q.length()-1);if(q.isEmpty())return d;try{return Float.parseFloat(q);}catch(Exception e){return d;}}
        private static String raw(Map<String,String>m,String k,String d){String sys=System.getProperty("kai."+k);return sys!=null?sys:m.getOrDefault(k,d);}private static String string(Map<String,String>m,String k,String d){return raw(m,k,d).trim();}
        private static int integer(Map<String,String>m,String k,int d,int lo,int hi){try{return Math.max(lo,Math.min(hi,Integer.parseInt(raw(m,k,Integer.toString(d)).trim())));}catch(Exception e){return d;}}
        private static float decimal(Map<String,String>m,String k,float d,float lo,float hi){try{float v=Float.parseFloat(raw(m,k,Float.toString(d)).trim());return Float.isFinite(v)?Math.max(lo,Math.min(hi,v)):d;}catch(Exception e){return d;}}
        private static double dbl(Map<String,String>m,String k,double d,double lo,double hi){try{double v=Double.parseDouble(raw(m,k,Double.toString(d)).trim());return Double.isFinite(v)?Math.max(lo,Math.min(hi,v)):d;}catch(Exception e){return d;}}
        private static boolean bool(Map<String,String>m,String k,boolean d){return Boolean.parseBoolean(raw(m,k,Boolean.toString(d)).trim());}
        private static float[]vec3(Map<String,String>m,String k,float[]d){String[]a=raw(m,k,d[0]+","+d[1]+","+d[2]).replace("[","").replace("]","").split(",");if(a.length!=3)return d.clone();try{return new float[]{Float.parseFloat(a[0].trim()),Float.parseFloat(a[1].trim()),Float.parseFloat(a[2].trim())};}catch(Exception e){return d.clone();}}
        private static int[]ints(Map<String,String>m,String k,int[]d){String[]a=raw(m,k,Arrays.toString(d)).replace("[","").replace("]","").split(",");try{int[]o=new int[a.length];for(int i=0;i<o.length;i++)o[i]=Integer.parseInt(a[i].trim());return o;}catch(Exception e){return d.clone();}}
    }
}
