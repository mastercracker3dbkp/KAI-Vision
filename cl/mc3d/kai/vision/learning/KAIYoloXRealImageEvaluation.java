package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.KAIYoloObjectDetector;
import cl.mc3d.kai.vision.KAIYoloOnnxModel;
import cl.mc3d.kai.vision.KAIVehicleDetection;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

/** Iteration 15. Paired, read-only detector evaluation on human-approved holdouts.
 * A numerical match is evidence, never an assertion that weights were trained.
 */
public final class KAIYoloXRealImageEvaluation {
    private KAIYoloXRealImageEvaluation() {}
    public enum Origin { KAI_NATIVE_ONNX, SYNTHETIC_TEST_ONLY }
    public record Detection(int classId,double confidence,double x,double y,double width,double height) {
        public Detection {
            if(classId<0 || !Double.isFinite(confidence)||confidence<0||confidence>1 ||
               !Double.isFinite(x)||!Double.isFinite(y)||!Double.isFinite(width)||!Double.isFinite(height)||
               x<0||y<0||width<=0||height<=0)throw new IllegalArgumentException("Invalid detector box");
        }
    }
    public record Inference(List<Detection> detections,double totalMs) {
        public Inference {
            detections=List.copyOf(detections);
            if(detections.size()>100_000||!Double.isFinite(totalMs)||totalMs<0)
                throw new IllegalArgumentException("Invalid detector inference");
        }
    }
    public interface Session extends AutoCloseable {
        Inference detect(BufferedImage image) throws Exception;
        @Override void close() throws Exception;
    }
    @FunctionalInterface public interface Factory {
        Session open(Path onnx,int classCount) throws Exception;
    }
    /** Real KAI native ONNX runtime. Never uses a mock or fabricated detections. */
    public static Factory nativeKAI(int width,int height,float confidence,float nms) {
        if(width<64||height<64||width>1280||height>1280||width%32!=0||height%32!=0 ||
           !Float.isFinite(confidence)||confidence<0||confidence>1 ||
           !Float.isFinite(nms)||nms<=0||nms>=1)
            throw new IllegalArgumentException("Invalid YOLOX runtime settings");
        return (path,classCount)->{
            KAIYoloOnnxModel m=KAIYoloOnnxModel.load(path,"yolox-holdout-certification");
            KAIYoloObjectDetector detector=new KAIYoloObjectDetector(m,"yolox",width,height);
            Set<Integer> classes=new HashSet<>();for(int k=0;k<classCount;k++)classes.add(k);
            return new Session(){
                public Inference detect(BufferedImage img){
                    var out=detector.detect(img,classes,confidence,nms);
                    List<Detection> list=new ArrayList<>();
                    for(KAIVehicleDetection d:out.detections())
                        list.add(new Detection(d.classId(),d.confidence(),d.x(),d.y(),d.width(),d.height()));
                    return new Inference(list,out.totalMs());
                }
                public void close(){detector.close();}
            };
        };
    }
    public record ClassMetrics(int classIndex,String label,int groundTruth,int independentGroups,
            int truePositive,int falsePositive,int falseNegative,double ap50,double recall,double precision) {}
    public record Summary(int images,double map50,double p50Ms,double p95Ms,
                          Map<Integer,ClassMetrics> perClass) {
        public Summary {perClass=Collections.unmodifiableMap(new TreeMap<>(perClass));}
    }
    public record Report(String datasetSha256,String baselineSha256,String candidateSha256,
            Origin origin,Summary baselineValidation,Summary candidateValidation,
            Summary baselineTest,Summary candidateTest,List<String> blockers) {
        public Report {blockers=List.copyOf(blockers);}
        public boolean hasIndependentTest(){return baselineTest.images()>0 && candidateTest.images()>0;}
    }
    private record Seen(int image,int classId,double confidence,Detection box) {}
    private record SampleFrame(KAIYoloXFrozenDatasetReader.Sample sample,BufferedImage image) {}
    private record Measured(List<SampleFrame> frames,List<Inference> results) {}

    /** Invokes KAI native YOLOX on every validation/test photograph (no mocked detections). */
    public static Report evaluateNative(Path approvedBundle,Path baseline,Path candidate) throws Exception {
        return evaluate(approvedBundle,baseline,candidate,nativeKAI(640,640,0.25f,0.45f),Origin.KAI_NATIVE_ONNX);
    }
    /** The supplied factory is explicit. Test doubles must be tagged SYNTHETIC_TEST_ONLY. */
    public static Report evaluate(Path approvedBundle,Path baseline,Path candidate,
                                  Factory factory,Origin origin) throws Exception {
        Objects.requireNonNull(factory);Objects.requireNonNull(origin);
        if(baseline==null||candidate==null||!Files.isRegularFile(baseline)||!Files.isRegularFile(candidate)||
           Files.isSymbolicLink(baseline)||Files.isSymbolicLink(candidate)||Files.isSameFile(baseline,candidate))
            throw new IOException("Independent baseline and candidate ONNX required");
        var plan=KAIYoloXMarqoProductivePipeline.inspect(approvedBundle,baseline);
        var frozen=KAIYoloXFrozenDatasetReader.open(approvedBundle.resolve("yolox"));
        var check=KAIYoloXProductionGraphAudit.inspect(candidate);
        String oldSha=plan.onnxSha256(),newSha=check.modelSha256();
        if(oldSha.equals(newSha))throw new IOException("Candidate ONNX identical to original");
        int classCount=frozen.classes().classes().size();
        List<String> blockers=new ArrayList<>(plan.blockers());
        // NEVER guess the historical vehicle class IDs from COCO labels or a SKU.
        blockers.add("EXACT_ORIGINAL_AND_CANDIDATE_CLASS_CHANNEL_MAPPING_NOT_CERTIFIED");
        if(origin!=Origin.KAI_NATIVE_ONNX)blockers.add("MOCK_INFERENCE_NOT_ELIGIBLE_FOR_CERTIFICATION");
        var val=load(frozen.forSplit(KAIYoloXFrozenDatasetReader.Split.VALIDATION));
        var test=load(frozen.forSplit(KAIYoloXFrozenDatasetReader.Split.TEST));
        if(test.isEmpty())blockers.add("MISSING_INDEPENDENT_REAL_TEST_SET");
        if(val.isEmpty())blockers.add("MISSING_VALIDATION_SET");
        List<Inference> av,at,bv,bt;
        try(Session old=factory.open(baseline,classCount)){
            av=infer(old,val,classCount);at=infer(old,test,classCount);
        }
        try(Session newer=factory.open(candidate,classCount)){
            bv=infer(newer,val,classCount);bt=infer(newer,test,classCount);
        }
        Summary a1=metrics(val,av,frozen),b1=metrics(val,bv,frozen);
        Summary a2=metrics(test,at,frozen),b2=metrics(test,bt,frozen);
        if(!val.isEmpty() && b1.map50()<a1.map50())blockers.add("VALIDATION_MAP50_DECREASED");
        if(!test.isEmpty() && b2.map50()<a2.map50())blockers.add("TEST_MAP50_DECREASED");
        return new Report(plan.bundleSha256(),oldSha,newSha,origin,a1,b1,a2,b2,blockers);
    }
    private static List<SampleFrame> load(List<KAIYoloXFrozenDatasetReader.Sample> samples) throws IOException {
        if(samples.size()>512)throw new IOException("Holdout too large for interactive audit");
        List<SampleFrame> result=new ArrayList<>();
        for(var s:samples){
            if(s.synthetic()||s.groupId()==null||s.groupId().isBlank())throw new IOException("Real independent capture group required");
            if(Files.isSymbolicLink(s.image())||!Files.isRegularFile(s.image())||Files.size(s.image())>32*1024*1024)
                throw new IOException("Unsafe holdout image: "+s.id());
            BufferedImage image=ImageIO.read(s.image().toFile());
            if(image==null||image.getWidth()!=s.imageWidth()||image.getHeight()!=s.imageHeight())
                throw new IOException("Holdout geometry mismatch: "+s.id());
            result.add(new SampleFrame(s,image));
        }
        return List.copyOf(result);
    }
    private static List<Inference> infer(Session session,List<SampleFrame> frames,int classes) throws Exception {
        List<Inference> outputs=new ArrayList<>();
        for(var f:frames){
            var out=Objects.requireNonNull(session.detect(f.image()));
            for(var d:out.detections())if(d.classId()>=classes||d.x()+d.width()>f.image().getWidth()+1 ||
                 d.y()+d.height()>f.image().getHeight()+1)
                throw new IOException("ONNX detection class ID or bbox outside pinned dataset");
            outputs.add(out);
        }
        return List.copyOf(outputs);
    }
    static Summary metrics(List<SampleFrame> frames,List<Inference> outputs,
            KAIYoloXFrozenDatasetReader.Bundle bundle) {
        if(frames.size()!=outputs.size())throw new IllegalArgumentException("Missing image predictions");
        Map<Integer,ClassMetrics> byClass=new TreeMap<>();double apSum=0;
        for(var category:bundle.classes().classes()){
            int cls=category.index();
            List<Seen> hits=new ArrayList<>();int gtCount=0;Set<String> groups=new HashSet<>();
            List<List<KAIYoloXFrozenDatasetReader.Label>> truth=new ArrayList<>();
            for(int i=0;i<frames.size();i++){
                var f=frames.get(i);List<KAIYoloXFrozenDatasetReader.Label> targets=new ArrayList<>();
                for(var l:f.sample().labels())if(l.classId()==cls)targets.add(l);
                gtCount+=targets.size();if(!targets.isEmpty())groups.add(f.sample().groupId());
                truth.add(targets);
                for(var d:outputs.get(i).detections())if(d.classId()==cls)hits.add(new Seen(i,cls,d.confidence(),d));
            }
            hits.sort(Comparator.<Seen>comparingDouble(s->s.confidence()).reversed().thenComparingInt(Seen::image));
            boolean[][] used=new boolean[frames.size()][];
            for(int i=0;i<frames.size();i++)used[i]=new boolean[truth.get(i).size()];
            int tp=0,fp=0;double ap=0,prevRecall=0;
            double[] precision=new double[hits.size()],recall=new double[hits.size()];
            for(int i=0;i<hits.size();i++){
                Seen hit=hits.get(i);int j=hit.image(),best=-1;double bestIoU=0.5;
                for(int k=0;k<truth.get(j).size();k++){
                    if(used[j][k])continue;
                    double v=iou(hit.box(),truth.get(j).get(k),frames.get(j).sample().imageWidth(),frames.get(j).sample().imageHeight());
                    if(v>=bestIoU){bestIoU=v;best=k;}
                }
                if(best>=0){used[j][best]=true;tp++;}else fp++;
                precision[i]=tp/(double)(tp+fp);recall[i]=gtCount==0?0:tp/(double)gtCount;
            }
            // All-point interpolation, including tie groups; no training examples involved.
            for(int i=precision.length-2;i>=0;i--)precision[i]=Math.max(precision[i],precision[i+1]);
            for(int i=0;i<recall.length;i++)if(recall[i]>prevRecall){ap+=(recall[i]-prevRecall)*precision[i];prevRecall=recall[i];}
            if(gtCount>0)apSum+=ap;
            byClass.put(cls,new ClassMetrics(cls,category.label(),gtCount,groups.size(),tp,fp,gtCount-tp,
                    gtCount==0?0:ap,gtCount==0?0:tp/(double)gtCount,tp+fp==0?0:tp/(double)(tp+fp)));
        }
        List<Double> durations=new ArrayList<>();for(Inference i:outputs)durations.add(i.totalMs());
        Collections.sort(durations);
        int evaluated=(int)byClass.values().stream().filter(c->c.groundTruth()>0).count();
        return new Summary(frames.size(),evaluated==0?0:apSum/evaluated,percentile(durations,0.5),percentile(durations,0.95),byClass);
    }
    private static double percentile(List<Double> sorted,double p){
        if(sorted.isEmpty())return 0;
        return sorted.get((int)Math.ceil(p*sorted.size())-1);
    }
    private static double iou(Detection d,KAIYoloXFrozenDatasetReader.Label label,int w,int h){
        double x=label.cx()*w-label.width()*w/2,y=label.cy()*h-label.height()*h/2;
        double ww=label.width()*w,hh=label.height()*h;
        double xx=Math.max(d.x(),x),yy=Math.max(d.y(),y);
        double intersection=Math.max(0,Math.min(d.x()+d.width(),x+ww)-xx)*
            Math.max(0,Math.min(d.y()+d.height(),y+hh)-yy);
        return intersection/(d.width()*d.height()+ww*hh-intersection+1e-12);
    }
}
