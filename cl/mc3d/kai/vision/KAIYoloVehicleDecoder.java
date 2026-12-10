package cl.mc3d.kai.vision;

import java.util.*;

/** Decoder/NMS for common decoded YOLOv5 and YOLOv8/11 detection outputs. */
public final class KAIYoloVehicleDecoder {
    public record Geometry(int originalWidth,int originalHeight,int inputWidth,int inputHeight,float scale,float padX,float padY) { }
    public record Config(float confidenceThreshold,float nmsIouThreshold,Set<Integer> vehicleClassIds,Boolean hasObjectness) {
        public Config {
            if(confidenceThreshold<0||confidenceThreshold>1)throw new IllegalArgumentException("confidenceThreshold");
            if(nmsIouThreshold<0||nmsIouThreshold>1)throw new IllegalArgumentException("nmsIouThreshold");
            vehicleClassIds=vehicleClassIds==null||vehicleClassIds.isEmpty()?defaultVehicleClassIds():Set.copyOf(vehicleClassIds);
        }
        public static Config defaults(){
            return new Config(
                    Float.parseFloat(System.getProperty("kai.vehicle.detector.confidence","0.25")),
                    Float.parseFloat(System.getProperty("kai.vehicle.detector.nmsIou","0.45")),
                    parseClassIds(System.getProperty("kai.vehicle.detector.classIds","1,2,3,5,7")),
                    parseObjectness(System.getProperty("kai.vehicle.detector.hasObjectness","auto")));
        }
    }

    private record Candidate(float x1,float y1,float x2,float y2,float confidence,int classId) { }
    private KAIYoloVehicleDecoder() { }

    public static List<KAIVehicleDetection> decode(Map<String,KAIYoloOnnxModel.Tensor> outputs, Geometry g, Config cfg) {
        Objects.requireNonNull(outputs);Objects.requireNonNull(g);Objects.requireNonNull(cfg);
        KAIYoloOnnxModel.Tensor t=selectDetectionTensor(outputs);
        if(t==null)throw new IllegalArgumentException("No YOLO detection tensor found in outputs="+describe(outputs));
        int[] s=t.shape(); float[] d=t.data();
        Matrix m=matrix(s,d);
        int f=m.features,n=m.rows;
        if(f<5)throw new IllegalArgumentException("YOLO feature count < 5: "+Arrays.toString(s));
        List<Candidate> raw=new ArrayList<>();
        if(f==6 && looksLikeNms6(m)) {
            // Common end-to-end/NMS export: x1,y1,x2,y2,score,classId.
            for(int r=0;r<n;r++){
                float score=prob(m.get(r,4));int cls=Math.round(m.get(r,5));if(score<cfg.confidenceThreshold()||!cfg.vehicleClassIds().contains(cls))continue;
                float x1=m.get(r,0),y1=m.get(r,1),x2=m.get(r,2),y2=m.get(r,3);
                if(Math.max(Math.max(Math.abs(x1),Math.abs(y1)),Math.max(Math.abs(x2),Math.abs(y2)))<=2.0f){x1*=g.inputWidth();x2*=g.inputWidth();y1*=g.inputHeight();y2*=g.inputHeight();}
                x1=(x1-g.padX())/g.scale();x2=(x2-g.padX())/g.scale();y1=(y1-g.padY())/g.scale();y2=(y2-g.padY())/g.scale();
                x1=clamp(x1,0,g.originalWidth()-1);y1=clamp(y1,0,g.originalHeight()-1);x2=clamp(x2,0,g.originalWidth());y2=clamp(y2,0,g.originalHeight());if(x2-x1>=1&&y2-y1>=1)raw.add(new Candidate(x1,y1,x2,y2,score,cls));
            }
        } else {
            boolean objectness=cfg.hasObjectness()!=null?cfg.hasObjectness():autoObjectness(f);
            int classStart=objectness?5:4;
            if(classStart>=f)throw new IllegalArgumentException("YOLO output has no classes: features="+f);
            int classes=f-classStart;
            for(int r=0;r<n;r++){
                float cx=m.get(r,0),cy=m.get(r,1),w=m.get(r,2),h=m.get(r,3);
                if(!Float.isFinite(cx)||!Float.isFinite(cy)||!Float.isFinite(w)||!Float.isFinite(h)||w<=0||h<=0)continue;
                float obj=objectness?prob(m.get(r,4)):1f; if(obj<=0)continue;
                int best=-1;float bestP=0;
                for(int c=0;c<classes;c++){float p=prob(m.get(r,classStart+c));float score=obj*p;if(score>bestP){bestP=score;best=c;}}
                if(best<0||bestP<cfg.confidenceThreshold()||!cfg.vehicleClassIds().contains(best))continue;
                if(Math.max(Math.max(Math.abs(cx),Math.abs(cy)),Math.max(Math.abs(w),Math.abs(h)))<=2.0f){cx*=g.inputWidth();w*=g.inputWidth();cy*=g.inputHeight();h*=g.inputHeight();}
                float x1=(cx-w*0.5f-g.padX())/g.scale(),y1=(cy-h*0.5f-g.padY())/g.scale(),x2=(cx+w*0.5f-g.padX())/g.scale(),y2=(cy+h*0.5f-g.padY())/g.scale();
                x1=clamp(x1,0,g.originalWidth()-1);y1=clamp(y1,0,g.originalHeight()-1);x2=clamp(x2,0,g.originalWidth());y2=clamp(y2,0,g.originalHeight());if(x2-x1<1||y2-y1<1)continue;
                raw.add(new Candidate(x1,y1,x2,y2,bestP,best));
            }
        }
        raw.sort(Comparator.comparingDouble((Candidate c)->c.confidence).reversed());
        List<Candidate> kept=new ArrayList<>();
        for(Candidate c:raw){boolean suppress=false;for(Candidate k:kept){if(c.classId==k.classId&&iou(c,k)>cfg.nmsIouThreshold()){suppress=true;break;}}if(!suppress)kept.add(c);}

        // V6.32.0: COCO may label the same large road vehicle as car/bus/truck.
        // Suppress only inside the configurable motor-body group, leaving bicycle/
        // motorcycle overlap untouched because those can legitimately overlap cars.
        boolean crossClass=Boolean.parseBoolean(System.getProperty("kai.vehicle.detector.crossClassNms","true"));
        if(crossClass && kept.size()>1){
            float crossIou=propertyFloat("kai.vehicle.detector.crossClassNmsIou",0.70f,0f,1f);
            Set<Integer> group=parseClassIds(System.getProperty("kai.vehicle.detector.crossClassNmsIds","2,5,7"));
            List<Candidate> merged=new ArrayList<>(kept.size());
            for(Candidate c:kept){
                boolean suppress=false;
                if(group.contains(c.classId)) for(Candidate k:merged){
                    if(group.contains(k.classId) && iou(c,k)>crossIou){suppress=true;break;}
                }
                if(!suppress)merged.add(c);
            }
            kept=merged;
        }
        List<KAIVehicleDetection> out=new ArrayList<>(kept.size());
        for(Candidate c:kept){int x=Math.max(0,Math.round(c.x1)),y=Math.max(0,Math.round(c.y1));int x2=Math.min(g.originalWidth(),Math.round(c.x2)),y2=Math.min(g.originalHeight(),Math.round(c.y2));if(x2>x&&y2>y)out.add(new KAIVehicleDetection(x,y,x2-x,y2-y,Math.min(1f,c.confidence),c.classId,cocoName(c.classId)));}
        return List.copyOf(out);
    }

    private record Matrix(int rows,int features,float[] d,boolean transposed){float get(int r,int f){return transposed?d[f*rows+r]:d[r*features+f];}}
    private static Matrix matrix(int[] s,float[]d){
        if(s.length==3&&s[0]==1){int a=s[1],b=s[2];if(a<=256&&b>a)return new Matrix(b,a,d,true);return new Matrix(a,b,d,false);}
        if(s.length==2){int a=s[0],b=s[1];if(a<=256&&b>a)return new Matrix(b,a,d,true);return new Matrix(a,b,d,false);}
        throw new IllegalArgumentException("Unsupported YOLO output shape="+Arrays.toString(s));
    }
    private static KAIYoloOnnxModel.Tensor selectDetectionTensor(Map<String,KAIYoloOnnxModel.Tensor> outputs){
        KAIYoloOnnxModel.Tensor best=null;long bestRows=-1;
        for(var e:outputs.entrySet()){int[]s=e.getValue().shape();if(s.length!=2&&s.length!=3)continue;int a=s[s.length-2],b=s[s.length-1];int min=Math.min(a,b),max=Math.max(a,b);if(min<5||min>256||max<10)continue;if(max>bestRows){best=e.getValue();bestRows=max;}}
        return best;
    }
    private static String describe(Map<String,KAIYoloOnnxModel.Tensor> outputs){StringBuilder b=new StringBuilder();for(var e:outputs.entrySet()){if(b.length()>0)b.append(',');b.append(e.getKey()).append('=').append(Arrays.toString(e.getValue().shape()));}return b.toString();}
    private static boolean autoObjectness(int features){return features==85||features==6||features==7||(features>5&&(features-5)==80);}
    private static boolean looksLikeNms6(Matrix m){int seen=0,integerClass=0;for(int r=0;r<m.rows&&seen<32;r++){float score=m.get(r,4),c=m.get(r,5);if(!Float.isFinite(score)||score<=0)continue;seen++;if(Float.isFinite(c)&&c>=0&&c<=1000&&Math.abs(c-Math.rint(c))<1e-4)integerClass++;}return seen>0&&integerClass*4>=seen*3;}
    private static float prob(float v){if(!Float.isFinite(v))return 0;if(v>=0&&v<=1)return v;return (float)(1.0/(1.0+Math.exp(-v)));}
    private static float iou(Candidate a,Candidate b){float x1=Math.max(a.x1,b.x1),y1=Math.max(a.y1,b.y1),x2=Math.min(a.x2,b.x2),y2=Math.min(a.y2,b.y2);float iw=Math.max(0,x2-x1),ih=Math.max(0,y2-y1),inter=iw*ih;if(inter<=0)return 0;float aa=(a.x2-a.x1)*(a.y2-a.y1),bb=(b.x2-b.x1)*(b.y2-b.y1);return inter/Math.max(1e-9f,aa+bb-inter);}
    private static float clamp(float v,float lo,float hi){return Math.max(lo,Math.min(hi,v));}
    private static Set<Integer> defaultVehicleClassIds(){return Set.of(1,2,3,5,7);}
    private static Set<Integer> parseClassIds(String s){LinkedHashSet<Integer>r=new LinkedHashSet<>();for(String q:s.split(",")){try{r.add(Integer.parseInt(q.trim()));}catch(Exception ignored){}}return r.isEmpty()?defaultVehicleClassIds():r;}
    private static Boolean parseObjectness(String s){if(s==null||s.equalsIgnoreCase("auto"))return null;return Boolean.parseBoolean(s);}
    private static float propertyFloat(String key,float def,float lo,float hi){try{float v=Float.parseFloat(System.getProperty(key,Float.toString(def)));return Float.isFinite(v)?Math.max(lo,Math.min(hi,v)):def;}catch(Exception e){return def;}}
    public static String cocoName(int id){return switch(id){case 0->"person";case 1->"bicycle";case 2->"car";case 3->"motorcycle";case 4->"airplane";case 5->"bus";case 6->"train";case 7->"truck";case 8->"boat";default->"class-"+id;};}
}
