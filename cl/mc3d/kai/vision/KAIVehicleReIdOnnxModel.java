package cl.mc3d.kai.vision;

import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.*;

/**
 * Vehicle Re-ID ONNX adapter over KAI's native Java vision graph executor.
 * No third-party weights are bundled. Defaults are FastReID/VeRi-compatible and configurable.
 */
public final class KAIVehicleReIdOnnxModel implements KAIVehicleReIdModel {
    private final KAIYoloOnnxModel graph;
    private final int width,height;
    private final float[] mean,std;
    private final boolean bgr;

    private KAIVehicleReIdOnnxModel(KAIYoloOnnxModel graph,int width,int height,float[]mean,float[]std,boolean bgr){
        this.graph=Objects.requireNonNull(graph);this.width=width;this.height=height;this.mean=mean.clone();this.std=std.clone();this.bgr=bgr;
    }
    public static KAIVehicleReIdOnnxModel load(Path path) throws IOException {
        int w=Math.max(32,Integer.getInteger("kai.vehicle.reid.inputWidth",256));
        int h=Math.max(32,Integer.getInteger("kai.vehicle.reid.inputHeight",256));
        float[] mean=parse3(System.getProperty("kai.vehicle.reid.mean","123.675,116.28,103.53"));
        float[] std=parse3(System.getProperty("kai.vehicle.reid.std","58.395,57.12,57.375"));
        for(float x:std)if(x==0)throw new IllegalArgumentException("Vehicle Re-ID std must be non-zero");
        boolean bgr=System.getProperty("kai.vehicle.reid.channelOrder","RGB").equalsIgnoreCase("BGR");
        KAIYoloOnnxModel graph=KAIYoloOnnxModel.load(path);
        System.out.printf(Locale.ROOT,"[KAI-VEHICLE-REID-ONNX] READY path=%s input=%dx%d channelOrder=%s mean=%s std=%s graph=%s%n",
                path.toAbsolutePath(),w,h,bgr?"BGR":"RGB",Arrays.toString(mean),Arrays.toString(std),graph.summary());
        return new KAIVehicleReIdOnnxModel(graph,w,h,mean,std,bgr);
    }
    public Path path(){return graph.path();}
    public String summary(){return "VehicleReID input="+width+"x"+height+" order="+(bgr?"BGR":"RGB")+" "+graph.summary();}
    public KAIVehicleReIdModel.Embedding embed(BufferedImage image){
        long t0=System.nanoTime();float[] input=preprocess(image,width,height,mean,std,bgr);double pre=(System.nanoTime()-t0)/1e6;
        KAIYoloOnnxModel.Run run=graph.run(input,width,height);
        KAIYoloOnnxModel.Tensor out=selectEmbedding(run.outputs());float[] v=out.data();l2Normalize(v);
        return new KAIVehicleReIdModel.Embedding(v,pre,run.inferenceMs(),remapBackend(run.backend()));
    }
    static float[] preprocess(BufferedImage src,int w,int h,float[]mean,float[]std,boolean bgr){
        BufferedImage resized=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);Graphics2D g=resized.createGraphics();
        try{g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR);g.drawImage(src,0,0,w,h,null);}finally{g.dispose();}
        int[]rgb=resized.getRGB(0,0,w,h,null,0,w);int plane=w*h;float[]o=new float[3*plane];
        for(int i=0;i<rgb.length;i++){
            int p=rgb[i],r=(p>>>16)&255,gr=(p>>>8)&255,b=p&255;
            int c0=bgr?b:r,c1=gr,c2=bgr?r:b;
            o[i]=(c0-mean[0])/std[0];o[plane+i]=(c1-mean[1])/std[1];o[2*plane+i]=(c2-mean[2])/std[2];
        }
        return o;
    }
    private static KAIYoloOnnxModel.Tensor selectEmbedding(Map<String,KAIYoloOnnxModel.Tensor> outputs){
        KAIYoloOnnxModel.Tensor best=null;long bestScore=Long.MIN_VALUE;
        for(var e:outputs.entrySet()){
            int[]s=e.getValue().shape();long n=e.getValue().data().length;
            // Prefer compact rank-2/rank-4 feature outputs, not spatial maps/classification tensors.
            long score=(s.length==2?1_000_000L:0)+(s.length==4&&s[2]==1&&s[3]==1?900_000L:0)-Math.abs(n-2048);
            if(n>=16&&n<=16384&&score>bestScore){best=e.getValue();bestScore=score;}
        }
        if(best==null)throw new IllegalArgumentException("No plausible Vehicle Re-ID embedding output: "+outputs.keySet());
        return best;
    }
    public static float cosine(float[]a,float[]b){return KAIVehicleReIdModel.cosine(a,b);}
    private static void l2Normalize(float[]v){KAIVehicleReIdModel.l2Normalize(v);}
    private static float[] parse3(String s){String[]p=s.split(",");if(p.length!=3)throw new IllegalArgumentException("expected 3 floats: "+s);float[]r=new float[3];for(int i=0;i<3;i++)r[i]=Float.parseFloat(p[i].trim());return r;}
    private static String remapBackend(String b){return b.replace("KAI_NATIVE_YOLO_ONNX","KAI_NATIVE_VEHICLE_REID_ONNX");}
    @Override public void close(){graph.close();}
}
