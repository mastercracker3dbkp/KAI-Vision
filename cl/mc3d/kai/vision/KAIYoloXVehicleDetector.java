package cl.mc3d.kai.vision;

import java.awt.*;
import java.awt.image.BufferedImage;
import java.util.*;

/** Official YOLOX-compatible preprocessing + raw grid/stride postprocessing. */
public final class KAIYoloXVehicleDetector implements KAIVehicleDetector, AutoCloseable {
    private final KAIYoloOnnxModel model;
    private final int inputWidth,inputHeight;
    private final KAIYoloVehicleDecoder.Config config;

    public KAIYoloXVehicleDetector(KAIYoloOnnxModel model){
        this(model,size("kai.vehicle.detector.inputWidth",640),size("kai.vehicle.detector.inputHeight",640),KAIYoloVehicleDecoder.Config.defaults());
    }
    public KAIYoloXVehicleDetector(KAIYoloOnnxModel model,int inputWidth,int inputHeight,KAIYoloVehicleDecoder.Config config){
        this.model=Objects.requireNonNull(model); if(inputWidth<=0||inputHeight<=0)throw new IllegalArgumentException("input size");
        this.inputWidth=inputWidth;this.inputHeight=inputHeight;this.config=Objects.requireNonNull(config);
    }

    @Override public Result detect(BufferedImage image){
        Objects.requireNonNull(image,"image"); long t0=System.nanoTime(); Pre p=preprocess(image,inputWidth,inputHeight); double preMs=(System.nanoTime()-t0)/1e6;
        KAIYoloOnnxModel.Run run=model.run(p.nchw(),inputWidth,inputHeight);
        long td=System.nanoTime();
        KAIYoloVehicleDecoder.Geometry g=new KAIYoloVehicleDecoder.Geometry(image.getWidth(),image.getHeight(),inputWidth,inputHeight,p.scale(),0,0);
        var detections=KAIYoloXVehicleDecoder.decode(run.outputs(),g,config); double decodeMs=(System.nanoTime()-td)/1e6;
        return new Result(detections,preMs,run.inferenceMs(),decodeMs,"YOLOX/"+run.backend(),inputWidth,inputHeight);
    }
    @Override public String backendId(){return "YOLOX/"+model.backendId();}
    public KAIYoloOnnxModel model(){return model;}
    @Override public void close(){model.close();}

    record Pre(float[] nchw,float scale) { }
    static Pre preprocess(BufferedImage src,int iw,int ih){
        float scale=Math.min(iw/(float)src.getWidth(),ih/(float)src.getHeight());
        int rw=Math.max(1,(int)(src.getWidth()*scale)),rh=Math.max(1,(int)(src.getHeight()*scale));
        BufferedImage canvas=new BufferedImage(iw,ih,BufferedImage.TYPE_INT_RGB); Graphics2D g=canvas.createGraphics();
        try{
            g.setColor(new Color(114,114,114));g.fillRect(0,0,iw,ih);
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            // Official YOLOX preproc places the resized image at the top-left, not centered.
            g.drawImage(src,0,0,rw,rh,null);
        }finally{g.dispose();}
        int plane=iw*ih;float[] out=new float[3*plane];int[] rgb=canvas.getRGB(0,0,iw,ih,null,0,iw);
        for(int i=0;i<rgb.length;i++){
            int v=rgb[i];
            // Official OpenCV path is BGR float32, standard (legacy=false) has no /255 normalization.
            out[i]=(v&255);out[plane+i]=((v>>>8)&255);out[2*plane+i]=((v>>>16)&255);
        }
        return new Pre(out,scale);
    }
    private static int size(String k,int d){return Math.max(64,Integer.getInteger(k,d));}
}
