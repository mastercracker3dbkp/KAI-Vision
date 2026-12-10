package cl.mc3d.kai.vision;

import java.awt.*;
import java.awt.image.BufferedImage;
import java.util.*;

/** Native KAI YOLO vehicle detector. No Python, OpenCV DNN, or ONNX Runtime. */
public final class KAIYoloVehicleDetector implements KAIVehicleDetector, AutoCloseable {
    private final KAIYoloOnnxModel model;
    private final int inputWidth,inputHeight;
    private final KAIYoloVehicleDecoder.Config config;

    public KAIYoloVehicleDetector(KAIYoloOnnxModel model){this(model,inputSize("kai.vehicle.detector.inputWidth",640),inputSize("kai.vehicle.detector.inputHeight",640),KAIYoloVehicleDecoder.Config.defaults());}
    public KAIYoloVehicleDetector(KAIYoloOnnxModel model,int inputWidth,int inputHeight,KAIYoloVehicleDecoder.Config config){this.model=Objects.requireNonNull(model);if(inputWidth<=0||inputHeight<=0)throw new IllegalArgumentException("input size");this.inputWidth=inputWidth;this.inputHeight=inputHeight;this.config=Objects.requireNonNull(config);}

    @Override public Result detect(BufferedImage image){
        Objects.requireNonNull(image,"image");long t0=System.nanoTime();Letterbox lb=preprocess(image,inputWidth,inputHeight);double pre=(System.nanoTime()-t0)/1e6;
        KAIYoloOnnxModel.Run run=model.run(lb.nchw,inputWidth,inputHeight);
        long td=System.nanoTime();KAIYoloVehicleDecoder.Geometry g=new KAIYoloVehicleDecoder.Geometry(image.getWidth(),image.getHeight(),inputWidth,inputHeight,lb.scale,lb.padX,lb.padY);var detections=KAIYoloVehicleDecoder.decode(run.outputs(),g,config);double dec=(System.nanoTime()-td)/1e6;
        return new Result(detections,pre,run.inferenceMs(),dec,run.backend(),inputWidth,inputHeight);
    }
    @Override public String backendId(){return model.backendId();}
    public KAIYoloOnnxModel model(){return model;}
    public KAIYoloVehicleDecoder.Config config(){return config;}
    @Override public void close(){model.close();}

    private record Letterbox(float[] nchw,float scale,float padX,float padY){}
    private static Letterbox preprocess(BufferedImage src,int iw,int ih){
        float scale=Math.min(iw/(float)src.getWidth(),ih/(float)src.getHeight());int rw=Math.max(1,Math.round(src.getWidth()*scale)),rh=Math.max(1,Math.round(src.getHeight()*scale));float px=(iw-rw)/2f,py=(ih-rh)/2f;
        BufferedImage canvas=new BufferedImage(iw,ih,BufferedImage.TYPE_INT_RGB);Graphics2D g=canvas.createGraphics();try{g.setColor(new Color(114,114,114));g.fillRect(0,0,iw,ih);g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR);g.drawImage(src,Math.round(px),Math.round(py),rw,rh,null);}finally{g.dispose();}
        int plane=iw*ih;float[]out=new float[3*plane];int[]rgb=canvas.getRGB(0,0,iw,ih,null,0,iw);for(int i=0;i<rgb.length;i++){int v=rgb[i];out[i]=((v>>>16)&255)/255f;out[plane+i]=((v>>>8)&255)/255f;out[2*plane+i]=(v&255)/255f;}
        return new Letterbox(out,scale,Math.round(px),Math.round(py));
    }
    private static int inputSize(String key,int d){return Math.max(64,Integer.getInteger(key,d));}
}
