package cl.mc3d.kai.vision;

import java.util.*;

public final class KAIYoloXVehicleDecoderSelfTest {
    public static void main(String[] args){
        int rows=80*80+40*40+20*20, f=85;float[]d=new float[rows*f];
        // stride-8, grid x=10,y=20 => row=20*80+10. raw xy=.5,.5; box 32x16; car class=2.
        int r=20*80+10,b=r*f;d[b]=.5f;d[b+1]=.5f;d[b+2]=(float)Math.log(4);d[b+3]=(float)Math.log(2);d[b+4]=.95f;d[b+5+2]=.9f;
        // Same physical box one cell to the right, but classified as truck.  The
        // V6.32.0 motor-body cross-class NMS must retain only the stronger car.
        int r2=20*80+11,b2=r2*f;d[b2]=-.5f;d[b2+1]=.5f;d[b2+2]=(float)Math.log(4);d[b2+3]=(float)Math.log(2);d[b2+4]=.90f;d[b2+5+7]=.95f;
        var out=Map.of("output",new KAIYoloOnnxModel.Tensor(new int[]{1,rows,f},d));
        var g=new KAIYoloVehicleDecoder.Geometry(640,640,640,640,1,0,0);
        var cfg=new KAIYoloVehicleDecoder.Config(.25f,.45f,Set.of(2,7),true);
        var x=KAIYoloXVehicleDecoder.decode(out,g,cfg);
        if(x.size()!=1)throw new AssertionError("cross-class detections="+x);
        var q=x.get(0);if(q.x()!=68||q.y()!=156||q.width()!=32||q.height()!=16||q.classId()!=2)throw new AssertionError("bbox="+q);
        java.awt.image.BufferedImage im=new java.awt.image.BufferedImage(2,1,java.awt.image.BufferedImage.TYPE_INT_RGB);im.setRGB(0,0,0x00ff0000);im.setRGB(1,0,0x000000ff);
        var pre=KAIYoloXVehicleDetector.preprocess(im,4,4);float[]n=pre.nchw();int plane=16;
        if(n[0]!=0f||n[plane]!=0f||n[2*plane]!=255f)throw new AssertionError("YOLOX BGR raw preprocess");
        // Source aspect 2:1 into 4x4 => resized 4x2 at top; bottom padding must remain 114.
        if(n[3*4]!=114f||n[plane+3*4]!=114f||n[2*plane+3*4]!=114f)throw new AssertionError("YOLOX top-left padding");
        System.out.println("[KAI-YOLOX-SELFTEST] PASS rows="+rows+" bbox="+q.x()+","+q.y()+","+q.width()+","+q.height()+" crossClassNms=car>truck preprocess=BGR_RAW_TOPLEFT_PAD114 version=V6.32.0");
    }
}
