package cl.mc3d.kai.vision;

import java.util.*;

public final class KAIYoloVehicleDecoderSelfTest {
    public static void main(String[]args){
        // YOLOv8-like [1,84,4]: 4 boxes, 80 class probabilities. Two overlapping cars must NMS to one.
        int rows=300,features=84;float[]d=new float[features*rows];
        putT(d,rows,0,0,320);putT(d,rows,0,1,320);putT(d,rows,0,2,200);putT(d,rows,0,3,100);putT(d,rows,0,4+2,.95f);
        putT(d,rows,1,0,325);putT(d,rows,1,1,321);putT(d,rows,1,2,198);putT(d,rows,1,3,99);putT(d,rows,1,4+2,.90f);
        putT(d,rows,2,0,100);putT(d,rows,2,1,100);putT(d,rows,2,2,60);putT(d,rows,2,3,40);putT(d,rows,2,4+0,.99f); // person filtered
        putT(d,rows,3,0,500);putT(d,rows,3,1,300);putT(d,rows,3,2,120);putT(d,rows,3,3,80);putT(d,rows,3,4+7,.88f); // truck
        var t=new KAIYoloOnnxModel.Tensor(new int[]{1,features,rows},d);var g=new KAIYoloVehicleDecoder.Geometry(640,640,640,640,1,0,0);var out=KAIYoloVehicleDecoder.decode(Map.of("output0",t),g,KAIYoloVehicleDecoder.Config.defaults());
        if(out.size()!=2)throw new AssertionError("expected 2 vehicles got "+out);if(!out.get(0).className().equals("car"))throw new AssertionError(out);if(!out.get(1).className().equals("truck"))throw new AssertionError(out);
        // YOLOv5-like [1,N,85], objectness * class probability.
        int n5=300,f5=85;float[]v5=new float[n5*f5];v5[0*f5]=160;v5[0*f5+1]=160;v5[0*f5+2]=80;v5[0*f5+3]=60;v5[0*f5+4]=.9f;v5[0*f5+5+5]=.8f; // bus => .72
        var o5=KAIYoloVehicleDecoder.decode(Map.of("output",new KAIYoloOnnxModel.Tensor(new int[]{1,n5,f5},v5)),g,KAIYoloVehicleDecoder.Config.defaults());
        if(o5.size()!=1||!o5.get(0).className().equals("bus")||Math.abs(o5.get(0).confidence()-.72f)>.001f)throw new AssertionError(o5);
        float[]n6=new float[300*6];n6[0]=10;n6[1]=20;n6[2]=110;n6[3]=120;n6[4]=.77f;n6[5]=2;
        var o6=KAIYoloVehicleDecoder.decode(Map.of("nms",new KAIYoloOnnxModel.Tensor(new int[]{1,300,6},n6)),g,KAIYoloVehicleDecoder.Config.defaults());
        if(o6.size()!=1||!o6.get(0).className().equals("car")||o6.get(0).x()!=10||o6.get(0).width()!=100)throw new AssertionError(o6);
        System.out.println("[KAI-YOLO-VEHICLE-DECODER-SELFTEST] PASS v8Detections="+out.size()+" v5Detections="+o5.size()+" nms6="+o6.size()+" first="+out.get(0)+" second="+out.get(1)+" version=V6.32.0");
    }
    private static void putT(float[]d,int rows,int row,int feat,float v){d[feat*rows+row]=v;}
}
