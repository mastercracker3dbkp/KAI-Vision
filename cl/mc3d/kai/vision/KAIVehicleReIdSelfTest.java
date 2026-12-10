package cl.mc3d.kai.vision;

import java.awt.image.BufferedImage;

public final class KAIVehicleReIdSelfTest {
    public static void main(String[] args){
        float a=KAIVehicleReIdModel.cosine(new float[]{1,0,0},new float[]{1,0,0});
        float b=KAIVehicleReIdModel.cosine(new float[]{1,0,0},new float[]{0,1,0});
        if(Math.abs(a-1)>1e-6||Math.abs(b)>1e-6)throw new AssertionError("cosine");
        BufferedImage im=new BufferedImage(2,2,BufferedImage.TYPE_INT_RGB);im.setRGB(0,0,0x00ff0000);
        float[]p=KAIVehicleReIdOnnxModel.preprocess(im,2,2,new float[]{0,0,0},new float[]{1,1,1},false);
        if(p[0]!=255f)throw new AssertionError("RGB preprocess red="+p[0]);
        System.out.println("[KAI-VEHICLE-REID-SELFTEST] PASS cosineSame="+a+" cosineOrthogonal="+b+" preprocess=RGB");
    }
}
