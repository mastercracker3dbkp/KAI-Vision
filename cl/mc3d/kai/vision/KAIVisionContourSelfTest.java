package cl.mc3d.kai.vision;

import java.awt.image.BufferedImage;

/** A dark rectangle keeps its outline, and the head frame turns pixels into millimetres. */
public final class KAIVisionContourSelfTest {
    public static void main(String[] args){
        BufferedImage image=new BufferedImage(40,30,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<30;y++)for(int x=0;x<40;x++)image.setRGB(x,y,0xFFFFFF);
        for(int y=6;y<22;y++)for(int x=8;x<28;x++)image.setRGB(x,y,0x101010);
        var polygon=KAIVisionContour.trace(image);
        double minX=1e9,minY=1e9,maxX=-1e9,maxY=-1e9;
        double[] xy=polygon.xy();
        for(int i=0;i<xy.length;i+=2){
            minX=Math.min(minX,xy[i]);maxX=Math.max(maxX,xy[i]);
            minY=Math.min(minY,xy[i+1]);maxY=Math.max(maxY,xy[i+1]);
        }
        if(Math.abs(minX-8)>1.5||Math.abs(maxX-27)>1.5||Math.abs(minY-6)>1.5||Math.abs(maxY-21)>1.5)
            throw new AssertionError("rectángulo "+minX+","+minY+" "+maxX+","+maxY);
        BufferedImage elbow=new BufferedImage(24,24,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<24;y++)for(int x=0;x<24;x++)elbow.setRGB(x,y,0xFFFFFF);
        for(int x=4;x<16;x++)elbow.setRGB(x,4,0x000000);
        for(int y=4;y<18;y++)elbow.setRGB(4,y,0x000000);
        double[] bend=KAIVisionContour.trace(elbow).xy();
        double lowMax=0;
        for(int i=0;i<bend.length;i+=2)if(bend[i+1]>8)lowMax=Math.max(lowMax,bend[i]);
        if(lowMax>6)throw new AssertionError("el codo se volvió un rectángulo "+lowMax);
        double[] mm=KAIVisionContour.toMillimetres(new double[]{50,40,60,40,60,50,50,50},100,80,100,200,10,-4,0.2);
        if(Math.abs(mm[0]-110)>1e-6||Math.abs(mm[1]-196)>1e-6)
            throw new AssertionError("centro "+mm[0]+","+mm[1]);
        if(Math.abs(mm[4]-112)>1e-9||Math.abs(mm[5]-194)>1e-9)throw new AssertionError("eje Y");
        BufferedImage blank=new BufferedImage(20,20,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<20;y++)for(int x=0;x<20;x++)blank.setRGB(x,y,0xFFFFFF);
        boolean empty=false;
        try{KAIVisionContour.trace(blank);}
        catch(IllegalArgumentException expected){empty=true;}
        if(!empty)throw new AssertionError("foto vacía");
        System.out.println("KAIVisionContourSelfTest PASS");
    }
}
