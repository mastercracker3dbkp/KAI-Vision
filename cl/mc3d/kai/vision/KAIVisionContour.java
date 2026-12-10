package cl.mc3d.kai.vision;

import java.awt.image.BufferedImage;
import java.util.ArrayList;

/** Outer contour of the largest dark shape in one high-contrast photo. Pure Java. */
public final class KAIVisionContour {
    private static final int[] DX={1,1,0,-1,-1,-1,0,1};
    private static final int[] DY={0,1,1,1,0,-1,-1,-1};
    private KAIVisionContour(){}
    public record Polygon(double[] xy){
        public Polygon{
            if(xy==null||xy.length<8||(xy.length&1)!=0)throw new IllegalArgumentException("Contorno demasiado corto");
            xy=xy.clone();
        }
        public double[] xy(){return xy.clone();}
        public int points(){return xy.length/2;}
    }
    public static Polygon trace(BufferedImage image){
        return trace(image,140);
    }
    public static Polygon trace(BufferedImage image,int darkThreshold){
        if(image==null)throw new IllegalArgumentException("Falta la foto");
        int w=image.getWidth(),h=image.getHeight();
        if(w<8||h<8||w>4000||h>4000||(long)w*h>2_000_000L)
            throw new IllegalArgumentException("La foto queda fuera de 8 a 4000 px");
        if(darkThreshold<1||darkThreshold>254)throw new IllegalArgumentException("Umbral de contraste inválido");
        boolean[] dark=new boolean[w*h];
        for(int y=0;y<h;y++)for(int x=0;x<w;x++)dark[y*w+x]=luminance(image.getRGB(x,y))<darkThreshold;
        int[] label=new int[w*h];
        int chosen=largestInterior(dark,label,w,h);
        if(chosen==0)throw new IllegalArgumentException("No hay una pieza oscura con contraste");
        int area=0;
        for(int value:label)if(value==chosen)area++;
        if(area>w*h*0.85)throw new IllegalArgumentException("La pieza oscura ocupa toda la foto");
        double[] raw=boundary(label,chosen,w,h);
        double[] simple=simplify(raw,1.25);
        if(simple.length<8)throw new IllegalArgumentException("El contorno no cierra una pieza");
        return new Polygon(simple);
    }
    /** Pixel +Y goes toward machine −Y. The center of the photo is the beam plus the camera offset. */
    public static double[] toMillimetres(double[] pixelXY,int widthPx,int heightPx,
                                         double headX,double headY,double offsetX,double offsetY,double mmPerPixel){
        if(pixelXY==null||pixelXY.length<8||(pixelXY.length&1)!=0)throw new IllegalArgumentException("Contorno inválido");
        if(widthPx<8||heightPx<8)throw new IllegalArgumentException("Foto inválida");
        if(!finite(mmPerPixel,0.002,2)||!finite(offsetX,-300,300)||!finite(offsetY,-300,300)
            ||!finite(headX,-100,4000)||!finite(headY,-100,4000))
            throw new IllegalArgumentException("La escala o la posición del cabezal no sirven");
        double centerX=headX+offsetX,centerY=headY+offsetY;
        double[] out=new double[pixelXY.length];
        for(int i=0;i<pixelXY.length;i+=2){
            out[i]=centerX+(pixelXY[i]-widthPx/2.0)*mmPerPixel;
            out[i+1]=centerY-(pixelXY[i+1]-heightPx/2.0)*mmPerPixel;
        }
        return out;
    }
    private static int largestInterior(boolean[] dark,int[] label,int w,int h){
        int next=1,best=0,bestArea=0,bestFree=0,bestFreeArea=0;
        int[] stack=new int[w*h];
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int at=y*w+x;
            if(!dark[at]||label[at]!=0)continue;
            int id=next++,area=0,top=0;
            boolean border=false;
            label[at]=id;stack[top++]=at;
            while(top>0){
                int p=stack[--top];
                int px=p%w,py=p/w;
                area++;
                if(px==0||py==0||px==w-1||py==h-1)border=true;
                for(int d=0;d<8;d++){
                    int nx=px+DX[d],ny=py+DY[d];
                    if(nx<0||ny<0||nx>=w||ny>=h)continue;
                    int n=ny*w+nx;
                    if(dark[n]&&label[n]==0){label[n]=id;stack[top++]=n;}
                }
            }
            if(area>bestArea){bestArea=area;best=id;}
            if(!border&&area>bestFreeArea){bestFreeArea=area;bestFree=id;}
        }
        int chosen=bestFreeArea>=16?bestFree:bestArea>=16?best:0;
        return chosen;
    }
    private static double[] boundary(int[] label,int id,int w,int h){
        int sx=-1,sy=-1;
        for(int y=0;y<h&&sx<0;y++)for(int x=0;x<w;x++)if(label[y*w+x]==id){sx=x;sy=y;break;}
        var points=new ArrayList<double[]>();
        points.add(new double[]{sx,sy});
        int cx=sx,cy=sy,back=4,guard=0,limit=w*h*2;
        while(guard++<limit){
            int found=-1;
            for(int i=0;i<8;i++){
                int dir=(back+1+i)&7;
                int nx=cx+DX[dir],ny=cy+DY[dir];
                if(nx>=0&&ny>=0&&nx<w&&ny<h&&label[ny*w+nx]==id){found=dir;break;}
            }
            if(found<0)break;
            cx+=DX[found];cy+=DY[found];
            back=(found+4)&7;
            if(cx==sx&&cy==sy)break;
            points.add(new double[]{cx,cy});
        }
        if(points.size()<4)throw new IllegalArgumentException("El contorno no cierra una pieza");
        double[] xy=new double[points.size()*2];
        for(int i=0;i<points.size();i++){xy[i*2]=points.get(i)[0];xy[i*2+1]=points.get(i)[1];}
        return xy;
    }
    static double[] simplify(double[] xy,double epsilon){
        if(epsilon<=0)throw new IllegalArgumentException("Tolerancia inválida");
        var keep=new boolean[xy.length/2];
        keep[0]=true;keep[keep.length-1]=true;
        mark(xy,0,keep.length-1,epsilon,keep);
        var out=new ArrayList<double[]>();
        for(int i=0;i<keep.length;i++)if(keep[i])out.add(new double[]{xy[i*2],xy[i*2+1]});
        while(out.size()>800){
            epsilon*=1.6;
            keep=new boolean[xy.length/2];
            keep[0]=true;keep[keep.length-1]=true;
            mark(xy,0,keep.length-1,epsilon,keep);
            out.clear();
            for(int i=0;i<keep.length;i++)if(keep[i])out.add(new double[]{xy[i*2],xy[i*2+1]});
        }
        double[] flat=new double[out.size()*2];
        for(int i=0;i<out.size();i++){flat[i*2]=out.get(i)[0];flat[i*2+1]=out.get(i)[1];}
        return flat;
    }
    private static void mark(double[] xy,int from,int to,double epsilon,boolean[] keep){
        if(to<=from+1)return;
        double ax=xy[from*2],ay=xy[from*2+1],bx=xy[to*2],by=xy[to*2+1];
        double max=0;int at=-1;
        for(int i=from+1;i<to;i++){
            double distance=distance(ax,ay,bx,by,xy[i*2],xy[i*2+1]);
            if(distance>max){max=distance;at=i;}
        }
        if(at>=0&&max>epsilon){keep[at]=true;mark(xy,from,at,epsilon,keep);mark(xy,at,to,epsilon,keep);}
    }
    private static double distance(double ax,double ay,double bx,double by,double px,double py){
        double dx=bx-ax,dy=by-ay,len=dx*dx+dy*dy;
        if(len<1e-12)return Math.hypot(px-ax,py-ay);
        double t=Math.max(0,Math.min(1,((px-ax)*dx+(py-ay)*dy)/len));
        return Math.hypot(px-(ax+t*dx),py-(ay+t*dy));
    }
    private static int luminance(int rgb){
        int r=(rgb>>>16)&255,g=(rgb>>>8)&255,b=rgb&255;
        return (r*30+g*59+b*11)/100;
    }
    private static boolean finite(double value,double low,double high){
        return Double.isFinite(value)&&value>=low&&value<=high;
    }
}
