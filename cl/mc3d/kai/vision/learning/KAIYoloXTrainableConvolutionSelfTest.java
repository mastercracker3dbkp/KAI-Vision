package cl.mc3d.kai.vision.learning;

import java.util.Arrays;
import static cl.mc3d.kai.vision.learning.KAIYoloXTrainableConvolution.*;

public final class KAIYoloXTrainableConvolutionSelfTest {
    private static int checks;
    private static void yes(boolean b){checks++;if(!b)throw new AssertionError("Conv check "+checks);}
    private static void near(double x,double y,double tolerance){yes(Double.isFinite(x)&&Math.abs(x-y)<=tolerance);}
    private static Tensor tensor(int n,int c,int h,int w,float... values){return new Tensor(n,c,h,w,values);}
    public static void main(String[] args){
        // Group=1, asymmetrical padding and 2x2 filters; finite differences for all derivatives.
        Spec spec=new Spec(1,1,2,2,1,1,1,0,0,1,1,1,1);
        float[] x={1,2,3,4,5,6,7,8,9},w={.2f,-.1f,.3f,.15f},b={.05f};
        var src=tensor(1,1,3,3,x);var pass=forward(spec,src,w,b);
        var out=pass.output();yes(out.h()==3&&out.w()==3);
        float[] dy=new float[out.data().length];Arrays.fill(dy,1f);
        var g=pass.backward(tensor(1,1,out.h(),out.w(),dy));
        double eps=1e-3;
        for(int i=0;i<x.length;i++){
            float[] plus=x.clone(),minus=x.clone();plus[i]+=eps;minus[i]-=eps;
            near(g.input()[i], (loss(spec,plus,w,b)-loss(spec,minus,w,b))/(2*eps),1e-3);
        }
        for(int i=0;i<w.length;i++){
            float[] plus=w.clone(),minus=w.clone();plus[i]+=eps;minus[i]-=eps;
            near(g.weight()[i], (loss(spec,x,plus,b)-loss(spec,x,minus,b))/(2*eps),1e-3);
        }
        float[] bp={b[0]+(float)eps}, bm={b[0]-(float)eps};
        near(g.bias()[0],(loss(spec,x,w,bp)-loss(spec,x,w,bm))/(2*eps),1e-3);
        // Grouped convolution must never cross adjacent channel groups.
        Spec grouped=new Spec(2,2,1,1,1,1,0,0,0,0,1,1,2);
        var gp=forward(grouped,tensor(1,2,1,2,1,2,10,20),new float[]{2,3},new float[]{0,0});
        yes(Arrays.equals(gp.output().data(),new float[]{2,4,30,60}));
        var gg=gp.backward(tensor(1,2,1,2,1,1,1,1));
        yes(Arrays.equals(gg.input(),new float[]{2,2,3,3}));
        yes(Arrays.equals(gg.weight(),new float[]{3,30}));
        var opt=new Trainable(grouped,new float[]{2,3},new float[]{0,0});
        long before=opt.steps();float[] snapshot=opt.weights();
        opt.update(gg,Hyper.safeDefaults());yes(opt.steps()==before+1);
        yes(!Arrays.equals(snapshot,opt.weights()));yes(Arrays.equals(snapshot,new float[]{2,3}));
        float[] after=opt.weights();
        try{opt.update(new Gradients(new float[]{1},new float[]{1},new float[]{1,1}),Hyper.safeDefaults());
            throw new AssertionError("missing reject");}catch(IllegalArgumentException expected){yes(true);}
        yes(Arrays.equals(after,opt.weights()));
        try{new Spec(2,1,1,1,1,1,0,0,0,0,1,1,2);throw new AssertionError("bad groups");}
        catch(IllegalArgumentException expected){yes(true);}
        try{forward(grouped,tensor(1,2,1,2,1,2,10,20),new float[]{2,Float.NaN},new float[]{0,0});
            throw new AssertionError("nonfinite");}catch(IllegalArgumentException expected){yes(true);}
        var initialW=new float[]{2,3};new Trainable(grouped,initialW,new float[]{0,0});
        yes(Arrays.equals(initialW,new float[]{2,3}));
        System.out.println("TRAINABLE_CONV_PASS checks="+checks);
    }
    private static double loss(Spec s,float[] x,float[] w,float[] b){
        var out=forward(s,tensor(1,1,3,3,x),w,b).output();
        double sum=0;for(float v:out.data())sum+=v;return sum;
    }
}
