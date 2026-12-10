package cl.mc3d.kai.vision.learning;

import java.util.List;

/** Numerical tests for iteration 3 ONNX-compatible CSP/PAN differentiation primitives. */
public final class KAIYoloXBackboneGradientOpsSelfTest {
    private static int checks;
    private static void yes(boolean ok){checks++;if(!ok)throw new AssertionError("Backbone ops check "+checks);}
    private static void close(double actual,double expected,double tol){yes(Math.abs(actual-expected)<=tol);}
    private static KAIYoloXTrainableConvolution.Tensor t(int n,int c,int h,int w,float... v){
        return new KAIYoloXTrainableConvolution.Tensor(n,c,h,w,v);
    }
    private static void reject(Runnable r){boolean rejected=false;try{r.run();}catch(IllegalArgumentException ex){rejected=true;}yes(rejected);}
    public static void main(String[] args){
        var a=t(1,1,1,3,-2f,0.25f,1.2f);var b=t(1,1,1,3,0.4f,-0.7f,1.6f);
        var ones=t(1,1,1,3,1f,1f,1f);
        var sig=KAIYoloXBackboneGradientOps.sigmoid(a);
        float[] d=sig.backward(ones).get(0).data();float[] av=a.data();
        for(int j=0;j<3;j++){
            float[] up=av.clone(),down=av.clone();up[j]+=0.001f;down[j]-=0.001f;
            var upPass=KAIYoloXBackboneGradientOps.sigmoid(t(1,1,1,3,up));
            var dnPass=KAIYoloXBackboneGradientOps.sigmoid(t(1,1,1,3,down));
            close(d[j],(upPass.output().data()[j]-dnPass.output().data()[j])/0.002,0.00005);
        }
        var mul=KAIYoloXBackboneGradientOps.mul(a,b);
        var md=mul.backward(ones);for(int j=0;j<3;j++){
            close(md.get(0).data()[j],b.data()[j],1e-6);
            close(md.get(1).data()[j],a.data()[j],1e-6);
        }
        var add=KAIYoloXBackboneGradientOps.add(a,b);
        close(add.output().data()[0],-1.6,1e-5);
        yes(add.backward(ones).get(0).data()[1]==1f);yes(add.backward(ones).get(1).data()[1]==1f);
        var concat=KAIYoloXBackboneGradientOps.concatChannels(List.of(a,b));
        yes(concat.output().c()==2);yes(concat.output().data().length==6);
        var split=KAIYoloXBackboneGradientOps.sliceChannels(concat.output(),1,2);
        yes(split.output().c()==1);close(split.output().data()[0],b.data()[0],1e-6);
        var back=split.backward(ones).get(0).data();
        yes(back[0]==0&&back[1]==0&&back[2]==0&&back[3]==1);
        var catBack=concat.backward(new KAIYoloXTrainableConvolution.Tensor(1,2,1,3,new float[]{1,2,3,4,5,6}));
        yes(catBack.size()==2);yes(catBack.get(0).data()[2]==3);yes(catBack.get(1).data()[0]==4);
        var pooled=KAIYoloXBackboneGradientOps.maxPool(t(1,1,3,3,1,3,2,4,9,5,0,7,6),2,2,1,1,0,0,0,0);
        yes(pooled.output().h()==2&&pooled.output().w()==2);
        yes(pooled.output().data()[0]==9&&pooled.output().data()[1]==9);
        var mpBack=pooled.backward(t(1,1,2,2,1,2,3,4)).get(0).data();
        close(mpBack[4],10,1e-6);
        var resized=KAIYoloXBackboneGradientOps.resizeNearest(t(1,1,1,2,2,4),2,4);
        yes(resized.output().h()==2&&resized.output().w()==4);
        yes(resized.output().data()[0]==2&&resized.output().data()[3]==4);
        float[] rback=resized.backward(t(1,1,2,4,1,1,1,1,1,1,1,1)).get(0).data();
        yes(rback[0]==4&&rback[1]==4);
        // YOLOX Focus: spatial Slice(axis=2, step=2), then Slice(axis=3, step=2).
        var focus=KAIYoloXBackboneGradientOps.sliceAxis(t(1,1,4,4,
                0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),2,0,4,2);
        yes(focus.output().h()==2&&focus.output().w()==4);
        yes(focus.output().data()[0]==0&&focus.output().data()[4]==8);
        var focus2=KAIYoloXBackboneGradientOps.sliceAxis(focus.output(),3,1,4,2);
        yes(focus2.output().w()==2&&focus2.output().data()[0]==1&&focus2.output().data()[2]==9);
        var fback=focus2.backward(t(1,1,2,2,1,1,1,1)).get(0);
        yes(fback.data()[1]==1&&fback.data()[3]==1&&fback.data()[5]==1&&fback.data()[7]==1);
        float[] original=focus.backward(fback).get(0).data();
        yes(original[1]==1&&original[3]==1&&original[9]==1&&original[11]==1);
        reject(()->KAIYoloXBackboneGradientOps.sliceAxis(a,3,0,3,0));
        reject(()->KAIYoloXBackboneGradientOps.add(a,t(1,2,1,3,1,2,3,4,5,6)));
        reject(()->KAIYoloXBackboneGradientOps.concatChannels(List.of(a,t(1,1,2,3,1,2,3,4,5,6))));
        reject(()->KAIYoloXBackboneGradientOps.sliceChannels(a,0,4));
        reject(()->KAIYoloXBackboneGradientOps.resizeNearest(a,0,3));
        reject(()->KAIYoloXBackboneGradientOps.maxPool(a,0,2,1,1,0,0,0,0));
        reject(()->sig.backward(t(1,1,1,1,1)));
        reject(()->KAIYoloXBackboneGradientOps.sigmoid(t(1,1,1,1,Float.NaN)));
        System.out.println("BACKBONE_OPS_PASS checks="+checks);
    }
}
