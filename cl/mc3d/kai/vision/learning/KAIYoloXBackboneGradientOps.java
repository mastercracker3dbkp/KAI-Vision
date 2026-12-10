package cl.mc3d.kai.vision.learning;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.function.Function;

/**
 * Productive YOLOX training, iteration 3: bounded NCHW forward and reverse-mode
 * kernels for CSPDarknet/PAN motifs. These operations do NOT change ONNX weights,
 * implement ONNX broadcasting, or certify the whole YOLOX graph.
 */
public final class KAIYoloXBackboneGradientOps {
    private KAIYoloXBackboneGradientOps() {}
    public static final int MAX_ELEMENTS = 8_000_000;
    public interface Pass {
        KAIYoloXTrainableConvolution.Tensor output();
        List<KAIYoloXTrainableConvolution.Tensor> backward(KAIYoloXTrainableConvolution.Tensor upstream);
    }
    private record Saved(KAIYoloXTrainableConvolution.Tensor output,
                         Function<KAIYoloXTrainableConvolution.Tensor,List<KAIYoloXTrainableConvolution.Tensor>> derivative)
            implements Pass {
        public List<KAIYoloXTrainableConvolution.Tensor> backward(KAIYoloXTrainableConvolution.Tensor upstream){
            shape(output,upstream);
            List<KAIYoloXTrainableConvolution.Tensor> result=List.copyOf(derivative.apply(upstream));
            for(var t:result)Objects.requireNonNull(t);
            return result;
        }
    }
    private static void shape(KAIYoloXTrainableConvolution.Tensor a,KAIYoloXTrainableConvolution.Tensor b){
        if(a.n()!=b.n()||a.c()!=b.c()||a.h()!=b.h()||a.w()!=b.w())
            throw new IllegalArgumentException("Incompatible NCHW shape");
    }
    private static int bound(long n){if(n<1||n>MAX_ELEMENTS)throw new IllegalArgumentException("Tensor too large: "+n);return (int)n;}
    private static KAIYoloXTrainableConvolution.Tensor tensor(KAIYoloXTrainableConvolution.Tensor x,float[] values){
        return new KAIYoloXTrainableConvolution.Tensor(x.n(),x.c(),x.h(),x.w(),values);
    }
    public static Pass sigmoid(KAIYoloXTrainableConvolution.Tensor a){
        Objects.requireNonNull(a);
        float[] x=a.data(),y=new float[x.length];
        for(int i=0;i<x.length;i++)y[i]=(float)(1d/(1d+Math.exp(-x[i])));
        var out=tensor(a,y);
        return new Saved(out,g->{float[] dy=g.data(),dx=new float[dy.length];
            for(int i=0;i<dx.length;i++)dx[i]=dy[i]*y[i]*(1-y[i]);
            return List.of(tensor(a,dx));});
    }
    public static Pass add(KAIYoloXTrainableConvolution.Tensor a,KAIYoloXTrainableConvolution.Tensor b){
        shape(a,b);float[] x=a.data(),y=b.data(),z=new float[x.length];
        for(int i=0;i<z.length;i++)z[i]=x[i]+y[i];
        return new Saved(tensor(a,z),g->List.of(g,g));
    }
    public static Pass mul(KAIYoloXTrainableConvolution.Tensor a,KAIYoloXTrainableConvolution.Tensor b){
        shape(a,b);float[] x=a.data(),y=b.data(),z=new float[x.length];
        for(int i=0;i<z.length;i++)z[i]=x[i]*y[i];
        return new Saved(tensor(a,z),g->{float[] dz=g.data(),dx=new float[z.length],dy=new float[z.length];
            for(int i=0;i<z.length;i++){dx[i]=dz[i]*y[i];dy[i]=dz[i]*x[i];}
            return List.of(tensor(a,dx),tensor(b,dy));});
    }
    /** ONNX channel concatenation only: axis 1 of NCHW. */
    public static Pass concatChannels(List<KAIYoloXTrainableConvolution.Tensor> inputs){
        if(inputs==null||inputs.size()<2||inputs.size()>64)throw new IllegalArgumentException("Concat needs 2..64 inputs");
        var a=Objects.requireNonNull(inputs.get(0));int channels=0;
        for(var t:inputs){Objects.requireNonNull(t);if(t.n()!=a.n()||t.h()!=a.h()||t.w()!=a.w())
            throw new IllegalArgumentException("Concat needs matching N/H/W");channels=Math.addExact(channels,t.c());}
        int n=a.n(),h=a.h(),w=a.w(),totalC=channels,plane=h*w;
        float[] out=new float[bound((long)n*totalC*plane)];
        int offset=0;
        for(var t:inputs){float[] v=t.data();for(int batch=0;batch<n;batch++)
            System.arraycopy(v,batch*t.c()*plane,out,batch*totalC*plane+offset*plane,t.c()*plane);
            offset+=t.c();}
        var result=new KAIYoloXTrainableConvolution.Tensor(n,totalC,h,w,out);
        return new Saved(result,g->{float[] grad=g.data();List<KAIYoloXTrainableConvolution.Tensor> back=new ArrayList<>();int start=0;
            for(var t:inputs){float[] dx=new float[t.data().length];for(int batch=0;batch<n;batch++)
                System.arraycopy(grad,batch*totalC*plane+start*plane,dx,batch*t.c()*plane,t.c()*plane);
                back.add(tensor(t,dx));start+=t.c();}
            return back;});
    }
    /** Channel convenience wrapper; the general axis/step form supports YOLOX Focus. */
    public static Pass sliceChannels(KAIYoloXTrainableConvolution.Tensor a,int start,int end){
        return sliceAxis(a,1,start,end,1);
    }
    /** ONNX Slice along one NCHW dimension, positive step (Focus spatial stride supported). */
    public static Pass sliceAxis(KAIYoloXTrainableConvolution.Tensor a,int axis,int start,int end,int step){
        Objects.requireNonNull(a);
        if(axis<0||axis>3||step<1||step>16)throw new IllegalArgumentException("Invalid slice axis/step");
        int[] dims={a.n(),a.c(),a.h(),a.w()};
        if(start<0||end>dims[axis]||end<=start)throw new IllegalArgumentException("Invalid ONNX slice bounds");
        int[] od=dims.clone();od[axis]=(end-start+step-1)/step;
        int count=bound((long)od[0]*od[1]*od[2]*od[3]);
        float[] src=a.data(),dst=new float[count];int[] origins=new int[count];int at=0;
        for(int n=0;n<od[0];n++)for(int c=0;c<od[1];c++)
            for(int h=0;h<od[2];h++)for(int w=0;w<od[3];w++){
                int[] coord={n,c,h,w};coord[axis]=start+coord[axis]*step;
                int old=((coord[0]*dims[1]+coord[1])*dims[2]+coord[2])*dims[3]+coord[3];
                origins[at]=old;dst[at++]=src[old];
            }
        var out=new KAIYoloXTrainableConvolution.Tensor(od[0],od[1],od[2],od[3],dst);
        return new Saved(out,g->{float[] dy=g.data(),dx=new float[src.length];
            for(int i=0;i<dy.length;i++)dx[origins[i]]+=dy[i];
            return List.of(tensor(a,dx));});
    }
    /** ONNX MaxPool with ceil_mode=0, dilation=1; deterministic first-winner ties. */
    public static Pass maxPool(KAIYoloXTrainableConvolution.Tensor a,int kh,int kw,int sh,int sw,
                                int pt,int pl,int pb,int pr){
        Objects.requireNonNull(a);
        if(kh<1||kw<1||kh>15||kw>15||sh<1||sw<1||sh>16||sw>16||
                pt<0||pl<0||pb<0||pr<0||pt>15||pl>15||pb>15||pr>15)
            throw new IllegalArgumentException("Unsupported MaxPool parameters");
        int oh=(a.h()+pt+pb-kh)/sh+1,ow=(a.w()+pl+pr-kw)/sw+1;
        if(oh<1||ow<1||a.h()+pt+pb<kh||a.w()+pl+pr<kw)
            throw new IllegalArgumentException("MaxPool invalid output shape");
        int count=bound((long)a.n()*a.c()*oh*ow);float[] y=new float[count],x=a.data();int[] arg=new int[count];
        int plane=a.h()*a.w();
        for(int n=0;n<a.n();n++)for(int c=0;c<a.c();c++)for(int yy=0;yy<oh;yy++)for(int xx=0;xx<ow;xx++){
            int dest=((n*a.c()+c)*oh+yy)*ow+xx,base=(n*a.c()+c)*plane;
            float best=Float.NEGATIVE_INFINITY;int winner=-1;
            for(int ky=0;ky<kh;ky++){int iy=yy*sh-pt+ky;if(iy<0||iy>=a.h())continue;
                for(int kx=0;kx<kw;kx++){int ix=xx*sw-pl+kx;if(ix<0||ix>=a.w())continue;
                    int p=base+iy*a.w()+ix;if(winner==-1||x[p]>best){best=x[p];winner=p;}}}
            if(winner<0)throw new IllegalArgumentException("MaxPool empty window unsupported");
            y[dest]=best;arg[dest]=winner;
        }
        var out=new KAIYoloXTrainableConvolution.Tensor(a.n(),a.c(),oh,ow,y);
        return new Saved(out,g->{float[] grad=g.data(),dx=new float[x.length];for(int i=0;i<grad.length;i++)dx[arg[i]]+=grad[i];
            return List.of(tensor(a,dx));});
    }
    /** ONNX Resize nearest, asymmetric coordinate mapping and floor nearest mode only. */
    public static Pass resizeNearest(KAIYoloXTrainableConvolution.Tensor a,int oh,int ow){
        Objects.requireNonNull(a);bound((long)a.n()*a.c()*oh*ow);
        if(oh<1||ow<1||oh>8192||ow>8192)throw new IllegalArgumentException("Invalid resize dimensions");
        float[] x=a.data(),y=new float[bound((long)a.n()*a.c()*oh*ow)];int[] origins=new int[y.length];
        for(int n=0;n<a.n();n++)for(int c=0;c<a.c();c++)for(int yy=0;yy<oh;yy++)for(int xx=0;xx<ow;xx++){
            int sy=(int)Math.floor((double)yy*a.h()/oh),sx=(int)Math.floor((double)xx*a.w()/ow);
            int src=((n*a.c()+c)*a.h()+sy)*a.w()+sx,dst=((n*a.c()+c)*oh+yy)*ow+xx;
            y[dst]=x[src];origins[dst]=src;
        }
        var out=new KAIYoloXTrainableConvolution.Tensor(a.n(),a.c(),oh,ow,y);
        return new Saved(out,g->{float[] dy=g.data(),dx=new float[x.length];for(int i=0;i<dy.length;i++)dx[origins[i]]+=dy[i];
            return List.of(tensor(a,dx));});
    }
}
