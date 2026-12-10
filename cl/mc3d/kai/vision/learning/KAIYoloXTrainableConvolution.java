package cl.mc3d.kai.vision.learning;

import java.util.Arrays;
import java.util.Objects;

/**
 * Productive YOLOX training foundation, iteration 2: exact NCHW Conv2D CPU forward,
 * gradients for input/weights/bias and isolated AdamW. Does NOT update ONNX weights.
 * It is a kernel, NOT full YOLOX training (missing graph autodiff/SimOTA/export).
 */
public final class KAIYoloXTrainableConvolution {
    private static final int MAX_ELEMENTS=8_000_000;
    private KAIYoloXTrainableConvolution() {}

    public record Tensor(int n,int c,int h,int w,float[] data) {
        public Tensor {
            if(n<1||n>16||c<1||h<1||w<1)throw new IllegalArgumentException("Invalid NCHW dimensions");
            int count=bounded((long)n*c*h*w);
            if(data==null||data.length!=count)throw new IllegalArgumentException("Invalid NCHW contents");
            data=data.clone();finite(data);
        }
        @Override public float[] data(){return data.clone();}
        private float[] raw(){return data;}
    }
    public record Spec(int inChannels,int outChannels,int kernelH,int kernelW,
            int strideH,int strideW,int padTop,int padLeft,int padBottom,int padRight,
            int dilationH,int dilationW,int groups) {
        public Spec {
            if(inChannels<1||outChannels<1||inChannels>4096||outChannels>4096||
                    kernelH<1||kernelW<1||kernelH>15||kernelW>15||
                    strideH<1||strideW<1||strideH>16||strideW>16||
                    dilationH<1||dilationW<1||dilationH>16||dilationW>16||
                    padTop<0||padBottom<0||padLeft<0||padRight<0||
                    padTop>256||padLeft>256||padBottom>256||padRight>256||
                    groups<1||inChannels%groups!=0||outChannels%groups!=0)
                throw new IllegalArgumentException("Invalid ONNX Conv parameters");
            bounded((long)outChannels*(inChannels/groups)*kernelH*kernelW);
        }
        public int weightCount(){return bounded((long)outChannels*(inChannels/groups)*kernelH*kernelW);}
        public int outputH(int height){
            long numerator=(long)height+padTop+padBottom-(long)dilationH*(kernelH-1)-1;
            if(numerator<0)throw new IllegalArgumentException("Kernel taller than padded input");
            return bounded(numerator/strideH+1);
        }
        public int outputW(int width){
            long numerator=(long)width+padLeft+padRight-(long)dilationW*(kernelW-1)-1;
            if(numerator<0)throw new IllegalArgumentException("Kernel wider than padded input");
            return bounded(numerator/strideW+1);
        }
    }
    public record Gradients(float[] input,float[] weight,float[] bias) {
        public Gradients {input=input.clone();weight=weight.clone();bias=bias.clone();finite(input);finite(weight);finite(bias);}
        @Override public float[] input(){return input.clone();}
        @Override public float[] weight(){return weight.clone();}
        @Override public float[] bias(){return bias.clone();}
    }
    public static final class Pass {
        private final Spec spec;
        private final Tensor input, output;
        private final float[] weights;
        private Pass(Spec s,Tensor x,Tensor y,float[] w){spec=s;input=x;output=y;weights=w.clone();}
        public Tensor output(){return output;}
        public Gradients backward(Tensor upstream){
            Objects.requireNonNull(upstream);
            if(upstream.n()!=output.n()||upstream.c()!=output.c()||
                    upstream.h()!=output.h()||upstream.w()!=output.w())
                throw new IllegalArgumentException("Upstream gradient dimensions differ");
            float[] dx=new float[input.raw().length],dw=new float[weights.length],db=new float[spec.outChannels()];
            float[] source=input.raw(),dy=upstream.raw();
            int groupIn=spec.inChannels()/spec.groups(), groupOut=spec.outChannels()/spec.groups();
            int plane=input.h()*input.w(),outPlane=output.h()*output.w();
            for(int n=0;n<input.n();n++)for(int oc=0;oc<spec.outChannels();oc++){
                int grp=oc/groupOut,icStart=grp*groupIn;
                for(int oy=0;oy<output.h();oy++)for(int ox=0;ox<output.w();ox++){
                    float g=dy[(n*spec.outChannels()+oc)*outPlane+oy*output.w()+ox];
                    db[oc]+=g;
                    for(int icLocal=0;icLocal<groupIn;icLocal++) {
                        int ic=icStart+icLocal;
                        int wb=(oc*groupIn+icLocal)*spec.kernelH()*spec.kernelW();
                        int xb=(n*spec.inChannels()+ic)*plane;
                        for(int ky=0;ky<spec.kernelH();ky++){
                            int iy=oy*spec.strideH()-spec.padTop()+ky*spec.dilationH();
                            if(iy<0||iy>=input.h())continue;
                            for(int kx=0;kx<spec.kernelW();kx++){
                                int ix=ox*spec.strideW()-spec.padLeft()+kx*spec.dilationW();
                                if(ix<0||ix>=input.w())continue;
                                int xi=xb+iy*input.w()+ix, wi=wb+ky*spec.kernelW()+kx;
                                dx[xi]+=g*weights[wi];dw[wi]+=g*source[xi];
                            }
                        }
                    }
                }
            }
            finite(dx);finite(dw);finite(db);
            return new Gradients(dx,dw,db);
        }
    }
    public static Pass forward(Spec spec,Tensor input,float[] weights,float[] bias){
        Objects.requireNonNull(spec);Objects.requireNonNull(input);
        if(input.c()!=spec.inChannels()||weights==null||weights.length!=spec.weightCount()||
                bias==null||bias.length!=spec.outChannels())throw new IllegalArgumentException("Weight/shape mismatch");
        finite(weights);finite(bias);
        int oh=spec.outputH(input.h()),ow=spec.outputW(input.w());
        float[] result=new float[bounded((long)input.n()*spec.outChannels()*oh*ow)];
        int groupIn=spec.inChannels()/spec.groups(),groupOut=spec.outChannels()/spec.groups();
        int inPlane=input.h()*input.w(),outPlane=oh*ow;
        float[] x=input.raw();
        for(int n=0;n<input.n();n++)for(int oc=0;oc<spec.outChannels();oc++){
            int grp=oc/groupOut,icStart=grp*groupIn;
            for(int oy=0;oy<oh;oy++)for(int ox=0;ox<ow;ox++){
                float sum=bias[oc];
                for(int icLocal=0;icLocal<groupIn;icLocal++){
                    int wb=(oc*groupIn+icLocal)*spec.kernelH()*spec.kernelW();
                    int xb=(n*spec.inChannels()+icStart+icLocal)*inPlane;
                    for(int ky=0;ky<spec.kernelH();ky++){
                        int iy=oy*spec.strideH()-spec.padTop()+ky*spec.dilationH();
                        if(iy<0||iy>=input.h())continue;
                        for(int kx=0;kx<spec.kernelW();kx++){
                            int ix=ox*spec.strideW()-spec.padLeft()+kx*spec.dilationW();
                            if(ix<0||ix>=input.w())continue;
                            sum+=x[xb+iy*input.w()+ix]*weights[wb+ky*spec.kernelW()+kx];
                        }
                    }
                }
                result[(n*spec.outChannels()+oc)*outPlane+oy*ow+ox]=sum;
            }
        }
        return new Pass(spec,input,new Tensor(input.n(),spec.outChannels(),oh,ow,result),weights);
    }
    public record Hyper(double learningRate,double beta1,double beta2,double epsilon,
            double weightDecay,double maxGlobalGradientNorm) {
        public Hyper {
            if(!Double.isFinite(learningRate)||learningRate<=0||learningRate>1||
               !Double.isFinite(beta1)||beta1<0||beta1>=1||
               !Double.isFinite(beta2)||beta2<0||beta2>=1||
               !Double.isFinite(epsilon)||epsilon<=0||
               !Double.isFinite(weightDecay)||weightDecay<0||weightDecay>1||
               !Double.isFinite(maxGlobalGradientNorm)||maxGlobalGradientNorm<=0)
                throw new IllegalArgumentException("Invalid AdamW hyperparameters");
        }
        public static Hyper safeDefaults(){return new Hyper(0.001,0.9,0.999,1e-8,0.01,1.0);}
    }
    /** Explicit state; no mutation of original ONNX buffers. Rejects nonfinite updates atomically. */
    public static final class Trainable {
        private final Spec spec;
        private float[] weights,bias,mw,vw,mb,vb;
        private long step;
        public Trainable(Spec spec,float[] weights,float[] bias){
            this.spec=Objects.requireNonNull(spec);
            if(weights==null||weights.length!=spec.weightCount()||bias==null||bias.length!=spec.outChannels())
                throw new IllegalArgumentException("Wrong parameter dimensions");
            this.weights=weights.clone();this.bias=bias.clone();finite(this.weights);finite(this.bias);
            mw=new float[weights.length];vw=new float[weights.length];mb=new float[bias.length];vb=new float[bias.length];
        }
        public synchronized Pass forward(Tensor input){return KAIYoloXTrainableConvolution.forward(spec,input,weights,bias);}
        public synchronized float[] weights(){return weights.clone();}
        public synchronized float[] bias(){return bias.clone();}
        public synchronized long steps(){return step;}
        public synchronized void update(Gradients gradients,Hyper hyper){
            Objects.requireNonNull(gradients);Objects.requireNonNull(hyper);
            float[] dw=gradients.weight(),db=gradients.bias();
            if(dw.length!=weights.length||db.length!=bias.length)throw new IllegalArgumentException("Gradients mismatch");
            double normSq=0;
            for(float a:dw)normSq+=(double)a*a;
            for(float a:db)normSq+=(double)a*a;
            if(!Double.isFinite(normSq))throw new IllegalArgumentException("Gradient norm overflow");
            double clip=Math.min(1,hyper.maxGlobalGradientNorm()/Math.max(1e-30,Math.sqrt(normSq)));
            long next=Math.addExact(step,1);
            float[] newW=weights.clone(),newB=bias.clone(),
                    newMw=mw.clone(),newVw=vw.clone(),newMb=mb.clone(),newVb=vb.clone();
            adamStep(weights,dw,newW,newMw,newVw,hyper,next,clip);
            adamStep(bias,db,newB,newMb,newVb,hyper,next,clip);
            weights=newW;bias=newB;mw=newMw;vw=newVw;mb=newMb;vb=newVb;step=next;
        }
        private static void adamStep(float[] old,float[] grad,float[] dst,float[] mom,float[] var,
                Hyper h,long step,double clip){
            double correction1=1-Math.pow(h.beta1(),step),correction2=1-Math.pow(h.beta2(),step);
            for(int i=0;i<old.length;i++){
                double g=grad[i]*clip;
                double m=h.beta1()*mom[i]+(1-h.beta1())*g;
                double v=h.beta2()*var[i]+(1-h.beta2())*g*g;
                double param=old[i]-h.learningRate()*(m/correction1/(Math.sqrt(v/correction2)+h.epsilon())+h.weightDecay()*old[i]);
                if(!Double.isFinite(param)||Math.abs(param)>Float.MAX_VALUE||
                    Math.abs(m)>Float.MAX_VALUE||Math.abs(v)>Float.MAX_VALUE)
                    throw new IllegalArgumentException("Unsafe AdamW numerical update");
                dst[i]=(float)param;mom[i]=(float)m;var[i]=(float)v;
            }
        }
    }
    private static int bounded(long n){if(n<1||n>MAX_ELEMENTS)throw new IllegalArgumentException("Tensor too large: "+n);return(int)n;}
    private static void finite(float[] a){for(float value:a)if(!Float.isFinite(value))throw new IllegalArgumentException("Non-finite tensor/gradient");}
}
