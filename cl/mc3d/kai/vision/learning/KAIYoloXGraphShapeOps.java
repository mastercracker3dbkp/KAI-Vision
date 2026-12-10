package cl.mc3d.kai.vision.learning;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/** Iteration 5: differentiable ONNX rank-4 shape operations (fail-closed). */
public final class KAIYoloXGraphShapeOps {
    private KAIYoloXGraphShapeOps() {}
    private static int[] dims(KAIYoloXTrainableConvolution.Tensor t){return new int[]{t.n(),t.c(),t.h(),t.w()};}
    private static int count(int[] dims){long n=1;for(int v:dims){if(v<1)throw new IllegalArgumentException("Nonpositive shape dimension");n=Math.multiplyExact(n,v);}if(n>8_000_000)throw new IllegalArgumentException("Shape element limit exceeded");return (int)n;}
    private static int index(int[] d,int[] c){return ((c[0]*d[1]+c[1])*d[2]+c[2])*d[3]+c[3];}
    private static KAIYoloXTrainableConvolution.Tensor t(int[] d,float[] v){return new KAIYoloXTrainableConvolution.Tensor(d[0],d[1],d[2],d[3],v);}
    private record Saved(KAIYoloXTrainableConvolution.Tensor output,int[] original,int[] destination,int[] origins)
        implements KAIYoloXBackboneGradientOps.Pass {
        public List<KAIYoloXTrainableConvolution.Tensor> backward(KAIYoloXTrainableConvolution.Tensor upstream){
            if(!Arrays.equals(dims(upstream),destination))throw new IllegalArgumentException("Upstream shape mismatch");
            float[] dy=upstream.data(),dx=new float[count(original)];
            for(int i=0;i<dy.length;i++)dx[origins[i]]+=dy[i];
            return List.of(t(original,dx));
        }
    }
    /** Reshape is data-preserving in row-major order; supports ONNX 0-copy and exactly one -1. */
    public static KAIYoloXBackboneGradientOps.Pass reshape(KAIYoloXTrainableConvolution.Tensor input,long[] requested){
        Objects.requireNonNull(input);if(requested==null||requested.length!=4)
            throw new IllegalArgumentException("Only rank-4 ONNX Reshape supported; rank-3 head export pending");
        int[] old=dims(input),newShape=new int[4];int missing=-1;long product=1;
        for(int i=0;i<4;i++){
            long v=requested[i];if(v==0)v=old[i];
            if(v==-1){if(missing!=-1)throw new IllegalArgumentException("Two inferred reshape axes");missing=i;newShape[i]=1;}
            else {if(v<1||v>Integer.MAX_VALUE)throw new IllegalArgumentException("Reshape axis invalid");newShape[i]=(int)v;product=Math.multiplyExact(product,v);}
        }
        if(missing!=-1){if(count(old)%product!=0)throw new IllegalArgumentException("Reshape cannot infer axis");newShape[missing]=(int)(count(old)/product);}
        if(count(newShape)!=count(old))throw new IllegalArgumentException("Reshape changes element count");
        int[] origins=new int[count(old)];for(int i=0;i<origins.length;i++)origins[i]=i;
        return new Saved(t(newShape,input.data()),old,newShape,origins);
    }
    /** Rank-4 transpose, ONNX permutation output-axis -> input-axis. */
    public static KAIYoloXBackboneGradientOps.Pass transpose(KAIYoloXTrainableConvolution.Tensor input,long[] permutation){
        Objects.requireNonNull(input);if(permutation==null||permutation.length!=4)
            throw new IllegalArgumentException("Only rank-4 Transpose supported");
        int mask=0;int[] p=new int[4],old=dims(input),dst=new int[4];
        for(int i=0;i<4;i++){
            if(permutation[i]<0||permutation[i]>3)throw new IllegalArgumentException("Invalid permutation");
            p[i]=(int)permutation[i];int bit=1<<p[i];if((mask&bit)!=0)throw new IllegalArgumentException("Duplicate transpose axis");mask|=bit;dst[i]=old[p[i]];
        }
        float[] x=input.data(),y=new float[count(dst)];int[] origins=new int[y.length],outCoord=new int[4],inCoord=new int[4];
        int k=0;for(int a=0;a<dst[0];a++)for(int b=0;b<dst[1];b++)for(int c=0;c<dst[2];c++)for(int d=0;d<dst[3];d++){
            outCoord[0]=a;outCoord[1]=b;outCoord[2]=c;outCoord[3]=d;
            for(int axis=0;axis<4;axis++)inCoord[p[axis]]=outCoord[axis];
            origins[k]=index(old,inCoord);y[k]=x[origins[k]];k++;
        }
        return new Saved(t(dst,y),old,dst,origins);
    }
}
