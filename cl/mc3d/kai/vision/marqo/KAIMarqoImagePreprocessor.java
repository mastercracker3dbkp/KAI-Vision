package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;

/**
 * Server-side OpenCLIP image preprocessing without PIL/Python at runtime.
 * RGB -> BICUBIC squash (Pillow-compatible antialias downsampling) -> CHW
 * float normalization using Marqo's mean=(.5,.5,.5), std=(.5,.5,.5).
 *
 * Both separable passes quantize intermediate RGB to bytes, like Pillow's
 * 8-bit RGB resize path. Benchmark/verification belongs to CPU parity QA.
 */
public final class KAIMarqoImagePreprocessor {
    private KAIMarqoImagePreprocessor() { }

    private record Contrib(int[] index, double[] weight) { }

    private static Contrib[] contributions(int input, int output) {
        double scale = (double)input/output;
        double filterScale = Math.max(1.0,scale);
        double radius = 2.0*filterScale;
        Contrib[] out=new Contrib[output];
        for(int z=0;z<output;z++){
            double center=(z+.5)*scale;
            int left=Math.max(0,(int)Math.floor(center-radius));
            int right=Math.min(input,(int)Math.ceil(center+radius));
            int[] indices=new int[right-left];
            double[] weights=new double[right-left];
            double sum=0;
            for(int x=left;x<right;x++) {
                int k=x-left; indices[k]=x;
                weights[k]=cubic(((x+.5)-center)/filterScale);
                sum+=weights[k];
            }
            if(sum==0)throw new IllegalArgumentException("MARQO_IMAGE_RESAMPLE_EMPTY");
            for(int i=0;i<weights.length;i++)weights[i]/=sum;
            out[z]=new Contrib(indices,weights);
        }
        return out;
    }

    static double cubic(double a) {
        a=Math.abs(a);
        if(a<1)return 1-2.5*a*a+1.5*a*a*a;
        if(a<2)return 2-4*a+2.5*a*a-.5*a*a*a;
        return 0;
    }

    static int quantize(double v) {
        return (int)Math.max(0,Math.min(255,Math.floor(v+0.5)));
    }

    public static float[] preprocess(BufferedImage image,int target) {
        if(image==null || target<1 || target>2048 || image.getWidth()<1 || image.getHeight()<1)
            throw new IllegalArgumentException("MARQO_IMAGE_PREPROCESS_INVALID");
        int w=image.getWidth(),h=image.getHeight();
        if((long)w*h>50_000_000L)throw new IllegalArgumentException("MARQO_IMAGE_INPUT_TOO_LARGE");
        // Only allocate an intermediate of targetWidth x inputHeight; no scaled copies
        // retained beyond this call. No mutation of the input BufferedImage.
        int[][] horizontal = new int[h][target];
        Contrib[] hweights=contributions(w,target);
        for(int y=0;y<h;y++) for(int x=0;x<target;x++) {
            Contrib c=hweights[x];double r=0,g=0,b=0;
            for(int i=0;i<c.index.length;i++) {
                int rgb=image.getRGB(c.index[i],y);double k=c.weight[i];
                r+=((rgb>>>16)&255)*k;
                g+=((rgb>>>8)&255)*k;
                b+=(rgb&255)*k;
            }
            horizontal[y][x]=(quantize(r)<<16)|(quantize(g)<<8)|quantize(b);
        }
        Contrib[] vweights=contributions(h,target);
        float[] planar=new float[3*target*target];
        for(int y=0;y<target;y++) for(int x=0;x<target;x++) {
            Contrib c=vweights[y];double r=0,g=0,b=0;
            for(int i=0;i<c.index.length;i++) {
                int rgb=horizontal[c.index[i]][x];double k=c.weight[i];
                r+=((rgb>>>16)&255)*k;
                g+=((rgb>>>8)&255)*k;
                b+=(rgb&255)*k;
            }
            int idx=y*target+x;
            planar[idx]=quantize(r)/127.5f-1.0f;
            planar[target*target+idx]=quantize(g)/127.5f-1.0f;
            planar[2*target*target+idx]=quantize(b)/127.5f-1.0f;
        }
        return planar;
    }
}
