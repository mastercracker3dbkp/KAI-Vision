package cl.mc3d.kai.face;

import java.util.Locale;
import java.util.Random;

/** Numerical gate for V6.32.0 specialized/parallel face Conv paths. */
public final class KAIFaceCpuOptimizationSelfTest {
    private KAIFaceCpuOptimizationSelfTest() { }

    public static void main(String[] args) {
        Random r = new Random(63134L);
        check("pointwise", randomTensor(r, 16, 14, 14), random(r, 32 * 16), random(r, 32),
                32, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1);
        check("pointwise_stride2", randomTensor(r, 8, 15, 15), random(r, 12 * 8), random(r, 12),
                12, 1, 1, 2, 2, 0, 0, 0, 0, 1, 1, 1);
        check("pointwise_parallel_gate", randomTensor(r, 64, 28, 28), random(r, 64 * 64), random(r, 64),
                64, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1);
        check("depthwise", randomTensor(r, 12, 17, 17), random(r, 12 * 3 * 3), random(r, 12),
                12, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 12);
        check("depthwise_stride2", randomTensor(r, 8, 18, 18), random(r, 8 * 3 * 3), random(r, 8),
                8, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 8);
        check("generic", randomTensor(r, 4, 11, 13), random(r, 7 * 4 * 3 * 3), random(r, 7),
                7, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1);
        System.out.printf(Locale.ROOT,
                "[KAI-FACE-CPU-OPT-SELFTEST] PASS version=V6.32.0 threads=%d parallelMinWork=%d%n",
                KAIFaceCpuPrimitives.configuredThreads(), KAIFaceCpuPrimitives.parallelMinWork());
    }

    private static KAIFaceTensor randomTensor(Random r, int c, int h, int w) {
        return new KAIFaceTensor(c, h, w, random(r, c*h*w));
    }
    private static float[] random(Random r, int n) {
        float[] a = new float[n];
        for (int i=0;i<n;i++) a[i] = (r.nextFloat()-0.5f)*2.0f;
        return a;
    }

    private static void check(String name, KAIFaceTensor in, float[] w, float[] b,
            int oc, int kh, int kw, int sh, int sw,
            int pt, int pl, int pb, int pr, int dh, int dw, int groups) {
        KAIFaceTensor fast = KAIFaceCpuPrimitives.conv2d(in,w,b,oc,kh,kw,sh,sw,pt,pl,pb,pr,dh,dw,groups);
        float[] ref = reference(in,w,b,oc,kh,kw,sh,sw,pt,pl,pb,pr,dh,dw,groups);
        float max = KAIFaceCpuPrimitives.maxAbsDiff(fast.dataInternal(), ref);
        if (max != 0.0f) throw new AssertionError(name+" maxAbs="+max);
        System.out.printf(Locale.ROOT,"[KAI-FACE-CPU-OPT-SELFTEST] %s bitExact=true elements=%d%n",name,ref.length);
    }

    private static float[] reference(KAIFaceTensor input, float[] weights, float[] bias,
            int outChannels, int kernelH, int kernelW, int strideH, int strideW,
            int padTop, int padLeft, int padBottom, int padRight,
            int dilationH, int dilationW, int groups) {
        int inPerGroup=input.channels()/groups, outPerGroup=outChannels/groups;
        int effectiveKH=dilationH*(kernelH-1)+1, effectiveKW=dilationW*(kernelW-1)+1;
        int outH=(input.height()+padTop+padBottom-effectiveKH)/strideH+1;
        int outW=(input.width()+padLeft+padRight-effectiveKW)/strideW+1;
        float[] src=input.dataInternal(), out=new float[outChannels*outH*outW];
        int inPlane=input.height()*input.width(), outPlane=outH*outW, kernelPlane=kernelH*kernelW;
        for(int oc=0;oc<outChannels;oc++){
            int group=oc/outPerGroup, inBase=group*inPerGroup, wOc=oc*inPerGroup*kernelPlane;
            float bb=bias==null?0.0f:bias[oc];
            for(int oy=0;oy<outH;oy++){
                int iy0=oy*strideH-padTop;
                for(int ox=0;ox<outW;ox++){
                    int ix0=ox*strideW-padLeft; double sum=bb;
                    for(int icg=0;icg<inPerGroup;icg++){
                        int srcC=(inBase+icg)*inPlane, wC=wOc+icg*kernelPlane;
                        for(int ky=0;ky<kernelH;ky++){
                            int iy=iy0+ky*dilationH; if(iy<0||iy>=input.height())continue;
                            int srcY=srcC+iy*input.width(), wY=wC+ky*kernelW;
                            for(int kx=0;kx<kernelW;kx++){
                                int ix=ix0+kx*dilationW; if(ix<0||ix>=input.width())continue;
                                sum+=(double)src[srcY+ix]*weights[wY+kx];
                            }
                        }
                    }
                    out[oc*outPlane+oy*outW+ox]=(float)sum;
                }
            }
        }
        return out;
    }
}
