package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.Arrays;
import java.util.Map;
import java.util.LinkedHashMap;

/**
 * Experimental, server-only, direct-checkpoint SigLIP ViT visual forward for
 * Marqo Ecommerce B. This is deliberately NOT connected to CSF/YOLOX/OCR or
 * KAIMarqoAvailability. Iteration 4 must establish official-reference parity.
 *
 * Checkpoint source: original OpenCLIP .safetensors / supported PyTorch ZIP.
 * Topology: patch16 -> pos_embed -> 12 pre-norm transformer blocks ->
 * MAP attention pooling (latent/q/kv/proj/norm/mlp), optional final fc_norm.
 * All operations use Java arrays (CPU reference); CUDA is a later iteration.
 */
public final class KAIMarqoVisionEncoder {
    private static final int MAX_READ_WINDOW=262_144;
    private static final int MAX_TOKENS=256;
    private final TensorSource source;
    private final Spec spec;
    private final String prefix;
    private final boolean clsToken;
    // Cache immutable decoded CPU tensors for repeated images. This is an
    // experimental encoder-local cache, never shared with legacy KAI models.
    // Resource control: upper bound (MiB), zero disables caching entirely.
    private final long cpuWeightCacheLimitBytes;
    private final Map<String,float[]> cpuWeightCache = new LinkedHashMap<>(32, .75f, true);
    private long cpuWeightCacheBytes;
    // The active accelerator is confined to the calling thread and a single image.
    // It must never be shared with legacy KAI-Vision/YOLOX/FastReID paths.
    private final ThreadLocal<KAIMarqoDenseBackend> activeDense = new ThreadLocal<>();

    /** Exposed only as a read-only adapter; never loads Python or changes weights. */
    interface TensorSource {
        Map<String, KAIMarqoModelWeights.TensorInfo> tensors();
        float[] readFloats(String name,long offset,int length) throws IOException;
    }
    record Spec(int image,int patch,int width,int heads,int layers,int mlp,int embedding) {
        Spec {
            if (image<=0||patch<=0||image%patch!=0||width<=0||heads<=0||width%heads!=0||
                layers<0||layers>24||mlp<=0||mlp>8||embedding<=0||embedding>4096 ||
                (long)(image/patch)*(image/patch)>MAX_TOKENS)
                throw new IllegalArgumentException("MARQO_VISUAL_SPEC_INVALID");
        }
        int patches() { return (image/patch)*(image/patch); }
    }

    public static KAIMarqoVisionEncoder inspect(KAIMarqoModelWeights weights) throws IOException {
        if (weights==null) throw new IOException("MARQO_VISUAL_WEIGHTS_REQUIRED");
        KAIMarqoModelWeights.Profile p=weights.profile();
        if (!p.modelId().equals(KAIMarqoModelWeights.MODEL_ID) || p.imageSize()!=224 ||
            p.embeddingDimensions()!=768 || !p.visualArchitecture().equals("vit_base_patch16_siglip_224"))
            throw new IOException("MARQO_VISUAL_UNSUPPORTED_PROFILE");
        return new KAIMarqoVisionEncoder(new TensorSource() {
            public Map<String, KAIMarqoModelWeights.TensorInfo> tensors(){return weights.tensors();}
            public float[] readFloats(String n,long i,int c) throws IOException{return weights.readFloats(n,i,c);}
        },new Spec(224,16,768,12,12,4,768));
    }

    // Isolated reduced-shape fixture entry point. Package-private, no production wiring.
    KAIMarqoVisionEncoder(TensorSource source,Spec spec) throws IOException {
        this.source=source;this.spec=spec;
        long budgetMiB = Long.getLong("kai.vision.marqo.cpu.weightCacheMiB", 0L);
        if (budgetMiB < 0 || budgetMiB > 1024)
            throw new IOException("MARQO_CPU_WEIGHT_CACHE_BUDGET_INVALID");
        this.cpuWeightCacheLimitBytes = budgetMiB * 1024L * 1024L;
        this.prefix=choosePrefix(source.tensors());
        // SigLIP has no class token in the official topology. Fail closed otherwise.
        this.clsToken=source.tensors().containsKey(prefix+"cls_token");
        if (clsToken) throw new IOException("MARQO_VISUAL_UNEXPECTED_CLASS_TOKEN");
        validate();
    }
    private static String choosePrefix(Map<String,?> ts) throws IOException {
        if (ts.containsKey("visual.trunk.patch_embed.proj.weight"))return "visual.trunk.";
        if (ts.containsKey("visual.patch_embed.proj.weight"))return "visual.";
        throw new IOException("MARQO_VISUAL_PATCH_EMBED_MISSING");
    }
    private boolean contains(String n){return source.tensors().containsKey(n);}
    private String choose(String primary,String alternate) throws IOException {
        if (contains(primary)) return primary;
        if (alternate!=null && contains(alternate)) return alternate;
        throw new IOException("MARQO_VISUAL_TENSOR_MISSING: "+primary);
    }
    private void expect(String name,long... dims) throws IOException {
        KAIMarqoModelWeights.TensorInfo t=source.tensors().get(name);
        if (t==null) throw new IOException("MARQO_VISUAL_TENSOR_MISSING: "+name);
        if (!Arrays.equals(t.shape(),dims)) throw new IOException("MARQO_VISUAL_SHAPE_MISMATCH: "+name+
            " expected="+Arrays.toString(dims)+" actual="+Arrays.toString(t.shape()));
        if (!(t.dtype().equals("F32")||t.dtype().equals("F16")||t.dtype().equals("BF16")||t.dtype().equals("F64")))
            throw new IOException("MARQO_VISUAL_DTYPE_UNSUPPORTED: "+name);
    }
    private void optional(String n,long...dims)throws IOException {if(contains(n))expect(n,dims);}
    private void linearShape(String prefix,int out,int in) throws IOException {
        expect(prefix+".weight",out,in);optional(prefix+".bias",out);
    }
    private void normShape(String n,int width)throws IOException {
        expect(n+".weight",width);optional(n+".bias",width);
    }
    private void validate() throws IOException {
        int d=spec.width(), hidden=d*spec.mlp();
        expect(prefix+"patch_embed.proj.weight",d,3,spec.patch(),spec.patch());
        optional(prefix+"patch_embed.proj.bias",d);
        String pe=prefix+"pos_embed";
        long[] pos=source.tensors().getOrDefault(pe,
            new KAIMarqoModelWeights.TensorInfo(pe,"F32",new long[0],0,0)).shape();
        if (!(Arrays.equals(pos,new long[]{1,spec.patches(),d}) || Arrays.equals(pos,new long[]{spec.patches(),d})))
            throw new IOException("MARQO_VISUAL_POSITION_SHAPE: "+Arrays.toString(pos));
        optional(prefix+"norm_pre.weight",d);optional(prefix+"norm_pre.bias",d);
        for(int b=0;b<spec.layers();b++){
            String n=prefix+"blocks."+b+".";
            normShape(n+"norm1",d);normShape(n+"norm2",d);
            linearShape(n+"attn.qkv",d*3,d);linearShape(n+"attn.proj",d,d);
            linearShape(n+"mlp.fc1",hidden,d);linearShape(n+"mlp.fc2",d,hidden);
            optional(n+"ls1.gamma",d);optional(n+"ls2.gamma",d);
            // Models requiring q/k normalization or gated MLP must be explicitly implemented.
            for(String unsupported:new String[]{"attn.q_norm.weight","attn.k_norm.weight","attn.gate.weight",
                    "mlp.fc3.weight","norm3.weight"}) if(contains(n+unsupported))
                throw new IOException("MARQO_VISUAL_UNSUPPORTED_VARIANT: "+n+unsupported);
        }
        // For timm's map pooling, learned latent + q/kv/proj + residual MLP is mandatory.
        String p=prefix+"attn_pool.";
        expect(p+"latent",1,1,d);
        linearShape(p+"q",d,d);linearShape(p+"kv",2*d,d);
        linearShape(p+"proj",d,d);
        normShape(p+"norm",d);
        linearShape(p+"mlp.fc1",hidden,d);linearShape(p+"mlp.fc2",d,hidden);
        optional(prefix+"norm.weight",d);optional(prefix+"norm.bias",d);
        optional(prefix+"fc_norm.weight",d);optional(prefix+"fc_norm.bias",d);
        // Direct encoder output is width=768 for the selected model. A projecting
        // head would change the graph; must never be silently ignored.
        for(String extra:new String[]{"head.weight","head.bias","proj.weight","proj.bias"})
            if(contains(prefix+extra)) throw new IOException("MARQO_VISUAL_UNSUPPORTED_OUTPUT_HEAD: "+extra);
    }

    /**
     * CPU reference only. Returns the raw visual embedding; normalization/cosine
     * belongs to the later product-retrieval stage. Not production certified.
     */
    public float[] encodeExperimentalCpu(BufferedImage image) throws IOException {
        return encodeExperimentalHybrid(image, null);
    }

    /**
     * Experimental hybrid CUDA route. Only affine projections use Phoenix
     * gemm1; patch embedding, attention, norms, softmax, GELU and MAP reduction
     * remain the proven CPU reference. A failure must cause a full-image CPU
     * replay, not reuse partially mutated activations.
     * Never publish this method as a CSF capability before full model parity.
     */
    float[] encodeExperimentalHybrid(BufferedImage image, KAIMarqoDenseBackend accelerator) throws IOException {
        if (activeDense.get() != null) throw new IOException("MARQO_REENTRANT_INFERENCE");
        if (accelerator != null) activeDense.set(accelerator);
        try { return encodeExperimentalCore(image); }
        finally { activeDense.remove(); }
    }

    private float[] encodeExperimentalCore(BufferedImage image) throws IOException {
        if (!Boolean.getBoolean("kai.vision.marqo.experimentalCpu"))
            throw new IOException("MARQO_VISUAL_CPU_NOT_CERTIFIED: explicit test-only opt-in required");
        if(image==null)throw new IOException("MARQO_VISUAL_IMAGE_REQUIRED");
        int d=spec.width(), size=spec.image(), patch=spec.patch(), grid=size/patch;
        // Pillow-equivalent RGB BICUBIC resize/squash, antialias for downsampling.
        float[] planar=preprocess(image,size);
        float[] conv=weight(prefix+"patch_embed.proj.weight",d*3*patch*patch);
        float[] bias=maybe(prefix+"patch_embed.proj.bias",d);
        float[][] tokens=new float[spec.patches()][d];
        for(int yy=0;yy<grid;yy++) for(int xx=0;xx<grid;xx++){
            float[] out=tokens[yy*grid+xx];
            for(int ch=0;ch<d;ch++){
                double v=bias==null?0:bias[ch];
                int wi=ch*3*patch*patch;
                for(int c=0;c<3;c++) for(int y=0;y<patch;y++) for(int x=0;x<patch;x++)
                    v+=planar[(c*size+yy*patch+y)*size+xx*patch+x]*conv[wi++];
                out[ch]=(float)v;
            }
        }
        float[] pos=weight(prefix+"pos_embed",spec.patches()*d);
        for(int t=0;t<tokens.length;t++)for(int j=0;j<d;j++)tokens[t][j]+=pos[t*d+j];
        if(contains(prefix+"norm_pre.weight"))tokens=norm(tokens,prefix+"norm_pre");
        for(int b=0;b<spec.layers();b++){
            String n=prefix+"blocks."+b+".";
            float[][] att=attention(norm(tokens,n+"norm1"),n+"attn",spec.heads());
            float[] ls1=maybe(n+"ls1.gamma",d);
            tokens=add(tokens,att,ls1);
            float[][] ff=mlp(norm(tokens,n+"norm2"),n+"mlp",spec.mlp());
            float[] ls2=maybe(n+"ls2.gamma",d);
            tokens=add(tokens,ff,ls2);
        }
        if(contains(prefix+"norm.weight"))tokens=norm(tokens,prefix+"norm");
        float[] pooled=mapPool(tokens,prefix+"attn_pool.");
        if(contains(prefix+"fc_norm.weight"))pooled=norm(new float[][]{pooled},prefix+"fc_norm")[0];
        if(pooled.length!=spec.embedding())throw new IOException("MARQO_VISUAL_DIMENSION_MISMATCH");
        for(float v:pooled)if(!Float.isFinite(v))throw new IOException("MARQO_VISUAL_NONFINITE_OUTPUT");
        return pooled;
    }

    private synchronized float[] weight(String name,int elements)throws IOException {
        var t=source.tensors().get(name);
        if(t==null||t.elements()!=elements)throw new IOException("MARQO_VISUAL_READ_SHAPE: "+name);
        float[] cached=cpuWeightCache.get(name);
        if(cached!=null) {
            if(cached.length!=elements)throw new IOException("MARQO_CPU_WEIGHT_CACHE_SHAPE");
            return cached; // Read-only by all CPU and Phoenix CUDA operators.
        }
        float[] arr=new float[elements];
        for(int at=0;at<elements;at+=MAX_READ_WINDOW){
            int count=Math.min(MAX_READ_WINDOW,elements-at);
            System.arraycopy(source.readFloats(name,at,count),0,arr,at,count);
        }
        long bytes=4L*elements;
        if(cpuWeightCacheLimitBytes>0 && bytes<=cpuWeightCacheLimitBytes){
            // LRU eviction bounds heap occupancy even on models with more
            // tensors than available cache; no model-wide eager allocation.
            while(cpuWeightCacheBytes>cpuWeightCacheLimitBytes-bytes && !cpuWeightCache.isEmpty()){
                var iterator=cpuWeightCache.entrySet().iterator();
                var eldest=iterator.next();
                cpuWeightCacheBytes-=4L*eldest.getValue().length;
                iterator.remove();
            }
            cpuWeightCache.put(name,arr);
            cpuWeightCacheBytes+=bytes;
        }
        return arr;
    }
    synchronized long cachedTensorBytesForDiagnostics(){return cpuWeightCacheBytes;}
    private float[] maybe(String name,int elements)throws IOException{return contains(name)?weight(name,elements):null;}
    private float[][] dense(float[][] x,String layer,int input,int output)throws IOException {
        float[] w=weight(layer+"weight",input*output),b=maybe(layer+"bias",output);
        KAIMarqoDenseBackend backend=activeDense.get();
        if (backend!=null) {
            try {
                float[][] accelerated=backend.linear(layer,x,w,b,input,output);
                if (accelerated!=null) {
                    if (accelerated.length!=x.length) throw new IllegalStateException("MARQO_CUDA_ROWS_MISMATCH");
                    for (float[] row:accelerated) {
                        if (row==null||row.length!=output) throw new IllegalStateException("MARQO_CUDA_SHAPE_MISMATCH");
                        for (float v:row) if (!Float.isFinite(v)) throw new IllegalStateException("MARQO_CUDA_NONFINITE");
                    }
                    return accelerated;
                }
            } catch (IOException | RuntimeException ex) {throw ex;}
            catch (Exception ex) {throw new IOException("MARQO_CUDA_DENSE_FAILED: "+layer,ex);}
        }
        float[][] y=new float[x.length][output];
        for(int t=0;t<x.length;t++)for(int o=0;o<output;o++){
            double v=b==null?0:b[o];int off=o*input;
            for(int j=0;j<input;j++)v+=x[t][j]*w[off+j];
            y[t][o]=(float)v;
        }
        return y;
    }
    private float[][] norm(float[][] x,String layer)throws IOException {
        int d=x[0].length;float[] w=weight(layer+".weight",d),b=maybe(layer+".bias",d);
        float[][] y=new float[x.length][d];
        for(int i=0;i<x.length;i++){
            double mean=0,variance=0;
            for(float f:x[i])mean+=f;
            mean/=d;
            for(float f:x[i])variance+=(f-mean)*(f-mean);
            double scale=1.0/Math.sqrt(variance/d+1e-6);
            for(int j=0;j<d;j++)y[i][j]=(float)((x[i][j]-mean)*scale*w[j]+(b==null?0:b[j]));
        }
        return y;
    }
    private static float[][] add(float[][] x,float[][] y,float[] ls){
        int d=x[0].length;float[][] out=new float[x.length][d];
        for(int t=0;t<x.length;t++)for(int j=0;j<d;j++)
            out[t][j]=x[t][j]+y[t][j]*(ls==null?1:ls[j]);
        return out;
    }
    private float[][] mlp(float[][] x,String layer,int ratio)throws IOException {
        int d=x[0].length;
        float[][] h=dense(x,layer+".fc1.",d,d*ratio);
        for(float[] row:h)for(int j=0;j<row.length;j++)row[j]=gelu(row[j]);
        return dense(h,layer+".fc2.",d*ratio,d);
    }
    static float gelu(float x){
        return (float)(0.5*x*(1+erf(x/Math.sqrt(2))));
    }
    // Java 21 has no Math.erf; deterministic approximation with max error ~1.5e-7.
    private static double erf(double x){
        double sign=x<0?-1:1; x=Math.abs(x);
        double t=1/(1+0.3275911*x);
        return sign*(1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x));
    }
    private float[][] attention(float[][] x,String layer,int heads)throws IOException {
        int n=x.length,d=x[0].length,headDim=d/heads;
        float[][] qkv=dense(x,layer+".qkv.",d,3*d);
        float[][] joint=new float[n][d];
        for(int h=0;h<heads;h++)for(int i=0;i<n;i++){
            double[] scores=new double[n];double max=Double.NEGATIVE_INFINITY;
            for(int j=0;j<n;j++){
                double v=0;
                for(int a=0;a<headDim;a++)v+=qkv[i][h*headDim+a]*qkv[j][d+h*headDim+a];
                scores[j]=v/Math.sqrt(headDim);max=Math.max(max,scores[j]);
            }
            double sum=0;
            for(int j=0;j<n;j++){scores[j]=Math.exp(scores[j]-max);sum+=scores[j];}
            for(int a=0;a<headDim;a++){
                double v=0;for(int j=0;j<n;j++)v+=scores[j]/sum*qkv[j][2*d+h*headDim+a];
                joint[i][h*headDim+a]=(float)v;
            }
        }
        return dense(joint,layer+".proj.",d,d);
    }
    private float[] mapPool(float[][] x,String pool)throws IOException {
        int n=x.length,d=x[0].length,headDim=d/spec.heads();
        float[][] query=dense(new float[][]{weight(pool+"latent",d)},pool+"q.",d,d);
        float[][] kv=dense(x,pool+"kv.",d,d*2);
        float[][] combined=new float[1][d];
        for(int h=0;h<spec.heads();h++){
            double[] scores=new double[n];double max=Double.NEGATIVE_INFINITY;
            for(int i=0;i<n;i++){
                double v=0;
                for(int j=0;j<headDim;j++)v+=query[0][h*headDim+j]*kv[i][h*headDim+j];
                scores[i]=v/Math.sqrt(headDim);max=Math.max(max,scores[i]);
            }
            double sum=0;for(int i=0;i<n;i++){scores[i]=Math.exp(scores[i]-max);sum+=scores[i];}
            for(int j=0;j<headDim;j++){
                double v=0;for(int i=0;i<n;i++)v+=scores[i]/sum*kv[i][d+h*headDim+j];
                combined[0][h*headDim+j]=(float)v;
            }
        }
        float[][] projected=dense(combined,pool+"proj.",d,d);
        float[][] residual=mlp(norm(projected,pool+"norm"),pool+"mlp",spec.mlp());
        return add(projected,residual,null)[0];
    }

    static float[] preprocess(BufferedImage source,int size){
        return KAIMarqoImagePreprocessor.preprocess(source,size);
    }
}
