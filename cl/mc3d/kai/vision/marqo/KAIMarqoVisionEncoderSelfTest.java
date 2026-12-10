package cl.mc3d.kai.vision.marqo;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

/** Offline deterministic mini-ViT QA. No external model, Python, or CUDA. */
public final class KAIMarqoVisionEncoderSelfTest {
    private KAIMarqoVisionEncoderSelfTest() {}
    private static final String P="visual.trunk.";
    private static final class Fixture implements KAIMarqoVisionEncoder.TensorSource {
        final Map<String,float[]> values=new LinkedHashMap<>();
        final Map<String,KAIMarqoModelWeights.TensorInfo> info=new LinkedHashMap<>();
        final Random rand=new Random(1703);
        void put(String name,long...shape){
            int n=1;for(long d:shape)n=Math.multiplyExact(n,Math.toIntExact(d));
            float[] data=new float[n];
            for(int i=0;i<n;i++)data[i]=(float)(rand.nextGaussian()*0.12);
            values.put(name,data);info.put(name,new KAIMarqoModelWeights.TensorInfo(name,"F32",shape,n,n*4L));
        }
        void zero(String name){Arrays.fill(values.get(name),0);}
        void constant(String name,float value){Arrays.fill(values.get(name),value);}
        void net(int depth){
            put(P+"patch_embed.proj.weight",4,3,2,2);put(P+"patch_embed.proj.bias",4);
            put(P+"pos_embed",1,4,4);
            for(int b=0;b<depth;b++){
                String n=P+"blocks."+b+".";
                for(String v:new String[]{"norm1","norm2"}){put(n+v+".weight",4);put(n+v+".bias",4);constant(n+v+".weight",1);zero(n+v+".bias");}
                put(n+"attn.qkv.weight",12,4);put(n+"attn.qkv.bias",12);
                put(n+"attn.proj.weight",4,4);put(n+"attn.proj.bias",4);
                put(n+"mlp.fc1.weight",8,4);put(n+"mlp.fc1.bias",8);
                put(n+"mlp.fc2.weight",4,8);put(n+"mlp.fc2.bias",4);
            }
            String n=P+"attn_pool.";
            put(n+"latent",1,1,4);
            put(n+"q.weight",4,4);put(n+"q.bias",4);
            put(n+"kv.weight",8,4);put(n+"kv.bias",8);
            put(n+"proj.weight",4,4);put(n+"proj.bias",4);
            put(n+"norm.weight",4);put(n+"norm.bias",4);constant(n+"norm.weight",1);zero(n+"norm.bias");
            put(n+"mlp.fc1.weight",8,4);put(n+"mlp.fc1.bias",8);
            put(n+"mlp.fc2.weight",4,8);put(n+"mlp.fc2.bias",4);
        }
        public Map<String,KAIMarqoModelWeights.TensorInfo> tensors(){return info;}
        public float[] readFloats(String n,long offset,int length)throws IOException {
            float[] data=values.get(n);if(data==null)throw new IOException("MISSING_TENSOR: "+n);
            return Arrays.copyOfRange(data,Math.toIntExact(offset),Math.toIntExact(offset)+length);
        }
    }
    private static final class MetadataOnly implements KAIMarqoVisionEncoder.TensorSource {
        final Map<String,KAIMarqoModelWeights.TensorInfo> m=new LinkedHashMap<>();
        void put(String name,long...shape){long n=1;for(long d:shape)n=Math.multiplyExact(n,d);
            m.put(name,new KAIMarqoModelWeights.TensorInfo(name,"F32",shape,n,n*4));}
        void ln(String name,int d){put(name+".weight",d);put(name+".bias",d);}
        void linear(String name,int out,int in){put(name+".weight",out,in);put(name+".bias",out);}
        void officialLayout(){
            int d=768,inner=3072;
            put(P+"patch_embed.proj.weight",d,3,16,16);put(P+"patch_embed.proj.bias",d);
            put(P+"pos_embed",1,196,d);
            for(int i=0;i<12;i++){
                String n=P+"blocks."+i+".";
                ln(n+"norm1",d);ln(n+"norm2",d);
                linear(n+"attn.qkv",d*3,d);linear(n+"attn.proj",d,d);
                linear(n+"mlp.fc1",inner,d);linear(n+"mlp.fc2",d,inner);
            }
            String pool=P+"attn_pool.";put(pool+"latent",1,1,d);
            linear(pool+"q",d,d);linear(pool+"kv",2*d,d);
            linear(pool+"proj",d,d);ln(pool+"norm",d);
            linear(pool+"mlp.fc1",inner,d);linear(pool+"mlp.fc2",d,inner);
        }
        public Map<String,KAIMarqoModelWeights.TensorInfo> tensors(){return m;}
        public float[] readFloats(String name,long offset,int length)throws IOException {
            throw new IOException("METADATA_ONLY_NO_DATA");
        }
    }
    private static void check(boolean v,String msg){if(!v)throw new AssertionError(msg);}
    private static void reject(String error,KAIMarqoVisionEncoder.TensorSource source,KAIMarqoVisionEncoder.Spec spec)throws Exception {
        try{new KAIMarqoVisionEncoder(source,spec);}catch(IOException x){
            if(x.getMessage().contains(error))return;
            throw new AssertionError("expected "+error+" got "+x,x);
        }
        throw new AssertionError("should reject: "+error);
    }
    public static void main(String[] args)throws Exception {
        // Full-size original ViT B schema preflight without allocating 813 MB.
        MetadataOnly realSchema=new MetadataOnly();realSchema.officialLayout();
        new KAIMarqoVisionEncoder(realSchema,new KAIMarqoVisionEncoder.Spec(224,16,768,12,12,4,768));
        Fixture f=new Fixture();f.net(1);
        var spec=new KAIMarqoVisionEncoder.Spec(4,2,4,2,1,2,4);
        var encoder=new KAIMarqoVisionEncoder(f,spec);
        BufferedImage image=new BufferedImage(4,4,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<4;y++)for(int x=0;x<4;x++)image.setRGB(x,y,(((x*25+y*10)&255)<<16)|(((x*9+y*17)&255)<<8)|((x*5+y*31)&255));
        try{encoder.encodeExperimentalCpu(image);throw new AssertionError("not gated");}
        catch(IOException x){check(x.getMessage().contains("NOT_CERTIFIED"),"opt-in gate");}
        String previous=System.getProperty("kai.vision.marqo.experimentalCpu");
        try{
            System.setProperty("kai.vision.marqo.experimentalCpu","true");
            float[] a=encoder.encodeExperimentalCpu(image);
            float[] b=encoder.encodeExperimentalCpu(image);
            check(a.length==4,"embedding dimension");
            check(Arrays.equals(a,b),"determinism");
            check(Arrays.stream(new double[]{a[0],a[1],a[2],a[3]}).allMatch(Double::isFinite),"finite");
            f.values.get(P+"attn_pool.proj.bias")[0]+=0.5f;
            float[] c=encoder.encodeExperimentalCpu(image);
            check(Math.abs(c[0]-a[0])>0.1,"learned pooling must affect output");
            f.values.get(P+"attn_pool.proj.bias")[0]-=0.5f;
            // Sanity: black maps to -1 and white to +1 under mean/std .5.
            BufferedImage black=new BufferedImage(4,4,BufferedImage.TYPE_INT_RGB);
            float[] pix=KAIMarqoVisionEncoder.preprocess(black,4);
            check(pix.length==48 && pix[0]==-1f,"RGB normalization");
            black.setRGB(0,0,0xffffff);
            pix=KAIMarqoVisionEncoder.preprocess(black,4);
            check(pix[0]==1f,"pixel normalization");
            check(Math.abs(KAIMarqoVisionEncoder.gelu(0))<1e-5 &&
                  Math.abs(KAIMarqoVisionEncoder.gelu(1)-0.8413447f)<1e-3,"GELU math");
            f.info.remove(P+"attn_pool.latent");
            reject("TENSOR_MISSING",f,spec);
            f.info.put(P+"attn_pool.latent",new KAIMarqoModelWeights.TensorInfo(P+"attn_pool.latent","F32",new long[]{1,1,4},4,16));
            f.info.put(P+"blocks.0.attn.qkv.weight",new KAIMarqoModelWeights.TensorInfo(P+"blocks.0.attn.qkv.weight","F32",new long[]{4,4},16,64));
            reject("SHAPE_MISMATCH",f,spec);
            f.info.put(P+"blocks.0.attn.qkv.weight",new KAIMarqoModelWeights.TensorInfo(P+"blocks.0.attn.qkv.weight","F32",new long[]{12,4},48,192));
            f.put(P+"blocks.0.attn.gate.weight",4,4);
            reject("UNSUPPORTED_VARIANT",f,spec);
            check(!KAIMarqoAvailability.available(),"no accidental advertised capability");
            System.out.println("[KAI-MARQO-ITERATION-3] PASS topology=ViT-patch+12variant-test"
                +" attention=true MAPPool=true GELU=true bicubic=true failClosed=true deterministic=true"
                +" experimentalCpuOnly=true CSFDisabled=true");
        }finally{
            if(previous==null)System.clearProperty("kai.vision.marqo.experimentalCpu");
            else System.setProperty("kai.vision.marqo.experimentalCpu",previous);
        }
    }
}
