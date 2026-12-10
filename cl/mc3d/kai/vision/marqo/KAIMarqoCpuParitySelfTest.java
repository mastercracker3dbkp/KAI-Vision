package cl.mc3d.kai.vision.marqo;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.io.IOException;
import java.util.Arrays;
import java.util.Map;

/** Cross-runtime test of Java CPU ViT against independently generated PyTorch/Pillow fixture. */
public final class KAIMarqoCpuParitySelfTest {
    private KAIMarqoCpuParitySelfTest() { }
    private static float[] parse(Path path) throws IOException {
        String[] cells=Files.readString(path).trim().split("\\s+");
        float[] f=new float[cells.length];
        for(int i=0;i<f.length;i++)f[i]=Float.parseFloat(cells[i]);
        return f;
    }
    static KAIMarqoVisionEncoder openTiny(KAIMarqoSafetensors sf)throws IOException {
        Map<String,KAIMarqoModelWeights.TensorInfo> meta=new java.util.LinkedHashMap<>();
        for(var e:sf.tensors().entrySet()) {
            var t=e.getValue();
            meta.put(e.getKey(),new KAIMarqoModelWeights.TensorInfo(t.name(),t.dtype(),t.shape(),t.elements(),t.bytes()));
        }
        return new KAIMarqoVisionEncoder(new KAIMarqoVisionEncoder.TensorSource() {
            public Map<String,KAIMarqoModelWeights.TensorInfo> tensors(){return meta;}
            public float[] readFloats(String n,long offset,int length)throws IOException{return sf.readFloats(n,offset,length);}
        },new KAIMarqoVisionEncoder.Spec(8,2,4,2,2,2,4));
    }
    public static void main(String[] args)throws Exception {
        if(args.length!=1)throw new IllegalArgumentException("Usage: KAIMarqoCpuParitySelfTest <fixture-dir>");
        Path root=Path.of(args[0]);
        BufferedImage image=ImageIO.read(root.resolve("mini-input.png").toFile());
        float[] actualImage=KAIMarqoImagePreprocessor.preprocess(image,8);
        float[] goldenImage=parse(root.resolve("mini-preprocess.txt"));
        if(actualImage.length!=goldenImage.length)throw new AssertionError("preprocess shape mismatch");
        float maxPre=0;int numBad=0;
        for(int i=0;i<actualImage.length;i++) {
            float err=Math.abs(actualImage[i]-goldenImage[i]);maxPre=Math.max(maxPre,err);
            if(err>0.016f)numBad++;
        }
        if(numBad>0)throw new AssertionError("Pillow preprocess mismatch: max="+maxPre+" count="+numBad);
        int additionalCases=0;
        for(int idx=0;idx<8;idx++) {
            BufferedImage sample=ImageIO.read(root.resolve("case-"+idx+".png").toFile());
            float[] got=KAIMarqoImagePreprocessor.preprocess(sample,8);
            float[] ref=parse(root.resolve("case-"+idx+"-expected.txt"));
            if(got.length!=ref.length)throw new AssertionError("PIL case "+idx+" shape");
            for(int j=0;j<got.length;j++) if(Math.abs(got[j]-ref[j])>0.016f)
                throw new AssertionError("PIL case "+idx+" pixel="+j+" actual="+got[j]+" ref="+ref[j]);
            additionalCases++;
        }
        float[] golden=parse(root.resolve("mini-embedding.txt"));
        try(KAIMarqoSafetensors sf=KAIMarqoSafetensors.open(root.resolve("mini-openclip.safetensors"))) {
            var encoder=openTiny(sf);
            String prior=System.getProperty("kai.vision.marqo.experimentalCpu");
            float[] actual;
            try {
                System.setProperty("kai.vision.marqo.experimentalCpu","true");
                actual=encoder.encodeExperimentalCpu(image);
            } finally {
                if(prior==null)System.clearProperty("kai.vision.marqo.experimentalCpu");
                else System.setProperty("kai.vision.marqo.experimentalCpu",prior);
            }
            if(actual.length!=golden.length)throw new AssertionError("embedding length");
            double mae=0,rms=0,cosA=0,cosB=0,dot=0;
            for(int i=0;i<actual.length;i++) {
                double dif=actual[i]-golden[i];mae=Math.max(mae,Math.abs(dif));rms+=dif*dif;
                dot+=actual[i]*golden[i];cosA+=actual[i]*actual[i];cosB+=golden[i]*golden[i];
            }
            rms=Math.sqrt(rms/actual.length);
            double cosine=dot/Math.sqrt(cosA*cosB);
            if(mae>0.008 || rms>0.005 || cosine<0.999)throw new AssertionError(
                "Python Torch reference embedding mismatch maxAbs="+mae+" rms="+rms+" cosine="+cosine+
                " java="+Arrays.toString(actual)+" reference="+Arrays.toString(golden));
            if(KAIMarqoAvailability.available())throw new AssertionError("CSF Marqo must remain disabled");
            System.out.println("[KAI-MARQO-CPU-PARITY] PASS pillowPreMaxAbs="+maxPre+
                " pilCases="+additionalCases+" torchEmbMaxAbs="+mae+" torchEmbRms="+rms+" cosine="+cosine+
                " reference=TINY_INDEPENDENT_CPU_ONLY officialModelCertified=false");
        }
    }
}
