package cl.mc3d.kai.vision;

import java.util.Map;

/** Focused deterministic CTC/locator contract test; no external neural weights required. */
public final class KAIPlateNeuralBackendSelfTest {
    private KAIPlateNeuralBackendSelfTest() { }

    public static void main(String[] args) {
        String charset="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        int classes=charset.length()+1, t=13;
        float[] logits=new float[t*classes];
        java.util.Arrays.fill(logits,-6f);
        // blank, A,A,blank,B,blank,C,blank,D,blank,1,1,2 -> ABCD12
        int[] seq={0,11,11,0,12,0,13,0,14,0,2,2,3};
        for(int i=0;i<t;i++) logits[i*classes+seq[i]]=7f;
        var tensor=new KAIYoloOnnxModel.Tensor(new int[]{1,t,classes},logits);
        var r=KAIPlateNeuralBackend.decodeBestCtc(Map.of("logits",tensor),charset,0,"SELFTEST");
        if(!"ABCD12".equals(r.rawText()))throw new AssertionError("CTC decode="+r.rawText());
        if(r.confidence()<0.95f)throw new AssertionError("confidence="+r.confidence());

        // Transposed output must decode identically.
        float[] tr=new float[classes*t];
        for(int i=0;i<t;i++)for(int c=0;c<classes;c++)tr[c*t+i]=logits[i*classes+c];
        var rt=KAIPlateNeuralBackend.decodeCtc(new KAIYoloOnnxModel.Tensor(new int[]{1,classes,t},tr),charset,0,"SELFTEST");
        if(!r.rawText().equals(rt.rawText()))throw new AssertionError("transposed CTC decode="+rt.rawText());


        // One-class decoded YOLOv8-style output [1,N,4+1] must be accepted for plate detection.
        float[] det=new float[12*5];
        det[0]=50f;det[1]=40f;det[2]=30f;det[3]=12f;det[4]=0.92f;
        var detOut=KAIYoloVehicleDecoder.decode(
                Map.of("output0",new KAIYoloOnnxModel.Tensor(new int[]{1,12,5},det)),
                new KAIYoloVehicleDecoder.Geometry(100,80,100,80,1f,0f,0f),
                new KAIYoloVehicleDecoder.Config(0.25f,0.45f,java.util.Set.of(0),Boolean.FALSE));
        if(detOut.size()!=1)throw new AssertionError("one-class YOLO decode size="+detOut.size());
        if(detOut.get(0).classId()!=0)throw new AssertionError("one-class YOLO class="+detOut.get(0).classId());

        System.out.println("[KAI-ANPR-NEURAL-SELFTEST] PASS text="+r.rawText()+" confidence="+r.confidence()+" timesteps="+r.timesteps()+" classes="+r.classes()+" oneClassYolo="+detOut.size()+" version="+KAIPlateNeuralBackend.BUILD);
    }
}
