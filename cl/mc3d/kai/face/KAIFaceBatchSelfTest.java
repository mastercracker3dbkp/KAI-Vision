package cl.mc3d.kai.face;

import java.util.ArrayList;
import java.util.List;

/** V6.32.0 batch contract/planner regression test without model weights. */
public final class KAIFaceBatchSelfTest {
    public static void main(String[] args) {
        KAIFaceEmbeddingModel fake = new KAIFaceEmbeddingModel() {
            public float[] embed(KAIFaceTensor t) {
                float[] e=new float[128]; e[0]=t.data()[0]; return e;
            }
            public int preferredBatchSize(){ return 8; }
            public String batchBackend(){ return "FAKE_BATCH"; }
        };
        if (KAIFaceBatchPlanner.choose(23,fake)!=8) throw new AssertionError("planner");
        List<KAIFaceTensor> in=new ArrayList<>();
        for(int n=0;n<5;n++){float[] d=new float[3*112*112];d[0]=n;in.add(new KAIFaceTensor(3,112,112,d));}
        List<float[]> out=fake.embedBatch(in);
        if(out.size()!=5 || out.get(4)[0]!=4f) throw new AssertionError("batch contract");
        System.out.println("[KAI-FACE-BATCH-SELFTEST] PASS faces=5 preferred=8 version=V6.32.0");
    }
}
