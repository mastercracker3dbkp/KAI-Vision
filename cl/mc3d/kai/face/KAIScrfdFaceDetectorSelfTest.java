package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.LinkedHashMap;
import java.util.Map;

/** V6.32.0 deterministic SCRFD decode/NMS/landmark/failover self-test. */
public final class KAIScrfdFaceDetectorSelfTest {
    private KAIScrfdFaceDetectorSelfTest() { }

    public static void main(String[] args) {
        KAIScrfdInferenceModel fake = new KAIScrfdInferenceModel() {
            @Override public Run run(float[] input, int w, int h) {
                if (w != 64 || h != 64 || input.length != 3*64*64) throw new AssertionError("input shape");
                int n8=8*8*2, n16=4*4*2, n32=2*2*2;
                float[] s8=new float[n8],s16=new float[n16],s32=new float[n32];
                float[] b8=new float[n8*4],b16=new float[n16*4],b32=new float[n32*4];
                float[] k8=new float[n8*10],k16=new float[n16*10],k32=new float[n32*10];
                // cell (3,2): row=(2*8+3)*2 = 38. Two anchors intentionally overlap.
                int r=38; s8[r]=0.95f; s8[r+1]=0.80f;
                for(int rr:r==38?new int[]{r,r+1}:new int[0]) {
                    int bi=rr*4; b8[bi]=1f;b8[bi+1]=1f;b8[bi+2]=1f;b8[bi+3]=1f;
                    int ki=rr*10;
                    // around center (24,16), values are offsets in stride units.
                    float[] q={-0.35f,-0.20f, 0.35f,-0.18f, 0f,0.05f, -0.25f,0.42f, 0.25f,0.44f};
                    System.arraycopy(q,0,k8,ki,10);
                }
                Map<String,Tensor> out=new LinkedHashMap<>();
                out.put("score_8", new Tensor(new int[]{1,n8,1},s8));
                out.put("score_16",new Tensor(new int[]{1,n16,1},s16));
                out.put("score_32",new Tensor(new int[]{1,n32,1},s32));
                out.put("bbox_8",new Tensor(new int[]{1,n8,4},b8));
                out.put("bbox_16",new Tensor(new int[]{1,n16,4},b16));
                out.put("bbox_32",new Tensor(new int[]{1,n32,4},b32));
                out.put("kps_8",new Tensor(new int[]{1,n8,10},k8));
                out.put("kps_16",new Tensor(new int[]{1,n16,10},k16));
                out.put("kps_32",new Tensor(new int[]{1,n32,10},k32));
                return new Run(out,1.25,backendId());
            }
            @Override public String backendId(){return "FAKE_SCRFD";}
        };
        KAIScrfdFaceDetector detector=new KAIScrfdFaceDetector(fake,
                new KAIScrfdFaceDetector.Config(64,64,0.5f,0.4,100,20));
        BufferedImage image=new BufferedImage(64,64,BufferedImage.TYPE_INT_RGB);
        KAIFaceDetector.DetectionBatch b=detector.detectFaces(image);
        if(b.detections().size()!=1)throw new AssertionError("expected one NMS face got "+b.detections());
        if(b.duplicatesSuppressed()!=1)throw new AssertionError("expected one suppressed got "+b.duplicatesSuppressed());
        KAIFaceDetection d=b.detections().get(0);
        if(d.x()!=16||d.y()!=8||d.width()!=16||d.height()!=16)throw new AssertionError("bbox "+d);
        if(Math.abs(d.score()-0.95)>1e-6||!d.hasLandmarks5())throw new AssertionError("score/landmarks "+d);
        if(Math.abs(d.landmarks().leftEyeX()-21.2f)>0.02f||Math.abs(d.landmarks().rightEyeX()-26.8f)>0.02f)
            throw new AssertionError("landmark decode "+d.landmarks());

        KAIFaceDetector primary=new KAIFaceDetector(){
            public DetectionBatch detectFaces(BufferedImage i){throw new IllegalStateException("synthetic neural failure");}
            public String backendId(){return "BROKEN_NEURAL";}
        };
        KAIFaceDetector fallback=new KAIFaceDetector(){
            public DetectionBatch detectFaces(BufferedImage i){return new DetectionBatch(java.util.List.of(d),"FAKE_HAAR",64,64,0.1,0,"fallback");}
            public String backendId(){return "FAKE_HAAR";}
        };
        KAIFaceDetector.DetectionBatch fb=new KAIAutoFaceDetector(primary,fallback).detectFaces(image);
        if(!fb.backend().startsWith("AUTO_FAILOVER/"))throw new AssertionError("failover backend "+fb.backend());
        System.out.println("[KAI-SCRFD-SELFTEST] PASS faces="+b.detections().size()+" suppressed="+b.duplicatesSuppressed()+
                " bbox="+d.x()+","+d.y()+","+d.width()+","+d.height()+" landmarks=true failover=true version=V6.32.0");
    }
}
