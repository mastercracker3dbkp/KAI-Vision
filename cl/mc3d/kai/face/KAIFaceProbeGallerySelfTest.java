package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.List;

/** V6.32.0 exact multi-reference matching test; no real ONNX/CUDA required. */
public final class KAIFaceProbeGallerySelfTest {
    private KAIFaceProbeGallerySelfTest() { }

    public static void main(String[] args) {
        BufferedImage green = new BufferedImage(112, 112, BufferedImage.TYPE_INT_RGB);
        for (int y=0; y<112; y++) for (int x=0; x<112; x++) green.setRGB(x,y,0x0000ff00);

        KAIFaceEmbeddingModel fake = tensor -> {
            float[] d=tensor.data(); int plane=tensor.height()*tensor.width();
            double r=0,g=0;
            for(int i=0;i<plane;i++){r+=d[i];g+=d[plane+i];}
            float rf=(float)(r/plane), gf=(float)(g/plane);
            double n=Math.sqrt((double)rf*rf+(double)gf*gf);
            return n==0?new float[]{0f,0f}:new float[]{(float)(rf/n),(float)(gf/n)};
        };
        KAIFaceDetection face = new KAIFaceDetection(0,0,112,112,5,1.0,"FAKE_GALLERY_DETECTOR");
        KAIFaceDetector detector = new KAIFaceDetector() {
            public DetectionBatch detectFaces(BufferedImage frame) {
                return new DetectionBatch(List.of(face), backendId(), frame.getWidth(), frame.getHeight(), 0.01, 0, "gallery-selftest");
            }
            public String backendId(){return "FAKE_GALLERY_DETECTOR";}
        };
        KAIFaceSearchEngine engine = new KAIFaceSearchEngine(fake, detector, null, KAIFaceQualityGate.disabled());
        KAIFaceSearchEngine.Probe frontal = new KAIFaceSearchEngine.Probe(new float[]{1f,0f}, null,
                KAIFaceImagePreparation.Mode.ALREADY_112,false,112,112);
        KAIFaceSearchEngine.Probe profile = new KAIFaceSearchEngine.Probe(new float[]{0f,1f}, null,
                KAIFaceImagePreparation.Mode.ALREADY_112,false,112,112);

        KAIFaceSearchEngine.SearchResult single = engine.searchFrame(frontal, green);
        if (single.hits().get(0).matched()) throw new AssertionError("single frontal reference should not match green/profile synthetic candidate");

        KAIFaceProbeGallery gallery = new KAIFaceProbeGallery(List.of(
                new KAIFaceProbeGallery.Reference(0,null,frontal),
                new KAIFaceProbeGallery.Reference(1,null,profile)));
        KAIFaceSearchEngine.SearchResult multi = engine.searchFrame(gallery, green);
        KAIFaceSearchEngine.Hit best = multi.hits().get(0);
        if (!best.matched()) throw new AssertionError("gallery should match second reference");
        if (best.bestReferenceIndex()!=1) throw new AssertionError("bestReferenceIndex="+best.bestReferenceIndex());
        if (best.referenceCount()!=2) throw new AssertionError("referenceCount="+best.referenceCount());
        if (Math.abs(best.cosineDistance())>1e-6f) throw new AssertionError("distance="+best.cosineDistance());
        System.out.println("[KAI-FACE-GALLERY-SELFTEST] PASS references=2 singleMatched=false galleryMatched=true bestReferenceIndex="
                +best.bestReferenceIndex()+" distance="+best.cosineDistance()+" version=V6.32.0");
    }
}
