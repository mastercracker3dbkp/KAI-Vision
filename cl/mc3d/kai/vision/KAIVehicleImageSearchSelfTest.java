package cl.mc3d.kai.vision;

import java.awt.Color;
import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.List;

public final class KAIVehicleImageSearchSelfTest {
    private static final class FakeDetector implements KAIVehicleDetector {
        public Result detect(BufferedImage image) {
            return new Result(List.of(
                    new KAIVehicleDetection(10, 20, 40, 30, 0.91f, 2, "car"),
                    new KAIVehicleDetection(80, 25, 50, 35, 0.88f, 7, "truck")
            ), 1, 2, 3, "FAKE_YOLOX", 640, 640);
        }
        public String backendId() { return "FAKE_YOLOX"; }
    }

    private static final class BatchProvider implements KAIVehicleImageSearchEngine.EmbeddingProvider {
        int singleCalls,batchCalls;
        @Override public KAIVehicleReIdModel.Embedding embed(BufferedImage img){singleCalls++;return vector(img,"FAKE_REID_SINGLE");}
        @Override public List<KAIVehicleReIdModel.Embedding> embedBatch(List<BufferedImage> images){
            batchCalls++;ArrayList<KAIVehicleReIdModel.Embedding> out=new ArrayList<>();for(BufferedImage image:images)out.add(vector(image,"FAKE_REID_BATCH_V1"));return out;
        }
        @Override public int preferredBatchSize(){return 2;}
        private static KAIVehicleReIdModel.Embedding vector(BufferedImage img,String backend){
            long r=0,b=0,n=(long)img.getWidth()*img.getHeight();
            for(int y=0;y<img.getHeight();y++)for(int x=0;x<img.getWidth();x++){int p=img.getRGB(x,y);r+=(p>>>16)&255;b+=p&255;}
            float rf=r/(float)Math.max(1,n),bf=b/(float)Math.max(1,n),norm=(float)Math.sqrt(rf*rf+bf*bf);if(norm<1e-6f)norm=1;
            return new KAIVehicleReIdModel.Embedding(new float[]{rf/norm,bf/norm},0.5,1.5,backend);
        }
    }

    public static void main(String[] args) {
        BufferedImage target = new BufferedImage(160, 100, BufferedImage.TYPE_INT_RGB);
        for (int y=0;y<100;y++) for(int x=0;x<160;x++) target.setRGB(x,y,Color.BLACK.getRGB());
        for (int y=20;y<50;y++) for(int x=10;x<50;x++) target.setRGB(x,y,Color.RED.getRGB());
        for (int y=25;y<60;y++) for(int x=80;x<130;x++) target.setRGB(x,y,Color.BLUE.getRGB());
        BufferedImage probe = new BufferedImage(30,30,BufferedImage.TYPE_INT_RGB);
        for (int y=0;y<30;y++) for(int x=0;x<30;x++) probe.setRGB(x,y,Color.BLUE.getRGB());

        BatchProvider ep=new BatchProvider();
        var engine=new KAIVehicleImageSearchEngine(new FakeDetector(),ep,0f);
        var p=engine.createProbe(probe);
        var result=engine.search(p,target);
        check(result.hits().size()==2,"hit count");
        check(result.hits().get(0).detection().className().equals("truck"),"blue truck must rank first");
        check(result.hits().get(0).rank()==1,"rank");
        check(result.hits().get(0).cosineSimilarity()>0.99f,"top similarity");
        check(result.hits().get(1).cosineSimilarity()<0.01f,"second similarity");
        check(result.hits().get(0).detection().x()==80 && result.hits().get(0).detection().width()==50,"bbox preserved");
        check(ep.batchCalls==1,"physical batch must be used once for 2 target crops");
        check(ep.singleCalls==1,"only probe should use single embed");
        BufferedImage clipped=KAIVehicleImageSearchEngine.crop(target,new KAIVehicleDetection(0,0,20,20,1f,2,"car"),0.25f);
        check(clipped.getWidth()==25&&clipped.getHeight()==25,"clipped padded crop");
        System.out.println("[KAI-VEHICLE-IMAGE-SEARCH-SELFTEST] PASS hits=2 top=truck similarity="+result.hits().get(0).cosineSimilarity()+" bbox=80,25,50,35 batchCalls="+ep.batchCalls+" version=V6.32.0");
    }
    private static void check(boolean ok,String m){if(!ok)throw new AssertionError(m);}
}
