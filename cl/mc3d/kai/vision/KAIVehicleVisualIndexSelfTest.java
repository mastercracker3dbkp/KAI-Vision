package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIVideoFrameDecoder;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Deterministic V6.32.0 build + persist + load + query regression. */
public final class KAIVehicleVisualIndexSelfTest {
    private KAIVehicleVisualIndexSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path dir = Files.createTempDirectory("kai-vehicle-index-selftest-");
        Path cam1 = dir.resolve("cam1.mp4");
        Path cam2 = dir.resolve("cam2.mp4");
        Files.write(cam1, new byte[]{1,2,3});
        Files.write(cam2, new byte[]{4,5,6,7});
        Instant start = Instant.parse("2026-09-17T21:00:00Z");

        KAIVehicleDetector detector = new KAIVehicleDetector() {
            @Override public Result detect(BufferedImage image) {
                int marker = image.getRGB(0, 0) & 0xFF;
                int x = marker < 100 ? 10 : 20;
                return new Result(List.of(new KAIVehicleDetection(x, 10, 40, 30, 0.90f, 2, "car")),
                        0.1, 0.2, 0.1, "SELFTEST", 640, 640);
            }
            @Override public String backendId() { return "SELFTEST"; }
        };

        Map<Path, List<KAIVideoFrameDecoder.Frame>> frames = new HashMap<>();
        frames.put(cam1.toAbsolutePath().normalize(), List.of(
                frame(0, 0, Color.RED, 20), frame(1, 250_000, Color.RED, 30)));
        frames.put(cam2.toAbsolutePath().normalize(), List.of(
                frame(0, 0, Color.BLUE, 150), frame(1, 250_000, Color.BLUE, 160)));
        KAIVideoFrameDecoder decoder = new FakeDecoder(frames);

        KAIVehicleVisualIndexBuilder.EmbeddingProvider embedder = image -> {
            long sr=0,sb=0; int n=0;
            for (int y=0;y<image.getHeight();y+=Math.max(1,image.getHeight()/8)) {
                for (int x=0;x<image.getWidth();x+=Math.max(1,image.getWidth()/8)) {
                    int p=image.getRGB(x,y); sr+=(p>>>16)&255; sb+=p&255; n++;
                }
            }
            float[] v = sr >= sb ? new float[]{1f,0f,0f} : new float[]{0f,1f,0f};
            return new KAIVehicleReIdModel.Embedding(v, 0.1, 0.2, "SELFTEST");
        };
        String fakeSha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        KAIVehicleVisualIndexBuilder builder = new KAIVehicleVisualIndexBuilder(
                detector, embedder, decoder, fakeSha, "SELFTEST_REID_3D");
        List<KAIVehicleZoneSearchEngine.CameraSource> sources = List.of(
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A", "CAM-01", cam1, start),
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A", "CAM-02", cam2, start.plusSeconds(60)));
        KAIVehicleVisualIndexBuilder.Config cfg = new KAIVehicleVisualIndexBuilder.Config(
                250, 0, KAIVehicleTracker.Config.defaults(), 10,
                KAIVehicleVideoSearchEngine.TimeRange.full(), "ZONE-A", true);
        KAIVehicleVisualIndexBuilder.BuildResult built = builder.build(sources, cfg);
        require(built.indexedSources()==2, "indexedSources");
        require(built.tracks()==2, "tracks");
        require(built.index().metadata().embeddingDimensions()==3, "dimensions");

        Path indexPath = dir.resolve("zone-a.kaivix");
        KAIVehicleVisualIndex.save(indexPath, built.index());
        KAIVehicleVisualIndex.Index loaded = KAIVehicleVisualIndex.load(indexPath);
        require(loaded.entries().size()==2, "load entries");
        require(loaded.metadata().reIdModelSha256().equals(fakeSha), "model fingerprint");

        KAIVehicleVisualIndex.SearchResult result = KAIVehicleVisualIndex.search(loaded,
                new float[]{0f,1f,0f}, new KAIVehicleVisualIndex.Query("ZONE-A",
                        KAIVehicleVideoSearchEngine.TimeRange.full(), 10));
        require(result.matches().size()==2, "search matches");
        require(result.matches().get(0).entry().cameraId().equals("CAM-02"), "blue CAM-02 must rank first");
        require(Math.abs(result.matches().get(0).cosineSimilarity()-1f)<1e-6f, "top similarity");
        require(result.matches().get(0).entry().firstObservedAt().equals(start.plusSeconds(60)), "absolute firstObservedAt");
        require(result.matches().get(0).entry().representativeBox()!=null, "bbox persisted");

        KAIVehicleVisualIndex.SearchResult empty = KAIVehicleVisualIndex.search(loaded,
                new float[]{0f,1f,0f}, new KAIVehicleVisualIndex.Query("ZONE-X",
                        KAIVehicleVideoSearchEngine.TimeRange.full(), 10));
        require(empty.matches().isEmpty(), "zone filter");

        System.out.println("[KAI-VEHICLE-VISUAL-INDEX-SELFTEST] PASS"
                + " entries="+loaded.entries().size()
                + " topCamera="+result.matches().get(0).entry().cameraId()
                + " topSimilarity="+result.matches().get(0).cosineSimilarity()
                + " firstObservedAt="+result.matches().get(0).firstObservedAtText()
                + " bytes="+Files.size(indexPath)
                + " version="+KAIVehicleVisualIndex.BUILD);
    }

    private static KAIVideoFrameDecoder.Frame frame(long seq,long ts,Color vehicle,int marker) {
        BufferedImage image=new BufferedImage(100,60,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=image.createGraphics();
        try { g.setColor(Color.BLACK); g.fillRect(0,0,100,60); g.setColor(vehicle); g.fillRect(10,10,70,35); }
        finally { g.dispose(); }
        image.setRGB(0,0,new Color(marker,marker,marker).getRGB());
        return new KAIVideoFrameDecoder.Frame(seq,seq,ts,image);
    }

    private static final class FakeDecoder implements KAIVideoFrameDecoder {
        private final Map<Path,List<Frame>> frames;
        FakeDecoder(Map<Path,List<Frame>> frames){this.frames=frames;}
        @Override public String backendId(){return "SELFTEST";}
        @Override public VideoInfo probe(Path source){return new VideoInfo(source,100,60,1_000_000,4.0,4,"fake","SELFTEST");}
        @Override public DecodeStats decode(Path source,DecodeRequest request,FrameConsumer consumer) throws Exception {
            List<Frame> list=frames.get(source.toAbsolutePath().normalize());
            int n=0;long first=-1,last=-1;boolean stopped=false;
            for(Frame f:list){
                if(f.timestampUs()<request.startTimestampUs())continue;
                if(request.boundedEnd()&&f.timestampUs()>=request.endTimestampUs())break;
                if(request.maxFrames()>0&&n>=request.maxFrames())break;
                if(!consumer.onFrame(f)){stopped=true;break;}
                if(first<0)first=f.timestampUs();last=f.timestampUs();n++;
            }
            return new DecodeStats(probe(source),n,first,last,stopped,0.5);
        }
    }

    private static void require(boolean value,String what){if(!value)throw new AssertionError("FAIL: "+what);}
}
