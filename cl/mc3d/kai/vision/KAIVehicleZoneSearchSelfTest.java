package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIVideoFrameDecoder;

import java.awt.Color;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public final class KAIVehicleZoneSearchSelfTest {
    private static final class FakeDetector implements KAIVehicleDetector {
        public Result detect(BufferedImage image) {
            int marker = image.getRGB(0,0) & 0xFF;
            float confidence = marker > 100 ? 0.95f : 0.85f;
            return new Result(List.of(new KAIVehicleDetection(10, 20, 50, 30, confidence, 7, "truck")),
                    0,0,0,"FAKE_YOLOX",640,640);
        }
        public String backendId(){ return "FAKE_YOLOX"; }
    }

    private static final class FakeDecoder implements KAIVideoFrameDecoder {
        private final Map<Path,Integer> marker = new HashMap<>();
        void add(Path source, int blue){ marker.put(source.toAbsolutePath().normalize(), blue); }
        public String backendId(){ return "FAKE_ZONE_DECODER"; }
        public VideoInfo probe(Path source){
            Path key=source.toAbsolutePath().normalize();
            if(!marker.containsKey(key))throw new IllegalArgumentException("unknown fake camera source: "+key);
            return new VideoInfo(key,160,100,2_000_000L,4.0,8,"fake","FAKE_ZONE_DECODER");
        }
        public DecodeStats decode(Path source, DecodeRequest request, FrameConsumer consumer) throws Exception {
            Path key=source.toAbsolutePath().normalize();
            if(!marker.containsKey(key))throw new IllegalArgumentException("unknown fake camera source: "+key);
            int b = marker.get(key);
            long[] times = {250_000L, 500_000L};
            int emitted=0; long first=-1,last=-1;
            for(int i=0;i<times.length;i++){
                long ts=times[i]; if(ts<request.startTimestampUs())continue; if(request.boundedEnd()&&ts>=request.endTimestampUs())break;
                BufferedImage img=new BufferedImage(160,100,BufferedImage.TYPE_INT_RGB);
                int rgb=new Color(0,0,b).getRGB(); for(int y=0;y<100;y++)for(int x=0;x<160;x++)img.setRGB(x,y,rgb);
                if(!consumer.onFrame(new Frame(emitted,i,ts,img)))break;
                if(first<0)first=ts;last=ts;emitted++;
            }
            VideoInfo info=probe(source);return new DecodeStats(info,emitted,first,last,false,0.1);
        }
    }

    public static void main(String[] args) throws Exception {
        Path cam1=Path.of("cam01.mp4").toAbsolutePath().normalize();
        Path cam2=Path.of("cam02.mp4").toAbsolutePath().normalize();
        Path cam3=Path.of("cam03.mp4").toAbsolutePath().normalize();
        Path bad=Path.of("missing-cam.mp4").toAbsolutePath().normalize();
        FakeDecoder decoder=new FakeDecoder(); decoder.add(cam1,40); decoder.add(cam2,255); decoder.add(cam3,200);
        KAIVehicleImageSearchEngine.EmbeddingProvider ep=img->{
            long b=0,n=(long)img.getWidth()*img.getHeight();for(int y=0;y<img.getHeight();y++)for(int x=0;x<img.getWidth();x++)b+=img.getRGB(x,y)&255;
            float v=b/(float)Math.max(1,n*255L);return new KAIVehicleReIdModel.Embedding(new float[]{v,1f-v},0,0,"FAKE_REID");
        };
        KAIVehicleImageSearchEngine imageEngine=new KAIVehicleImageSearchEngine(new FakeDetector(),ep,0f);
        BufferedImage probeImg=new BufferedImage(20,20,BufferedImage.TYPE_INT_RGB);for(int y=0;y<20;y++)for(int x=0;x<20;x++)probeImg.setRGB(x,y,Color.BLUE.getRGB());
        var probe=imageEngine.createProbe(probeImg);
        var zoneEngine=new KAIVehicleZoneSearchEngine(imageEngine,decoder);
        Instant base=Instant.parse("2026-09-17T21:00:00Z");
        List<KAIVehicleZoneSearchEngine.CameraSource> sources=List.of(
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A","CAM-01",cam1,base),
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A","CAM-02",cam2,base.plusSeconds(60)),
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-A","CAM-BAD",bad,base.plusSeconds(90)),
                new KAIVehicleZoneSearchEngine.CameraSource("ZONE-B","CAM-03",cam3,base.plusSeconds(120)));
        var cfg=new KAIVehicleZoneSearchEngine.Config(new KAIVehicleVideoSearchEngine.Config(250,0,100),
                new KAIVehicleVideoSearchEngine.TimeRange(250_000L,750_000L),"ZONE-A",100,100);
        var result=zoneEngine.search(probe,sources,cfg);
        check(result.requestedSources()==4,"requested sources");
        check(result.searchedSources()==2,"zone-filtered successful sources");
        check(result.failedSources()==1,"failed camera source");
        check(result.sourceErrors().size()==1&&result.sourceErrors().get(0).source().cameraId().equals("CAM-BAD"),"source error identity");
        check(result.skippedByZoneFilter()==1,"skipped zone");
        check(result.zones()==1&&result.cameras()==3,"zone/camera counts include failed selected camera");
        check(!result.hits().isEmpty(),"hits");
        var best=result.hits().get(0);
        check(best.cameraId().equals("CAM-02"),"blue camera should rank first");
        check(best.cameraTrackKey().startsWith("ZONE-A/CAM-02#"),"camera track key");
        check(best.observedAt().equals(base.plusSeconds(60).plusMillis(250)),"absolute timestamp from source PTS");
        check(result.tracks().stream().allMatch(t->t.cameraTrackKey().contains("#")),"track keys");

        Path dir=Files.createTempDirectory("kai-zone-manifest-");
        Path mf=dir.resolve("cameras.csv");
        Files.writeString(mf,"zoneId,cameraId,video,startedAt\nZONE-A,CAM-01,cam01.mp4,2026-09-17T18:00:00-03:00\n\"ZONE-A\",\"CAM-02\",\"cam,02.mp4\",\n");
        var manifest=KAIVehicleZoneSearchEngine.loadManifest(mf);
        check(manifest.cameras().size()==2,"manifest count");
        check(manifest.cameras().get(0).startedAt().equals(Instant.parse("2026-09-17T21:00:00Z")),"manifest absolute time");
        check(manifest.cameras().get(1).video().getFileName().toString().equals("cam,02.mp4"),"quoted csv path");

        System.out.println("[KAI-VEHICLE-ZONE-SEARCH-SELFTEST] PASS requested=4 searched=2 failed=1 skipped=1 zones=1 cameras=3 bestCamera="+best.cameraId()+" observedAt="+best.observedAtText()+" cameraTrackKey="+best.cameraTrackKey()+" version=V6.32.0");
    }

    private static void check(boolean ok,String message){ if(!ok)throw new AssertionError(message); }
}
