package cl.mc3d.kai.vision;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.List;

/** V6.32.0 deterministic KVEI persistence/merge/plate-evidence contract. */
public final class KAIVehicleEntityStoreSelfTest {
    private KAIVehicleEntityStoreSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path dir = Files.createTempDirectory("kai-kvei-selftest-");
        Path store = dir.resolve("entities.kvei");
        Path video = dir.resolve("cam.mp4"); Files.write(video, new byte[]{1,2,3});
        String sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        var meta = new KAIVehicleVisualIndex.Metadata(1, KAIVehicleProductProfile.BUILD, Instant.parse("2026-09-18T00:00:00Z"), 4, 1, sha, "selftest");
        var box1 = new KAIVehicleVisualIndex.TimedBox(1_000_000L,10,20,100,60,0.9f,2,"car");
        var box2 = new KAIVehicleVisualIndex.TimedBox(2_000_000L,20,30,100,60,0.8f,2,"car");
        var e1 = new KAIVehicleVisualIndex.Entry("Z1","C1",video,Files.size(video),Files.getLastModifiedTime(video).toMillis(),Instant.parse("2026-09-18T10:00:00Z"),1,1_000_000L,1_500_000L,2,2,"car",0.9f,new float[]{1,0,0,0},List.of(box1));
        var e2 = new KAIVehicleVisualIndex.Entry("Z1","C2",video,Files.size(video),Files.getLastModifiedTime(video).toMillis(),Instant.parse("2026-09-18T10:00:00Z"),2,2_000_000L,2_500_000L,2,2,"car",0.8f,new float[]{0.99f,0.08f,0,0},List.of(box2));
        var index = new KAIVehicleVisualIndex.Index(meta,List.of(e1,e2));
        var search = KAIVehicleVisualIndex.search(index,new float[]{1,0,0,0},new KAIVehicleVisualIndex.Query("",KAIVehicleVideoSearchEngine.TimeRange.full(),10));

        var ev1 = new KAIVehiclePlateAssociationEngine.Evidence(1,search.matches().get(0).cosineSimilarity(),1f,e1.cameraTrackKey(),video,1_000_000L,1_000_000L,10,20,100,60,30,55,40,15,0.95f,"ABCD12","ABCD12",0.98f,"SELFTEST");
        var ev2 = new KAIVehiclePlateAssociationEngine.Evidence(2,search.matches().get(1).cosineSimilarity(),0.99f,e2.cameraTrackKey(),video,2_000_000L,2_000_000L,20,30,100,60,40,65,40,15,0.94f,"ABCD12","ABCD12",0.97f,"SELFTEST");
        var pc = new KAIVehiclePlateAssociationEngine.PlateCandidate(1,"ABCD12",2,2,1,0.98f,0.975f,1f,search.bestCosineSimilarity(),1_000_000L,2_000_000L,KAIVehiclePlateAssociationEngine.ConsensusLevel.MULTI_TRACK,List.of(ev1,ev2));
        var pa = new KAIVehiclePlateAssociationEngine.Result(2,2,2,0,2,0,0,0,0,0,0,2,false,search.bestCosineSimilarity(),KAIVehiclePlateAssociationEngine.Config.defaults(),List.of(pc),"ABCD12","",KAIVehiclePlateAssociationEngine.Decision.CONFIRMED_MULTI_TRACK,false,1.0,"SELFTEST","SELFTEST",KAIVehiclePlateAssociationEngine.POLICY);
        float[] hue = new float[24]; hue[2]=1f;
        var color = new KAIVehicleVisualPrefilter.Signature(hue,0.1f,0.1f,0.1f,0.7f,0.8f,0.7f,1f,1000);
        var cfg = new KAIVehicleEntityStore.Config(true,store,0.90f,0.85f,64,256,true,false);

        var r1 = KAIVehicleEntityStore.upsert(index,search,pa,color,cfg);
        if(!r1.created() || r1.entity()==null || !"ABCD12".equals(r1.entity().selectedPlateText()) || r1.entity().confirmedTracks()<2) throw new AssertionError("first entity creation failed: "+r1);
        var r2 = KAIVehicleEntityStore.upsert(index,search,pa,color,cfg);
        if(r2.created() || r2.matchReason()!=KAIVehicleEntityStore.MatchReason.PLATE || r2.entity().queryCount()!=2L) throw new AssertionError("entity merge failed: "+r2);
        var loaded = KAIVehicleEntityStore.load(store);
        if(loaded.entities().size()!=1 || !loaded.entities().get(0).entityId().equals(r1.entity().entityId())) throw new AssertionError("persistence failed");
        System.out.println("[KAI-VEHICLE-ENTITY-SELFTEST] PASS entityId="+r2.entity().entityId()+" plate="+r2.entity().selectedPlateText()+" tracks="+r2.entity().tracks().size()+" confirmed="+r2.entity().confirmedTracks()+" observations="+r2.entity().observations().size()+" queries="+r2.entity().queryCount()+" matchReason="+r2.matchReason()+" format=KVEI_V"+loaded.metadata().formatVersion()+" version="+KAIVehicleEntityStore.BUILD);
    }
}
