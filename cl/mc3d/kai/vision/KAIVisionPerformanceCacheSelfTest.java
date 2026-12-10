package cl.mc3d.kai.vision;

import java.nio.file.Files;
import java.nio.file.Path;

/** Dependency-free regression test for V6.32.0 persistent vision caches. */
public final class KAIVisionPerformanceCacheSelfTest {
    private KAIVisionPerformanceCacheSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path dir=Files.createTempDirectory("kai-vision-cache-selftest");
        Path profile=dir.resolve("vision-performance.properties");
        Path probeDir=dir.resolve("probe-cache");
        Path model=dir.resolve("model.pth");
        Path probe=dir.resolve("probe.png");
        Files.write(model,new byte[]{1,2,3,4});
        Files.write(probe,new byte[]{5,6,7});
        System.setProperty("kai.vision.gate.profile",profile.toString());
        System.setProperty("kai.vision.gate.persist","true");
        System.setProperty("kai.vision.gate.refresh","false");
        String key=KAIVisionGateProfile.buildKey("test",model,"GPU",123,"IMPL","cfg=1");
        check("UNKNOWN".equals(KAIVisionGateProfile.load(key)),"initial gate must be unknown");
        KAIVisionGateProfile.store(key,"REJECTED");
        check("REJECTED".equals(KAIVisionGateProfile.load(key)),"gate roundtrip");
        System.setProperty("kai.vision.gate.refresh","true");
        check("UNKNOWN".equals(KAIVisionGateProfile.load(key)),"refresh must bypass gate cache");
        System.setProperty("kai.vision.gate.refresh","false");

        System.setProperty("kai.vehicle.probe.cache.dir",probeDir.toString());
        System.setProperty("kai.vehicle.probe.cache.persist","true");
        System.setProperty("kai.vehicle.probe.cache.refresh","false");
        float[] v={0.25f,-0.5f,0.75f};
        KAIVehicleProbeCache.store(probe,model,v,"TEST_BACKEND");
        KAIVehicleProbeCache.Entry e=KAIVehicleProbeCache.load(probe,model);
        check(e!=null,"probe cache miss");
        check(e.embedding().length==3,"probe dimension");
        check(Float.floatToIntBits(e.embedding()[1])==Float.floatToIntBits(-0.5f),"probe value");
        check("TEST_BACKEND".equals(e.backend()),"probe backend");
        System.setProperty("kai.vehicle.probe.cache.refresh","true");
        check(KAIVehicleProbeCache.load(probe,model)==null,"probe refresh must bypass cache");
        System.out.println("[KAI-VISION-PERF-CACHE-SELFTEST] PASS gate=persistent probe=persistent fingerprint=model+mtime+size+config version=V6.32.0");
    }

    private static void check(boolean ok,String message){if(!ok)throw new AssertionError(message);}
}
