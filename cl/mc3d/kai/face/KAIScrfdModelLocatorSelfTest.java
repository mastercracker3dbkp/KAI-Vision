package cl.mc3d.kai.face;

import java.nio.file.Files;
import java.nio.file.Path;

/** V6.32.0 deterministic locator/diagnostic test without real SCRFD weights. */
public final class KAIScrfdModelLocatorSelfTest {
    private KAIScrfdModelLocatorSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path dir=Files.createTempDirectory("kai-scrfd-locator-");
        try {
            Path preferred=dir.resolve("custom_scrfd.onnx");
            Files.write(preferred,new byte[]{1});
            KAIScrfdModelLocator.SearchReport a=KAIScrfdModelLocator.diagnose(preferred,null);
            require(a.found(),"preferred must be found");
            require(preferred.toAbsolutePath().normalize().equals(a.model()),"preferred path");
            require("UI_OR_CALLER_PREFERRED".equals(a.source()),"preferred source="+a.source());

            Path near=dir.resolve("det_10g.onnx");
            Files.write(near,new byte[]{2});
            Path reference=dir.resolve("face_recognition_sface_2021dec.onnx");
            Files.write(reference,new byte[]{3});
            KAIScrfdModelLocator.SearchReport b=KAIScrfdModelLocator.diagnose(null,reference);
            require(b.found(),"near model must be found");
            require(near.toAbsolutePath().normalize().equals(b.model()),"near path="+b.model());
            require("NEAR_REFERENCE".equals(b.source()),"near source="+b.source());

            System.out.println("[KAI-SCRFD-LOCATOR-SELFTEST] PASS preferredSource="+a.source()
                    +" nearSource="+b.source()+" searched="+b.searchedCandidates()+" version=V6.32.0");
        } finally {
            try (var walk=Files.walk(dir)) {
                walk.sorted((x,y)->y.compareTo(x)).forEach(x->{try{Files.deleteIfExists(x);}catch(Exception ignored){}});
            }
        }
    }

    private static void require(boolean v,String m){if(!v)throw new AssertionError(m);}
}
