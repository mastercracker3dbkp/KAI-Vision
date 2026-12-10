package cl.mc3d.kai.vision;
import java.nio.file.*;
public final class KAIVehicleDetectorModelLocatorSelfTest {
  public static void main(String[] args) throws Exception {
    Path d=Files.createTempDirectory("kai-vehicle-locator-");Path p=d.resolve("custom_vehicle.onnx");Files.write(p,new byte[]{1,2,3});
    var r=KAIVehicleDetectorModelLocator.diagnose(p);if(!r.found()||!r.model().equals(p.toAbsolutePath().normalize())||!"preferred".equals(r.source()))throw new AssertionError(r);
    Files.deleteIfExists(p);Files.deleteIfExists(d);System.out.println("[KAI-VEHICLE-MODEL-LOCATOR-SELFTEST] PASS version=V6.32.0");
  }
}
