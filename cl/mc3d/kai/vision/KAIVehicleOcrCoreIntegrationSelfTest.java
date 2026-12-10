package cl.mc3d.kai.vision;

import cl.mc3d.kai.ocr.*;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.util.List;

/** V6.32.0 verifies Vehicle delegates recognition to the shared OCR Core. */
public final class KAIVehicleOcrCoreIntegrationSelfTest {
    private KAIVehicleOcrCoreIntegrationSelfTest() { }

    public static void main(String[] args) {
        KAIOcrBackend fake = new KAIOcrBackend() {
            @Override public String id() { return "SELFTEST_OCR_CORE"; }
            @Override public Status status() { return new Status(true, true, "SELFTEST_READY"); }
            @Override public KAIOcrResult recognize(BufferedImage image, KAIOcrProfile profile) {
                if (profile != KAIOcrProfile.LICENSE_PLATE) throw new AssertionError("Vehicle must request LICENSE_PLATE profile");
                Polygon p = new Polygon(new int[]{0,image.getWidth()-1,image.getWidth()-1,0},
                        new int[]{0,0,image.getHeight()-1,image.getHeight()-1},4);
                return new KAIOcrResult(List.of(new KAIOcrRegion(p,"ABCD12",0.99f,0,
                        new float[]{.99f,.99f,.99f,.99f,.99f,.99f})), id(), "rec=CUDA_SELFTEST",0,0,1,1);
            }
        };
        KAIOcrRuntime runtime = KAIOcrRuntime.fromBackend(fake, "vehicle-selftest");
        KAIVehiclePlateRecognizer.Config cfg = new KAIVehiclePlateRecognizer.Config(8,0.20f,0.35f,5,8,"CL");
        BufferedImage car = syntheticVehicle();
        try (KAIVehiclePlateRecognizer r = new KAIVehiclePlateRecognizer(cfg, null, runtime, new KAIPlateGeometryNormalizer())) {
            var result = r.recognizeVehicle(car);
            var best = result.bestReadable();
            if (best == null || !"ABCD12".equals(best.plateText()))
                throw new AssertionError("OCR Core result not propagated: " + best);
            if (!best.backend().contains("KAI_OCR_CORE/SELFTEST_OCR_CORE"))
                throw new AssertionError("Vehicle used duplicate OCR path: " + best.backend());
            if (!r.ocrCoreReady()) throw new AssertionError("OCR Core should be ready");
            System.out.println("[KAI-VEHICLE-OCR-CORE-SELFTEST] PASS plate="+best.plateText()
                    +" backend="+best.backend()+" ocrCore="+r.ocrCoreIdentity()+" build="+KAIVehiclePlateRecognizer.BUILD);
        }
    }

    private static BufferedImage syntheticVehicle() {
        BufferedImage car = new BufferedImage(420,220,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=car.createGraphics();
        try {
            g.setColor(new Color(180,70,20)); g.fillRect(0,0,420,220);
            g.setColor(Color.WHITE); g.fillRect(110,135,200,48);
            g.setColor(Color.BLACK); g.setStroke(new BasicStroke(3)); g.drawRect(110,135,199,47);
            g.setFont(new Font("SansSerif",Font.BOLD,36));
            g.drawString("ABCD12",128,171);
        } finally { g.dispose(); }
        return car;
    }
}
