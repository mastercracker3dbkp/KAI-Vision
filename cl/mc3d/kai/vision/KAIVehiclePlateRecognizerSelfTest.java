package cl.mc3d.kai.vision;

import java.awt.*;
import java.awt.image.BufferedImage;

/** Deterministic synthetic contract test for the first KAI ANPR iteration. */
public final class KAIVehiclePlateRecognizerSelfTest {
    private KAIVehiclePlateRecognizerSelfTest() { }

    public static void main(String[] args) {
        BufferedImage car = new BufferedImage(360, 190, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = car.createGraphics();
        try {
            g.setColor(new Color(70, 80, 90)); g.fillRect(0, 0, car.getWidth(), car.getHeight());
            g.setColor(new Color(35, 40, 45)); g.fillRect(15, 28, 330, 145);
            int px=88,py=118,pw=184,ph=48;
            g.setColor(Color.WHITE); g.fillRoundRect(px,py,pw,ph,5,5);
            g.setColor(Color.BLACK); g.setStroke(new BasicStroke(2f)); g.drawRoundRect(px,py,pw,ph,5,5);
            g.setFont(new Font("SansSerif", Font.BOLD, 31));
            g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
            FontMetrics fm=g.getFontMetrics();String text="ABCD12";int tx=px+(pw-fm.stringWidth(text))/2;int ty=py+(ph-fm.getHeight())/2+fm.getAscent();g.drawString(text,tx,ty);
        } finally { g.dispose(); }

        KAIVehiclePlateRecognizer r = new KAIVehiclePlateRecognizer(new KAIVehiclePlateRecognizer.Config(10,0.25f,0.35f,5,8,"CL"));
        var result = r.recognizeVehicle(car);
        if (result.plateCandidates() < 1) throw new AssertionError("expected plate candidates");
        var best=result.bestReadable();
        if (best==null) throw new AssertionError("expected readable synthetic plate; observations="+result.observations());
        if (!"ABCD12".equals(best.plateText())) throw new AssertionError("unexpected OCR: "+best.plateText()+" confidence="+best.plateConfidence());
        if (best.plateConfidence() <= 0f) throw new AssertionError("confidence");
        if (best.evidence().getWidth() != best.width() || best.evidence().getHeight() != best.height()) throw new AssertionError("evidence/bbox mismatch");

        BufferedImage scene = new BufferedImage(520, 300, BufferedImage.TYPE_INT_RGB);
        Graphics2D gs = scene.createGraphics();
        try { gs.setColor(Color.DARK_GRAY); gs.fillRect(0,0,scene.getWidth(),scene.getHeight()); gs.drawImage(car,70,55,null); }
        finally { gs.dispose(); }
        KAIVehicleDetection vehicle = new KAIVehicleDetection(70,55,car.getWidth(),car.getHeight(),0.97f,2,"car");
        var sceneResult = r.recognizeScene(scene, java.util.List.of(vehicle));
        var sceneBest = sceneResult.bestReadable();
        if (sceneBest==null || !"ABCD12".equals(sceneBest.plateText())) throw new AssertionError("scene OCR/association failed: "+sceneResult.observations());
        if (sceneBest.x() < 70 || sceneBest.y() < 55) throw new AssertionError("scene bbox was not mapped to source coordinates");
        if (sceneBest.vehicleIndex()!=0) throw new AssertionError("vehicle association index");
        System.out.println("[KAI-ANPR-SELFTEST] PASS text="+best.plateText()+" confidence="+best.plateConfidence()+" bbox="+best.x()+","+best.y()+","+best.width()+","+best.height()+" sceneBBox="+sceneBest.x()+","+sceneBest.y()+","+sceneBest.width()+","+sceneBest.height()+" candidates="+result.plateCandidates()+" backend="+result.backend()+" version="+KAIVehiclePlateRecognizer.BUILD);
    }
}
