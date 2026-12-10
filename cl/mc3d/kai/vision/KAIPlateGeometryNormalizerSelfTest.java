package cl.mc3d.kai.vision;

import java.awt.*;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;

/** Deterministic geometry/quality contract for V6.32.0. */
public final class KAIPlateGeometryNormalizerSelfTest {
    private KAIPlateGeometryNormalizerSelfTest() { }

    public static void main(String[] args) {
        BufferedImage clean = plate("ABCD12", 240, 70);
        BufferedImage perspective = KAIPlateGeometryNormalizer.rectifySideCompression(clean, 0.13, 0.02);
        BufferedImage distorted = rotate(perspective, 7.0);
        double before = KAIPlateGeometryNormalizer.textAlignmentScore(distorted);
        KAIPlateGeometryNormalizer n = new KAIPlateGeometryNormalizer(new KAIPlateGeometryNormalizer.Config(
                true, true, true, true, 12.0, 1.0, 0.16, 1.005, 64, 512, 0.65));
        var r = n.normalize(distorted);
        double after = KAIPlateGeometryNormalizer.textAlignmentScore(r.image());
        if (r.image().getWidth() < 64 || r.image().getHeight() < 24) throw new AssertionError("invalid normalized size");
        if (!Double.isFinite(after) || after <= 0.0) throw new AssertionError("invalid alignment score");
        if (after < before * 0.93) throw new AssertionError("geometry regressed alignment before="+before+" after="+after);
        if (Math.abs(r.deskewDegrees()) < 1.0 && !r.perspectiveApplied())
            throw new AssertionError("expected a geometric correction for synthetic distortion: "+r);
        System.out.println("[KAI-ANPR-GEOMETRY-SELFTEST] PASS before="+before+" after="+after
                +" deskew="+r.deskewDegrees()+" perspective="+r.perspectiveApplied()
                +" quality="+r.visualQualityBefore()+"->"+r.visualQualityAfter()+" version="+KAIPlateGeometryNormalizer.BUILD);
    }

    private static BufferedImage plate(String text,int w,int h){
        BufferedImage p=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);Graphics2D g=p.createGraphics();
        try{
            g.setColor(Color.WHITE);g.fillRect(0,0,w,h);g.setColor(Color.BLACK);g.setStroke(new BasicStroke(3f));g.drawRect(2,2,w-5,h-5);
            g.setFont(new Font("SansSerif",Font.BOLD,42));g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
            FontMetrics fm=g.getFontMetrics();int x=(w-fm.stringWidth(text))/2;int y=(h-fm.getHeight())/2+fm.getAscent();g.drawString(text,x,y);
        }finally{g.dispose();}return p;
    }
    private static BufferedImage rotate(BufferedImage src,double deg){
        BufferedImage out=new BufferedImage(src.getWidth(),src.getHeight(),BufferedImage.TYPE_INT_RGB);Graphics2D g=out.createGraphics();
        try{g.setColor(Color.WHITE);g.fillRect(0,0,out.getWidth(),out.getHeight());g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR);AffineTransform tx=AffineTransform.getRotateInstance(Math.toRadians(deg),src.getWidth()/2.0,src.getHeight()/2.0);g.drawImage(src,tx,null);}finally{g.dispose();}
        return out;
    }
}
