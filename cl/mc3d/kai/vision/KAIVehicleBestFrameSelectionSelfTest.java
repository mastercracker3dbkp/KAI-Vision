package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIVideoFrameDecoder;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.List;

/** V6.32.0 verifies ANPR chooses a sharper nearby frame over a closer unusable one. */
public final class KAIVehicleBestFrameSelectionSelfTest {
    private KAIVehicleBestFrameSelectionSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path source=Files.createTempFile("kai-best-frame-", ".mp4");
        try {
            BufferedImage poor=new BufferedImage(520,300,BufferedImage.TYPE_INT_RGB);
            Graphics2D pg=poor.createGraphics();try{pg.setColor(new Color(45,45,45));pg.fillRect(0,0,520,300);}finally{pg.dispose();}
            BufferedImage sharp=sceneWithVehicle("ABCD12");
            Decoder decoder=new Decoder(source,poor,sharp);
            KAIVehiclePlateRecognizer recognizer=new KAIVehiclePlateRecognizer(new KAIVehiclePlateRecognizer.Config(10,0.25f,0.35f,5,8,"CL"));
            KAIVehiclePlateAssociationEngine.Config cfg=new KAIVehiclePlateAssociationEngine.Config(
                    0.90f,1,1,20_000L,30_000L,2,2,2,0.95f,0.05f,
                    0L,5_000L,false,false,true,false);
            KAIVehiclePlateAssociationEngine engine=new KAIVehiclePlateAssociationEngine(decoder,recognizer,cfg);
            var box=new KAIVehicleVisualIndex.TimedBox(1_000_000L,70,55,360,190,0.97f,2,"car");
            var entry=new KAIVehicleVisualIndex.Entry("Z1","C1",source,-1L,-1L,Instant.parse("2026-09-18T12:00:00Z"),1L,
                    1_000_000L,1_010_000L,2,2,"car",0.97f,new float[]{1,0,0,0},List.of(box));
            var match=new KAIVehicleVisualIndex.Match(1,0.95f,0.05f,entry);
            var search=new KAIVehicleVisualIndex.SearchResult(1,1,1,0,0.95f,0.0,KAIVehicleVisualIndex.Query.defaults(),List.of(match));
            var result=engine.associate(search);
            if(result.readableEvidence()!=1)throw new AssertionError("expected one readable plate from best frame: "+result.readableEvidence());
            var evidence=result.bestPlateCandidate().evidence().get(0);
            if(evidence.decodedTimestampUs()!=1_010_000L)throw new AssertionError("best-frame selector chose wrong timestamp: "+evidence.decodedTimestampUs());
            if(!"ABCD12".equals(evidence.plateText()))throw new AssertionError("unexpected plate "+evidence.plateText());
            if(result.framesDecoded()!=2)throw new AssertionError("expected two decoded candidates, got "+result.framesDecoded());
            System.out.println("[KAI-ANPR-BEST-FRAME-SELFTEST] PASS selectedTimestamp="+evidence.decodedTimestampUs()+" plate="+evidence.plateText()+" framesDecoded="+result.framesDecoded()+" version="+KAIVehiclePlateAssociationEngine.BUILD);
        } finally { Files.deleteIfExists(source); }
    }

    private static BufferedImage sceneWithVehicle(String plate){
        BufferedImage scene=new BufferedImage(520,300,BufferedImage.TYPE_INT_RGB);Graphics2D gs=scene.createGraphics();
        try{gs.setColor(Color.DARK_GRAY);gs.fillRect(0,0,520,300);BufferedImage car=new BufferedImage(360,190,BufferedImage.TYPE_INT_RGB);Graphics2D g=car.createGraphics();
            try{g.setColor(new Color(70,80,90));g.fillRect(0,0,360,190);g.setColor(new Color(35,40,45));g.fillRect(15,28,330,145);int px=88,py=118,pw=184,ph=48;g.setColor(Color.WHITE);g.fillRoundRect(px,py,pw,ph,5,5);g.setColor(Color.BLACK);g.setStroke(new BasicStroke(2f));g.drawRoundRect(px,py,pw,ph,5,5);g.setFont(new Font("SansSerif",Font.BOLD,31));g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,RenderingHints.VALUE_TEXT_ANTIALIAS_ON);FontMetrics fm=g.getFontMetrics();g.drawString(plate,px+(pw-fm.stringWidth(plate))/2,py+(ph-fm.getHeight())/2+fm.getAscent());}finally{g.dispose();}gs.drawImage(car,70,55,null);
        }finally{gs.dispose();}return scene;
    }

    private static final class Decoder implements KAIVideoFrameDecoder {
        private final Path source;private final BufferedImage poor,sharp;
        Decoder(Path source,BufferedImage poor,BufferedImage sharp){this.source=source.toAbsolutePath().normalize();this.poor=poor;this.sharp=sharp;}
        public String backendId(){return "SELFTEST_BEST_FRAME";}
        public VideoInfo probe(Path p){return new VideoInfo(p,520,300,2_000_000L,30,60,"fake",backendId());}
        public DecodeStats decode(Path p,DecodeRequest request,FrameConsumer consumer)throws Exception{
            boolean keep=consumer.onFrame(new Frame(0,0,1_000_000L,poor));int count=1;long last=1_000_000L;
            if(keep){consumer.onFrame(new Frame(1,1,1_010_000L,sharp));count=2;last=1_010_000L;}
            return new DecodeStats(probe(source),count,1_000_000L,last,false,0.1);
        }
    }
}
