package cl.mc3d.kai.vision.learning;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.util.List;

/** Deterministic synthetic regression, not proof of real-world recall/precision. */
public final class KAIVisualLearningGeneralRegionSelectorSelfTest {
    private static int checks;
    private static void ok(boolean good,String what){if(!good)throw new AssertionError(what);checks++;}
    private static void eq(Object actual,Object expected,String what){
        if(!actual.equals(expected))throw new AssertionError(what+" got="+actual+" expected="+expected);checks++;
    }
    @FunctionalInterface interface Action {void run()throws Exception;}
    private static void expect(Class<? extends Throwable> type,Action act,String what)throws Exception{
        try{act.run();}catch(Throwable error){if(type.isInstance(error)){checks++;return;}
            throw new AssertionError(what,error);}throw new AssertionError(what+" did not throw");
    }
    private static BufferedImage canvas(int w,int h,Color color){
        BufferedImage b=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=b.createGraphics();try{g.setColor(color);g.fillRect(0,0,w,h);}finally{g.dispose();}
        return b;
    }
    public static void main(String[] args)throws Exception{
        var proposer=new KAIVisualLearningGeneralRegionProposer();
        var selector=new KAIVisualLearningGeneralRegionSelector();
        BufferedImage image=canvas(320,240,new Color(190,190,190));
        Graphics2D g=image.createGraphics();
        try{g.setColor(new Color(200,30,30));g.fillRect(25,35,60,44);
            g.setColor(new Color(20,60,220));g.fillRect(180,125,83,61);}
        finally{g.dispose();}
        var known=List.of(new KAIVisualLearningGeneralRegionFusion.KnownRegion(2,.981,25,35,60,44));
        var raw=proposer.propose(image);
        var report=selector.select(image,known,raw);
        eq(report.knownPreserved(),1,"Known count unchanged");
        eq(report.regions().get(0).classId(),2,"Known vehicle class preserved");
        eq(report.regions().get(0).evidence(),.981,"Known confidence exactly preserved");
        eq(report.regions().get(0).origin(),KAIVisualLearningGeneralRegionFusion.Origin.YOLOX_KNOWN,"Known origin");
        ok(report.unknownAccepted()>0,"Blue unknown candidate remains available");
        ok(report.regions().stream().anyMatch(r->r.origin()==KAIVisualLearningGeneralRegionFusion.Origin.GENERAL_UNCLASSIFIED &&
                r.x()<=181 && r.y()<=126 && r.x()+r.width()>=261 && r.y()+r.height()>=184),
                "Unclassified blue object survives visual filtering");
        ok(report.regions().stream().noneMatch(r->r.classId()==-1 && r.x()==25 && r.y()==35 &&
                r.width()==60 && r.height()==44),"Exact known-vehicle duplicate removed");
        ok(report.regions().stream().allMatch(r->r.sku().isBlank() && !r.identifiedByMarqo()),
                "No fake SKU or verified identity");
        ok(!report.identitiesCertified(),"Heuristic results never claim certification");
        eq(report.inputUnknown(),raw.size(),"All general regions considered");
        eq(report.inputUnknown(),report.visuallyRejected()+report.geometryRejected()+
                report.duplicatesOrCapacityRejected()+report.unknownAccepted(),"Accounting closes");
        eq(report,selector.select(image,known,raw),"Determinism of selection");
        eq(report,selector.proposeAndSelect(image,known,proposer),"Pipeline convenience path");
        eq(report.backend(),"PURE_JAVA_GENERAL_SELECTOR_V1","Java backend named");
        BufferedImage empty=canvas(320,240,Color.GRAY);
        eq(selector.proposeAndSelect(empty,List.of(),proposer).unknownAccepted(),0,
                "Uniform frame does not fabricate objects");
        BufferedImage checkboard=canvas(320,240,Color.GRAY);
        Graphics2D tg=checkboard.createGraphics();
        try {for(int y=0;y<240;y+=8)for(int x=0;x<320;x+=8){
            tg.setColor(((x+y)/8)%2==0 ? Color.BLACK:Color.WHITE);tg.fillRect(x,y,8,8);}}
        finally{tg.dispose();}
        var noisy=proposer.propose(checkboard);
        ok(!noisy.isEmpty(),"Baseline sends noisy appearance windows");
        var filtered=selector.select(checkboard,List.of(),noisy);
        ok(filtered.unknownAccepted()<noisy.size(),"Checkerboard clutter proposals reduced");
        ok(filtered.visuallyRejected()>0,"Visual evidence rejection observable");
        eq(selector.select(checkboard,known,List.of()).knownPreserved(),1,
                "Known YOLOX unchanged even with busy background");
        // A patterned article with the SAME mean color as its environment may
        // still be a candidate because its interior texture differs from the background.
        BufferedImage patterned=canvas(320,240,new Color(190,190,190));
        for(int y=100;y<164;y++) for(int x=111;x<175;x++) {
            int c=(x%2==0)?125:255;
            patterned.setRGB(x,y,new Color(c,c,c).getRGB());
        }
        var distinctTexture=new KAIVisualLearningGeneralRegionProposer.Candidate(111,100,64,64,.68,
                KAIVisualLearningGeneralRegionProposer.Source.APPEARANCE_WINDOW);
        eq(selector.select(patterned,List.of(),List.of(distinctTexture)).unknownAccepted(),1,
                "Object with texture contrast remains a hypothesis");
        var noisyWindow=new KAIVisualLearningGeneralRegionProposer.Candidate(48,48,64,64,.68,
                KAIVisualLearningGeneralRegionProposer.Source.APPEARANCE_WINDOW);
        eq(selector.select(empty,List.of(),List.of(noisyWindow)).visuallyRejected(),1,
                "Artificial high confidence cannot turn uniform patch into object");
        // Known-only capacity can never silently drop certified detections.
        var strict=new KAIVisualLearningGeneralRegionSelector(
                new KAIVisualLearningGeneralRegionSelector.Policy(12,256,1,1,
                        320*240,.25,.12,.11,.80,.55));
        var knownOnly=strict.select(image,known,raw);
        eq(knownOnly.regions().size(),1,"Known wins bounded capacity");
        eq(knownOnly.regions().get(0).evidence(),.981,"Known survives when limit full");
        var tiny=new KAIVisualLearningGeneralRegionProposer.Candidate(90,90,5,5,.99,
                KAIVisualLearningGeneralRegionProposer.Source.APPEARANCE_WINDOW);
        var tinyFiltered=selector.select(image,List.of(),List.of(tiny));
        eq(tinyFiltered.geometryRejected(),1,"Small noise excluded");
        var almostFull=new KAIVisualLearningGeneralRegionProposer.Candidate(0,0,320,240,.99,
                KAIVisualLearningGeneralRegionProposer.Source.APPEARANCE_WINDOW);
        eq(selector.select(image,List.of(),List.of(almostFull)).geometryRejected(),1,
                "Frame-sized false positive excluded");
        var outside=new KAIVisualLearningGeneralRegionProposer.Candidate(300,200,30,50,.9,
                KAIVisualLearningGeneralRegionProposer.Source.APPEARANCE_WINDOW);
        expect(IllegalArgumentException.class,()->selector.select(image,List.of(),List.of(outside)),
                "Region outside frame rejected");
        expect(IllegalArgumentException.class,()->selector.select(image,known,java.util.Collections.nCopies(257,tiny)),
                "Bound on input proposal count");
        expect(IllegalArgumentException.class,()->strict.select(image,
                List.of(known.get(0),known.get(0)),List.of()),"No known detections silently discarded");
        expect(IllegalArgumentException.class,()->new KAIVisualLearningGeneralRegionSelector.Policy(
                12,256,12,64,32_000_000L,.25,.12,.11,.80,1),"Invalid policy rejected");
        var maxFrame=new KAIVisualLearningGeneralRegionSelector(
                new KAIVisualLearningGeneralRegionSelector.Policy(12,256,12,64,1000,.25,.12,.11,.80,.55));
        expect(IllegalArgumentException.class,()->maxFrame.select(image,List.of(),List.of()),
                "Frame pixel ceiling enforced");
        // Immutable results, zero mutation of the input image.
        int before=image.getRGB(28,38);
        selector.select(image,known,raw);
        eq(image.getRGB(28,38),before,"Source frame never modified");
        expect(UnsupportedOperationException.class,()->report.regions().clear(),"Immutable result list");
        System.out.println("[KAI-GENERAL-SELECTOR-ITER6] PASS checks="+checks+
                " raw="+raw.size()+" accepted="+report.unknownAccepted()+
                " clutterRaw="+noisy.size()+" clutterAccepted="+filtered.unknownAccepted()+
                " fullJava=true certifiedIdentity=false noWrites=true");
    }
}
