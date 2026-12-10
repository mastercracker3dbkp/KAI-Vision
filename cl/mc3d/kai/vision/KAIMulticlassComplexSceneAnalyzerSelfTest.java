package cl.mc3d.kai.vision;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/** Deterministic contract tests: no real YOLOX/Marqo weights and no depth claims. */
public final class KAIMulticlassComplexSceneAnalyzerSelfTest {
    private static int checks;
    private static void check(boolean ok,String why){checks++;if(!ok)throw new AssertionError(why);}
    private static void reject(Runnable r,String code){
        try{r.run();throw new AssertionError("expected "+code);}
        catch(IllegalArgumentException expected){check(expected.getMessage().contains(code),code);}
    }
    private static KAIVehicleDetection d(int x,int y,int w,int h,float c,int k){
        return new KAIVehicleDetection(x,y,w,h,c,k,"category-"+k);
    }
    private static KAIVehicleDetector.Result r(KAIVehicleDetection... ds){
        return new KAIVehicleDetector.Result(List.of(ds),1,2,3,"CPU",640,640);
    }
    private static KAIMulticlassComplexSceneAnalyzer.Config cfg(int limit){
        return new KAIMulticlassComplexSceneAnalyzer.Config(96,.25,limit,.20,.80,.40,.020);
    }
    private static KAIMulticlassSceneAnalyzer.Policy policy(){
        return new KAIMulticlassSceneAnalyzer.Policy(.20f,.45f,.70f,3,30,3,.6,.04,Set.of("fruit","bottle"));
    }
    private static KAIMulticlassSceneAnalyzer.DetectionSource src(String modelId,
              KAIMulticlassSceneAnalyzer.DetectorPort p){
        return new KAIMulticlassSceneAnalyzer.DetectionSource(modelId,Set.of(0,1,2,3,4),
          Map.of(0,"person",1,"plant",2,"flower",3,"bottle",4,"fruit"),p);
    }
    private static KAIMulticlassSceneAnalyzer.Item item(KAIMulticlassComplexSceneAnalyzer.Result r,String category){
        return r.scene().items().stream().filter(x->x.category().equals(category)).findFirst().orElseThrow();
    }
    private static KAIMulticlassComplexSceneAnalyzer.Evidence info(
             KAIMulticlassComplexSceneAnalyzer.Result r,String category){
        var target=item(r,category);
        int pos=r.scene().items().indexOf(target);
        return r.evidence().get(pos);
    }
    public static void main(String[] args) throws Exception {
        var frame=new BufferedImage(240,160,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<frame.getHeight();y++)for(int x=0;x<frame.getWidth();x++)
            frame.setRGB(x,y,(x<<16)|(y<<8)|0x2A);
        var tiles=KAIMulticlassComplexSceneAnalyzer.planTiles(240,160,cfg(6));
        check(tiles.size()==6,"full tiled coverage");
        check(tiles.get(0).equals(new KAIMulticlassComplexSceneAnalyzer.Rect(0,0,96,96)),"first tile");
        check(tiles.get(2).equals(new KAIMulticlassComplexSceneAnalyzer.Rect(144,0,96,96)),"anchored right");
        check(tiles.get(5).equals(new KAIMulticlassComplexSceneAnalyzer.Rect(144,64,96,96)),"anchored bottom right");
        check(KAIMulticlassComplexSceneAnalyzer.planTiles(80,80,cfg(6)).isEmpty(),"small frames no tiles");
        check(KAIMulticlassComplexSceneAnalyzer.planTiles(240,160,cfg(0)).isEmpty(),"disable extra scans");
        try{KAIMulticlassComplexSceneAnalyzer.planTiles(240,160,cfg(5));throw new AssertionError("budget not checked");}
        catch(IOException ex){check(ex.getMessage().contains("COMPLEX_TILE_BUDGET_EXCEEDED"),"budget must abort request");}
        reject(()->new KAIMulticlassComplexSceneAnalyzer.Config(20,.25,6,.20,.80,.40,.02),"COMPLEX_INVALID_CONFIG");
        reject(()->new KAIMulticlassComplexSceneAnalyzer.Config(96,Double.NaN,6,.20,.80,.40,.02),"COMPLEX_INVALID_CONFIG");
        reject(()->new KAIMulticlassComplexSceneAnalyzer.Config(96,.25,100,.20,.80,.40,.02),"COMPLEX_INVALID_CONFIG");
        reject(()->new KAIMulticlassComplexSceneAnalyzer.Config(96,.25,6,0,.80,.40,.02),"COMPLEX_INVALID_CONFIG");
        var detectorCalls=new AtomicInteger();var catalogCalls=new AtomicInteger();var specialists=new AtomicInteger();
        var source=src("MIXED-YOLOX",(image,classes,min,nms)->{
            detectorCalls.incrementAndGet();
            check(classes.equals(Set.of(0,1,2,3,4)),"selected classes preserved");
            check(min==.20f && nms==.45f,"YOLO thresholds forwarded");
            if(image==frame)return r(d(10,10,70,100,.94f,0),
                   d(55,15,90,110,.84f,1),d(105,25,70,100,.77f,1),
                   d(65,20,30,35,.76f,2),d(200,20,18,28,.90f,3));
            check(image.getWidth()==96 && image.getHeight()==96,"tile is a copy of pixels");
            int origin=image.getRGB(0,0),x=(origin>>16)&255,y=(origin>>8)&255;
            if(x==144 && y==64)return r(d(31,46,12,12,.89f,4),
                              d(31,46,12,12,.40f,4)); // class-aware dedup
            return r();
        });
        KAIMulticlassSceneAnalyzer.CatalogPort catalog=(crop,p)->{
            catalogCalls.incrementAndGet();
            check(crop.getWidth()>=12,"Marqo receives cropped eligible region");
            return new KAIMulticlassSceneAnalyzer.CatalogEvidence(
                  KAIMarqoSkuCatalog.RetrievalStatus.MATCH_CANDIDATE,
                  List.of(new KAIMarqoSkuCatalog.Candidate("SKU-"+crop.getWidth(),"sample","Sample","",.88)),
                  7,"a".repeat(64),"CPU",false);
        };
        var analyzer=new KAIMulticlassComplexSceneAnalyzer(List.of(source),catalog,
            Map.of("plant", crop->{specialists.incrementAndGet();
                  return new KAIMulticlassSceneAnalyzer.FineLabel("arbusto",.76f,"botany-qa");}),
            policy(),cfg(6));
        var result=analyzer.analyze(frame);
        check(result.scene().items().size()==6,"six objects, fruit recovered by tiles");
        check(result.scene().rawDetections()==7,"two same-fruit proposals and five base detections");
        check(result.scene().duplicatesSuppressed()==1,"tile duplicates suppressed by canonical category");
        check(result.scene().skippedDetections()==0,"no valid observations dropped");
        check(detectorCalls.get()==7 && result.detectorCalls().get("MIXED-YOLOX")==7,"full+six tiles");
        check(result.scene().backends().get("MIXED-YOLOX").equals("CPU+TILED"),"backend provenance");
        check(result.additionalTiles().size()==6,"tile plan in response");
        check(result.scene().items().stream().filter(i->i.category().equals("plant")).count()==2,"two nearby plants preserved");
        check(result.scene().items().stream().filter(i->i.category().equals("person")).count()==1,"one person");
        check(item(result,"fruit").x()==175 && item(result,"fruit").y()==110,"tile coordinates restored");
        check(item(result,"fruit").width()==12 && item(result,"fruit").height()==12,"tile box retains size");
        check(item(result,"fruit").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.MATCH_CANDIDATE,"Marqo fruit candidate");
        check(catalogCalls.get()==2,"only fruit and bottle to Marqo");
        check(specialists.get()==2,"both plants classified independently");
        check(item(result,"person").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.NOT_APPLICABLE,"no person identification");
        check(item(result,"person").fineLabel()==null,"no invented person fine label");
        check(item(result,"flower").fineLabel()==null,"no nonexistent flower model");
        check(info(result,"person").warnings().contains(KAIMulticlassComplexSceneAnalyzer.Warning.POSSIBLE_OCCLUSION),"possible occlusion, not confirmed");
        check(info(result,"person").warnings().contains(KAIMulticlassComplexSceneAnalyzer.Warning.OVERLAPS_DIFFERENT_CATEGORY),"person-plant overlap");
        check(info(result,"plant").warnings().contains(KAIMulticlassComplexSceneAnalyzer.Warning.OVERLAPS_SAME_CATEGORY),"crowded plants kept");
        check(info(result,"flower").warnings().contains(KAIMulticlassComplexSceneAnalyzer.Warning.NEAR_CONTAINMENT),"flower nested in plant");
        check(info(result,"flower").warnings().contains(KAIMulticlassComplexSceneAnalyzer.Warning.POSSIBLE_OCCLUSION),"possible occlusion in flower");
        check(info(result,"bottle").warnings().contains(KAIMulticlassComplexSceneAnalyzer.Warning.SMALL_IN_SCENE),"small bottle");
        check(info(result,"fruit").warnings().contains(KAIMulticlassComplexSceneAnalyzer.Warning.SMALL_IN_SCENE),"tiny fruit");
        check(info(result,"fruit").groupId()==-1,"isolated fruit no false cluster");
        check(!result.groups().isEmpty(),"crowded-scene group produced");
        check(result.groups().stream().anyMatch(g->g.itemIndices().size()>=3),"connected overlap cluster");
        check(result.relations().stream().allMatch(rel->rel.iou()>0 && rel.itemA()<rel.itemB()),"unique normalized relation pairs");
        check(!result.scene().finalIdentityDecision() && !result.scene().trackingOrCountingPerformed(),"no automatic decisions");
        check(result.evidence().size()==result.scene().items().size(),"one evidence per object");
        check(result.evidence().stream().allMatch(e->e.maximumIou()>=0 && e.maximumIou()<=1),"valid overlap range");
        check(result.evidence().stream().allMatch(e->e.maximumIntersectionOverOwnArea()>=0 && e.maximumIntersectionOverOwnArea()<=1),"valid containment fraction");
        try{result.evidence().clear();throw new AssertionError("evidence modifiable");}
        catch(UnsupportedOperationException ex){check(true,"immutable evidence");}
        try{result.groups().clear();throw new AssertionError("groups modifiable");}
        catch(UnsupportedOperationException ex){check(true,"immutable groups");}
        try{result.detectorCalls().clear();throw new AssertionError("calls modifiable");}
        catch(UnsupportedOperationException ex){check(true,"immutable calls");}

        // Backward-compatible single-shot mode does not tile or change result identity.
        var noTiles=new KAIMulticlassComplexSceneAnalyzer(List.of(source),null,Map.of(),policy(),cfg(0)).analyze(frame);
        check(noTiles.additionalTiles().isEmpty(),"legacy mode has no new scans");
        check(noTiles.detectorCalls().get("MIXED-YOLOX")==1,"one detector call in legacy mode");
        check(noTiles.scene().items().stream().noneMatch(i->i.category().equals("fruit")),"no invented object from a single-shot image");
        check(item(noTiles,"bottle").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.UNAVAILABLE,"unconfigured Marqo fails closed");

        // A hard detector exception aborts the request (not a partially trusted scene).
        var failing=new KAIMulticlassComplexSceneAnalyzer(List.of(src("FAIL",(im,c,min,nms)->{
            throw new IOException("detector offline");})),null,Map.of(),policy(),cfg(6));
        try{failing.analyze(frame);throw new AssertionError("unhandled failure");}
        catch(IOException ex){check(ex.getMessage().contains("SCENE_DETECTOR_FAILED"),"hard failure aborts");}
        // Error isolation still applies at the object classification level.
        var badSpecialist=new KAIMulticlassComplexSceneAnalyzer(List.of(source),
            (crop,p)->{throw new IOException("Marqo offline");},
            Map.of("plant",crop->{throw new IOException("botany offline");}),policy(),cfg(0));
        var partial=badSpecialist.analyze(frame);
        check(partial.scene().catalogFailures()==1,"Marqo error isolated");
        check(partial.scene().specialistFailures()==2,"specialist failures isolated");
        check(item(partial,"bottle").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.ERROR,"bottle not fabricated");
        // Overlap alone never creates a 'person identity' or claims knowledge of depth.
        check(info(partial,"person").warnings().contains(KAIMulticlassComplexSceneAnalyzer.Warning.POSSIBLE_OCCLUSION),"spatial warning preserved despite specialist failures");
        // Dense contradictory overlapping categories remain separately visible,
        // annotated as conflicts; do not assert depth or erase one category.
        var conflicting=new KAIMulticlassComplexSceneAnalyzer(List.of(src("CONFLICT",(im,ids,c,nms)->
                r(d(30,25,45,50,.91f,1),d(31,26,45,50,.86f,2)))),
                null,Map.of(),policy(),cfg(0)).analyze(frame);
        check(conflicting.scene().items().size()==2,"different high-overlap categories not suppressed");
        check(conflicting.relations().size()==1,"one pairwise relation");
        check(conflicting.relations().get(0).categoryConflictCandidate(),"high-IoU category conflict recorded");
        check(conflicting.evidence().stream().allMatch(e->e.warnings().contains(
             KAIMulticlassComplexSceneAnalyzer.Warning.CATEGORY_CONFLICT)),"both boxes flagged");
        check(conflicting.groups().size()==1,"conflicting pair linked");

        // Boundary tile detection must clip into original frame correctly.
        var clipped=new KAIMulticlassComplexSceneAnalyzer(List.of(src("EDGE",(im,ids,c,nms)->{
            if(im==frame)return r();
            int rgb=im.getRGB(0,0),x=(rgb>>16)&255,y=(rgb>>8)&255;
            return x==144&&y==64 ? r(d(91,92,30,30,.79f,4)) : r();
        })),null,Map.of(),policy(),cfg(6)).analyze(frame);
        check(clipped.scene().items().size()==1,"partial boundary detection retained");
        check(item(clipped,"fruit").x()==235 && item(clipped,"fruit").y()==156,"boundary location");
        check(item(clipped,"fruit").width()==5 && item(clipped,"fruit").height()==4,"box clipped at image boundary");
        check(item(clipped,"fruit").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.UNAVAILABLE,"clipped fruit no catalogue");
        // The production KAI binding requires an already loaded YOLOX model.
        // Never instantiate KAIYoloObjectDetector without its mandatory
        // KAIYoloOnnxModel: the real class has no no-argument constructor.
        // Verify the public factory fails closed without a detector, rather
        // than inventing a dummy production model for this self-test.
        reject(() -> KAIMulticlassComplexSceneAnalyzer.fromKAI(
                List.of(),null,null,Map.of(),policy(),cfg(0)),"SCENE_DETECTOR_COUNT");
        try {
            new KAIMulticlassSceneAnalyzer.YoloBinding("BOUND",Set.of(0),
                    Map.of(0,"person"),null);
            throw new AssertionError("YOLOX binding accepted a null model");
        } catch (NullPointerException expected) {
            check(true,"YoloBinding requires a preloaded YOLOX detector");
        }
        // Empty scene is not evidence that there are no objects in reality.
        var blank=new KAIMulticlassComplexSceneAnalyzer(List.of(src("BLANK",(im,ids,c,nms)->r())),
                null,Map.of(),policy(),cfg(0)).analyze(frame);
        check(blank.scene().items().isEmpty() && blank.groups().isEmpty() && blank.relations().isEmpty(),"empty detection never fabricated");
        // Validate spatial evidence independently of detectors or Marqo.
        var external=KAIMulticlassComplexSceneAnalyzer.assess(conflicting.scene(),List.of(),Map.of("CONFLICT",1),
                frame.getWidth(),frame.getHeight(),cfg(0));
        check(external.evidence().size()==2,"assess reusable on existing scene batch");
        reject(()->{
            try{new KAIMulticlassComplexSceneAnalyzer(List.of(source),null,Map.of(),policy(),cfg(6)).analyze(null);}
            catch(IOException ex){throw new AssertionError(ex);}
        },"SCENE_INVALID_FRAME");
        System.out.println("KAI_MULTICLASS_COMPLEX_ITER12 PASS checks="+checks);
    }
}
