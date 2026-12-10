package cl.mc3d.kai.vision;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/** In-memory integration QA; no ONNX weights, cameras, CPU Marqo checkpoint or CUDA needed. */
public final class KAIMulticlassSceneAnalyzerSelfTest {
  private static int checks;
  private static void check(boolean condition, String explanation) {
    checks++;
    if (!condition) throw new AssertionError(explanation);
  }
  private static void invalid(Runnable body, String code) {
    try {body.run();throw new AssertionError("Expected: "+code);}
    catch (IllegalArgumentException expected) {check(expected.getMessage()!=null && expected.getMessage().contains(code),code);}
  }
  private static KAIVehicleDetection d(int x,int y,int w,int h,float confidence,int classId) {
    return new KAIVehicleDetection(x,y,w,h,confidence,classId,"class-"+classId);
  }
  private static KAIVehicleDetector.Result result(String name,KAIVehicleDetection... boxes) {
    return new KAIVehicleDetector.Result(List.of(boxes),0,1,0,name,640,640);
  }
  private static KAIMulticlassSceneAnalyzer.Policy p(int max, Set<String> sku) {
    return new KAIMulticlassSceneAnalyzer.Policy(.2f,.4f,.6f,4,max,3,.65,.05,sku);
  }
  private static KAIMulticlassSceneAnalyzer.DetectionSource source(String id, Map<Integer,String> classes,
            KAIMulticlassSceneAnalyzer.DetectorPort port) {
    return new KAIMulticlassSceneAnalyzer.DetectionSource(id,classes.keySet(),classes,port);
  }
  private static KAIMulticlassSceneAnalyzer.CatalogEvidence evidence(
          KAIMarqoSkuCatalog.RetrievalStatus status, String name) {
    var entries = status==KAIMarqoSkuCatalog.RetrievalStatus.UNKNOWN ? List.<KAIMarqoSkuCatalog.Candidate>of()
      : List.of(new KAIMarqoSkuCatalog.Candidate(name,"sample-1","Ejemplo","",.92));
    return new KAIMulticlassSceneAnalyzer.CatalogEvidence(status,entries,7,"a".repeat(64),"CPU",false);
  }
  private static KAIMulticlassSceneAnalyzer.Item find(KAIMulticlassSceneAnalyzer.Batch batch, String category) {
    return batch.items().stream().filter(i->i.category().equals(category)).findFirst().orElseThrow();
  }
  public static void main(String[] args) throws Exception {
    var frame = new BufferedImage(120,70,BufferedImage.TYPE_INT_RGB);
    AtomicInteger generalCalls=new AtomicInteger(), specialCalls=new AtomicInteger();
    AtomicInteger marqoCalls=new AtomicInteger(), botanistCalls=new AtomicInteger();
    var general = source("COCO-YOLOX",Map.of(0,"Person",58,"Plant",39,"Bottle",47,"Fruit"),
      (image,ids,confidence,nms)-> {
        generalCalls.incrementAndGet();
        check(image==frame,"detector received original frame");
        check(ids.equals(Set.of(0,58,39,47)),"detector classes");
        check(nms==.4f,"configured nms");
        return result("ONNX-CPU",d(0,0,15,35,.9f,0), d(20,0,25,25,.8f,58),
                d(60,0,20,25,.95f,39),d(60,0,20,25,.3f,39),
                d(90,5,24,25,.7f,47),d(115,0,5,5,.19f,47));
      });
    var specialist = source("FLORA-YOLOX", Map.of(2,"plant",3,"flower"),
      (image,ids,confidence,nms)-> {
        specialCalls.incrementAndGet();
        return result("FLORA-ONNX", d(21,1,24,24,.85f,2),d(22,2,23,23,.73f,3));
      });
    var ports = new ArrayList<KAIMulticlassSceneAnalyzer.DetectionSource>();
    ports.add(general);ports.add(specialist);
    KAIMulticlassSceneAnalyzer.CatalogPort marqo = (crop,policy)-> {
       marqoCalls.incrementAndGet();
       check(crop.getWidth()>=20,"correct cropped pixels");
       check(policy.topK()==3 && policy.minMargin()==.05,"matching search configuration");
       return evidence(KAIMarqoSkuCatalog.RetrievalStatus.MATCH_CANDIDATE,"SKU-"+crop.getWidth());
    };
    var analyzer = new KAIMulticlassSceneAnalyzer(ports,marqo,Map.of("plant", crop -> {
      botanistCalls.incrementAndGet();
      check(crop.getWidth()==24,"stronger flora proposal selected");
      return new KAIMulticlassSceneAnalyzer.FineLabel("Helecho",.8f,"BOTANY-1");
    }),p(20,Set.of("bottle","fruit")));
    var batch=analyzer.analyze(frame);
    check(batch.items().size()==5,"five distinct objects");
    check(batch.rawDetections()==8,"raw detections counted");
    check(batch.skippedDetections()==1,"low confidence removed");
    check(batch.duplicatesSuppressed()==2,"same-category duplicates merged");
    check(generalCalls.get()==1 && specialCalls.get()==1,"one call per detector");
    check(marqoCalls.get()==2,"Marqo only on bottle and fruit");
    check(botanistCalls.get()==1,"specialized classifier called only on plants");
    check(batch.backends().get("COCO-YOLOX").equals("ONNX-CPU"),"backend preserved");
    check(batch.backends().get("FLORA-YOLOX").equals("FLORA-ONNX"),"specialist backend preserved");
    var plant = find(batch,"plant");
    check(plant.detectorId().equals("FLORA-YOLOX"),"higher-score plant chosen");
    check(plant.detectorClassId()==2,"no cross-model numeric class ID collision");
    check(plant.fineLabel().label().equals("Helecho"),"fine-grained classification evidence");
    check(plant.fineLabel().modelId().equals("BOTANY-1"),"specialist model provenance");
    check(plant.catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.NOT_APPLICABLE,"plant avoids SKU search");
    check(plant.overlapsDifferentCategory(),"overlap warning plants/flowers");
    check(find(batch,"flower").overlapsDifferentCategory(),"overlap warning bidirectional");
    var bottle = find(batch,"bottle");
    check(bottle.catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.MATCH_CANDIDATE,"sku suggestion");
    check(bottle.candidates().size()==1 && bottle.candidates().get(0).sku().equals("SKU-20"),"SKU evidence and image crop");
    check(bottle.catalogVersion()==7,"catalog version");
    check(bottle.executionRoute().equals("CPU"),"catalog route");
    check(bottle.checkpointSha256().length()==64,"checkpoint provenance");
    check(!batch.finalIdentityDecision() && !batch.trackingOrCountingPerformed(),"no business decisions");
    check(find(batch,"person").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.NOT_APPLICABLE,"no Marqo on people");
    check(find(batch,"person").candidates().isEmpty(),"no identity from scene");
    check(find(batch,"fruit").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.MATCH_CANDIDATE,"separate catalog candidate");
    check(batch.specialistFailures()==0 && batch.catalogFailures()==0,"no failures");
    check(batch.items().get(0).category().equals("bottle"),"deterministic score order");

    var capped=new KAIMulticlassSceneAnalyzer(ports,marqo,Map.of(),p(2,Set.of("bottle"))).analyze(frame);
    check(capped.items().size()==2,"global cap applied");
    check(capped.skippedDetections()==4,"cap and low confidence counted");
    check(capped.duplicatesSuppressed()==2,"duplicates still tracked with cap");
    check(find(capped,"bottle").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.MATCH_CANDIDATE,"remaining matched");

    var unavailable = new KAIMulticlassSceneAnalyzer(List.of(general),null,Map.of(),p(10,Set.of("bottle"))).analyze(frame);
    check(find(unavailable,"bottle").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.UNAVAILABLE,"fail-closed catalog unconfigured");
    check(find(unavailable,"bottle").candidates().isEmpty(),"no fabricated candidates");
    var error = new KAIMulticlassSceneAnalyzer(List.of(general), (crop,policy)->{throw new IOException("unavailable");},
       Map.of("person",crop->{throw new IOException("botany outage");}),p(10,Set.of("bottle"))).analyze(frame);
    check(find(error,"bottle").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.ERROR,"catalog errors isolated");
    check(find(error,"person").specialistError().equals("SPECIALIST_FAILED"),"classifier errors isolated");
    check(error.catalogFailures()==1 && error.specialistFailures()==1,"error counters");
    check(find(error,"bottle").candidates().isEmpty(),"failed catalog has no candidates");
    var ambiguous=new KAIMulticlassSceneAnalyzer(List.of(general),
       (crop,policy)->evidence(KAIMarqoSkuCatalog.RetrievalStatus.AMBIGUOUS,"A"),
       Map.of(),p(10,Set.of("bottle"))).analyze(frame);
    check(find(ambiguous,"bottle").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.AMBIGUOUS,"ambiguous evidence preserved");
    var unknown=new KAIMulticlassSceneAnalyzer(List.of(general),
       (crop,policy)->evidence(KAIMarqoSkuCatalog.RetrievalStatus.UNKNOWN,"A"),
       Map.of(),p(10,Set.of("bottle"))).analyze(frame);
    check(find(unknown,"bottle").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.UNKNOWN,"unknown state preserved");
    check(find(unknown,"bottle").candidates().isEmpty(),"unknown candidates empty");
    var badVersion=new KAIMulticlassSceneAnalyzer(List.of(general),
       (crop,policy)->{throw new IOException("SCENE_CATALOG_CHANGED_DURING_ANALYSIS");},
       Map.of(),p(10,Set.of("bottle")));
    check(find(badVersion.analyze(frame),"bottle").catalogStatus()==KAIMulticlassSceneAnalyzer.CatalogStatus.ERROR,
          "injected catalog IO failure remains per-object failure");

    invalid(()->new KAIMulticlassSceneAnalyzer.Policy(0,.4f,.6f,4,5,2,.2,.1,Set.of()),"SCENE_INVALID_POLICY");
    invalid(()->new KAIMulticlassSceneAnalyzer.Policy(.1f,.4f,Float.NaN,4,5,2,.2,.1,Set.of()),"SCENE_INVALID_POLICY");
    invalid(()->new KAIMulticlassSceneAnalyzer.Policy(.1f,.4f,.6f,4,0,2,.2,.1,Set.of()),"SCENE_INVALID_POLICY");
    invalid(()->new KAIMulticlassSceneAnalyzer.DetectionSource("bad",Set.of(0),Map.of(1,"person"), general.detector()),"SCENE_INVALID_DETECTOR_CLASSES");
    invalid(()->new KAIMulticlassSceneAnalyzer.DetectionSource("",Set.of(0),Map.of(0,"person"), general.detector()),"SCENE_DETECTOR_ID_REQUIRED");
    invalid(()->new KAIMulticlassSceneAnalyzer(List.of(general,general),marqo,Map.of(),p(10,Set.of())),"SCENE_DUPLICATE_DETECTOR_ID");
    invalid(()->new KAIMulticlassSceneAnalyzer(List.of(),marqo,Map.of(),p(10,Set.of())),"SCENE_DETECTOR_COUNT");
    invalid(()->new KAIMulticlassSceneAnalyzer.FineLabel("flower",1.1f,"BOTANY"),"SCENE_FINE_CONFIDENCE_INVALID");
    invalid(()->{
      try {analyzer.analyze(null);} catch(IOException e){throw new AssertionError(e);}
    },"SCENE_INVALID_FRAME");
    // Zero objects from an active model are valid; no results may be invented.
    var empty = new KAIMulticlassSceneAnalyzer(List.of(source("EMPTY",Map.of(0,"person"),
       (image,ids,conf,nms)->result("EMPTY-RUNTIME"))),marqo,Map.of(),p(8,Set.of()));
    check(empty.analyze(frame).items().isEmpty(),"empty frame model detection");
    // A hard detector failure fails the request rather than returning partial scene claims.
    var failing = new KAIMulticlassSceneAnalyzer(List.of(source("FAIL",Map.of(0,"person"),
       (image,ids,conf,nms)->{throw new IOException("model unavailable");})),marqo,Map.of(),p(8,Set.of()));
    try {failing.analyze(frame);throw new AssertionError("detector failure should abort");}
    catch(IOException expected){check(expected.getMessage().contains("SCENE_DETECTOR_FAILED"),"no partial detector results");}
    // Small clipped boxes outside frame are eliminated before crop classification.
    var out = new KAIMulticlassSceneAnalyzer(List.of(source("CLIP",Map.of(8,"object"),
       (image,ids,conf,nms)->result("CPU",d(118,60,12,20,.9f,8)))),marqo,Map.of(),p(10,Set.of()));
    check(out.analyze(frame).items().isEmpty(),"invalid crop after clipping eliminated");
    // Catalog candidates remain immutable, and a result cannot imply identity approval.
    try {batch.items().clear();throw new AssertionError("mutable result");}
    catch(UnsupportedOperationException expected){check(true,"result immutable");}
    try {bottle.candidates().clear();throw new AssertionError("mutable candidates");}
    catch(UnsupportedOperationException expected){check(true,"candidates immutable");}
    System.out.println("KAI_MULTICLASS_SCENE_ITER11 PASS checks="+checks);
  }
}
