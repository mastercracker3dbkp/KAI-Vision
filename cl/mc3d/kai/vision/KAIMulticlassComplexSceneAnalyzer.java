package cl.mc3d.kai.vision;

import cl.mc3d.kai.vision.marqo.KAIMarqoExecutionRouter;
import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Iteration 12: optional multi-scale/dense-scene analysis surrounding the
 * unchanged iteration-11 YOLOX/Marqo pipeline. All coordinates refer to the
 * ORIGINAL frame. A spatial overlap is NOT evidence of true occlusion, depth,
 * biological identity, or a new object that the detectors failed to find.
 * This class never owns models, changes checkpoints or writes training labels.
 */
public final class KAIMulticlassComplexSceneAnalyzer {
    /**
     * Bounded high-resolution tiled re-detection; 0 tiles disables it.
     * maxTiles counts extra calls PER DETECTOR. If coverage would exceed the
     * budget, the request FAILS CLOSED rather than silently skipping areas.
     */
    public record Config(int tileSide, double tileOverlap, int maxTiles,
                         double linkOverlapFraction, double containmentFraction,
                         double classConflictIou, double tinyObjectAreaFraction) {
        public Config {
            if (tileSide < 32 || tileSide > 4096 ||
                    !Double.isFinite(tileOverlap) || tileOverlap < 0 || tileOverlap >= 0.75 ||
                    maxTiles < 0 || maxTiles > 16 ||
                    !fraction(linkOverlapFraction) || linkOverlapFraction == 0 ||
                    !fraction(containmentFraction) || containmentFraction == 0 ||
                    !fraction(classConflictIou) || classConflictIou == 0 ||
                    !fraction(tinyObjectAreaFraction))
                throw new IllegalArgumentException("COMPLEX_INVALID_CONFIG");
        }
    }
    public enum Warning {
        POSSIBLE_OCCLUSION, OVERLAPS_SAME_CATEGORY, OVERLAPS_DIFFERENT_CATEGORY,
        CATEGORY_CONFLICT, NEAR_CONTAINMENT, SMALL_IN_SCENE
    }
    public record Rect(int x, int y, int width, int height) {
        public Rect {
            if (x < 0 || y < 0 || width < 1 || height < 1)
                throw new IllegalArgumentException("COMPLEX_INVALID_TILE");
        }
    }
    /** Undirected relation; maximum directional coverage is NOT visible fraction. */
    public record Relation(int itemA, int itemB, double iou,
                           double fractionOfA, double fractionOfB,
                           boolean categoryConflictCandidate) {}
    public record Evidence(int itemIndex, Set<Warning> warnings,
                           List<Integer> relatedItemIndices,
                           double maximumIou, double maximumIntersectionOverOwnArea,
                           int groupId) {
        public Evidence {
            warnings = Set.copyOf(warnings);
            relatedItemIndices = List.copyOf(relatedItemIndices);
        }
    }
    public record Group(int groupId, List<Integer> itemIndices) {
        public Group { itemIndices = List.copyOf(itemIndices); }
    }
    public record Result(KAIMulticlassSceneAnalyzer.Batch scene,
                         List<Rect> additionalTiles,
                         List<Evidence> evidence, List<Relation> relations,
                         List<Group> groups, Map<String, Integer> detectorCalls) {
        public Result {
            Objects.requireNonNull(scene, "scene");
            additionalTiles = List.copyOf(additionalTiles);
            evidence = List.copyOf(evidence);
            relations = List.copyOf(relations);
            groups = List.copyOf(groups);
            detectorCalls = Map.copyOf(detectorCalls);
        }
    }

    private static final long MAX_TOTAL_TILE_PIXELS = 80_000_000L;

    private final List<KAIMulticlassSceneAnalyzer.DetectionSource> models;
    private final KAIMulticlassSceneAnalyzer.CatalogPort catalog;
    private final Map<String, KAIMulticlassSceneAnalyzer.Specialist> specialists;
    private final KAIMulticlassSceneAnalyzer.Policy policy;
    private final Config config;
    private final KAIMarqoSkuCatalog catalogHandle;

    public KAIMulticlassComplexSceneAnalyzer(
            List<KAIMulticlassSceneAnalyzer.DetectionSource> models,
            KAIMulticlassSceneAnalyzer.CatalogPort catalog,
            Map<String, KAIMulticlassSceneAnalyzer.Specialist> specialists,
            KAIMulticlassSceneAnalyzer.Policy policy, Config config) {
        this(models,catalog,specialists,policy,config,null);
    }
    private KAIMulticlassComplexSceneAnalyzer(
            List<KAIMulticlassSceneAnalyzer.DetectionSource> models,
            KAIMulticlassSceneAnalyzer.CatalogPort catalog,
            Map<String, KAIMulticlassSceneAnalyzer.Specialist> specialists,
            KAIMulticlassSceneAnalyzer.Policy policy, Config config,
            KAIMarqoSkuCatalog catalogHandle) {
        this.models=List.copyOf(Objects.requireNonNull(models,"models"));
        this.catalog=catalog;
        this.specialists=specialists == null ? Map.of() : Map.copyOf(specialists);
        this.policy=Objects.requireNonNull(policy,"policy");
        this.config=Objects.requireNonNull(config,"config");
        this.catalogHandle=catalogHandle;
        // Validate existing policy/class/ID invariants using the original engine.
        new KAIMulticlassSceneAnalyzer(this.models,this.catalog,this.specialists,this.policy);
    }

    /** Real KAI bindings; Marqo's original experimental/certification guards apply. */
    public static KAIMulticlassComplexSceneAnalyzer fromKAI(
            List<KAIMulticlassSceneAnalyzer.YoloBinding> models,
            KAIMarqoExecutionRouter marqo, KAIMarqoSkuCatalog catalog,
            Map<String, KAIMulticlassSceneAnalyzer.Specialist> specialists,
            KAIMulticlassSceneAnalyzer.Policy policy, Config config) {
        Objects.requireNonNull(models,"models");
        var sources=new ArrayList<KAIMulticlassSceneAnalyzer.DetectionSource>();
        for (var b : models) {
            Objects.requireNonNull(b,"binding");
            sources.add(new KAIMulticlassSceneAnalyzer.DetectionSource(
                    b.modelId(),b.classIds(),b.categoryById(),b.yolo()::detect));
        }
        KAIMulticlassSceneAnalyzer.CatalogPort port = null;
        if (marqo != null && catalog != null) {
            port=(crop,p) -> {
                var encoded=marqo.encode(crop);
                var retrieval=catalog.search(encoded.embedding(),p.topK(),p.minCosine(),p.minMargin());
                return new KAIMulticlassSceneAnalyzer.CatalogEvidence(retrieval.status(),retrieval.candidates(),
                        retrieval.catalogVersion(),catalog.checkpointSha256(),encoded.route().name(),
                        encoded.recoveredFromGpuFailure());
            };
        }
        return new KAIMulticlassComplexSceneAnalyzer(sources,port,specialists,policy,config,catalog);
    }

    public Result analyze(BufferedImage frame) throws IOException {
        // The base analyzer checks frame bounds; validate BEFORE allocating tiles.
        if (frame == null || frame.getWidth() < 1 || frame.getHeight() < 1 ||
                frame.getWidth() > 8192 || frame.getHeight() > 8192 ||
                (long)frame.getWidth()*frame.getHeight() > 32_000_000L)
            throw new IllegalArgumentException("SCENE_INVALID_FRAME");
        final List<Rect> tiles=planTiles(frame.getWidth(),frame.getHeight(),config);
        final Map<String,Integer> calls=new LinkedHashMap<>();
        final List<KAIMulticlassSceneAnalyzer.DetectionSource> augmented=new ArrayList<>();
        for (var model : models) {
            calls.put(model.modelId(),0);
            KAIMulticlassSceneAnalyzer.DetectorPort augmentedPort=(image,ids,minConf,nms)-> {
                // The caller's image is the input frame, not an arbitrary tile.
                var base=Objects.requireNonNull(model.detector().detect(image,ids,minConf,nms),"base result");
                calls.merge(model.modelId(),1,Integer::sum);
                var combined=new ArrayList<KAIVehicleDetection>(base.detections());
                double preprocess=base.preprocessMs(), inference=base.inferenceMs(), decode=base.decodeMs();
                for (Rect tile : tiles) {
                    BufferedImage cut=copyCrop(image,tile);
                    var extra=Objects.requireNonNull(model.detector().detect(cut,ids,minConf,nms),"tile result");
                    calls.merge(model.modelId(),1,Integer::sum);
                    preprocess+=extra.preprocessMs();inference+=extra.inferenceMs();decode+=extra.decodeMs();
                    for (var d : extra.detections()) {
                        long right=Math.min((long)tile.width(), (long)d.x()+d.width());
                        long bottom=Math.min((long)tile.height(),(long)d.y()+d.height());
                        if (d.x()>=tile.width() || d.y()>=tile.height() || right<=d.x() || bottom<=d.y()) continue;
                        // Offset AFTER clipping to tile boundaries. Prevent overflow.
                        combined.add(new KAIVehicleDetection(tile.x()+d.x(),tile.y()+d.y(),
                                (int)right-d.x(),(int)bottom-d.y(),d.confidence(),d.classId(),d.className()));
                        if (combined.size()>2048) throw new IOException("COMPLEX_EXCESSIVE_MULTISCALE_DETECTIONS");
                    }
                }
                return new KAIVehicleDetector.Result(combined,preprocess,inference,decode,
                        base.backend()+(tiles.isEmpty()?"":"+TILED"),base.inputWidth(),base.inputHeight());
            };
            augmented.add(new KAIMulticlassSceneAnalyzer.DetectionSource(model.modelId(),
                    model.selectedClasses(),model.categoryById(),augmentedPort));
        }
        long version=catalogHandle==null?-1:catalogHandle.version();
        // Deliberately reuse the original dedup/crop/search/fail-closed contracts.
        var scene=new KAIMulticlassSceneAnalyzer(augmented,catalog,specialists,policy).analyze(frame);
        if (catalogHandle!=null && catalogHandle.version()!=version)
            throw new IOException("SCENE_CATALOG_CHANGED_DURING_ANALYSIS");
        if (version>=0) for (var item:scene.items())
            if (item.catalogVersion()>=0 && item.catalogVersion()!=version)
                throw new IOException("SCENE_CATALOG_CHANGED_DURING_ANALYSIS");
        return assess(scene,tiles,calls,frame.getWidth(),frame.getHeight(),config);
    }

    /** Also usable for scene data returned by an existing trained detector. */
    public static Result assess(KAIMulticlassSceneAnalyzer.Batch scene, List<Rect> tiles,
                                Map<String,Integer> calls, int width, int height, Config cfg) {
        Objects.requireNonNull(scene,"scene");Objects.requireNonNull(tiles,"tiles");
        Objects.requireNonNull(calls,"calls");Objects.requireNonNull(cfg,"cfg");
        if(width<1 || height<1)throw new IllegalArgumentException("COMPLEX_INVALID_FRAME");
        int n=scene.items().size();
        List<EnumSet<Warning>> flags=new ArrayList<>(n);
        List<List<Integer>> peers=new ArrayList<>(n);
        double[] maxIoU=new double[n], maxOwn=new double[n];
        int[] parent=new int[n];
        for(int i=0;i<n;i++) {
            flags.add(EnumSet.noneOf(Warning.class));peers.add(new ArrayList<>());parent[i]=i;
            var item=scene.items().get(i);
            if((double)item.width()*item.height()/((double)width*height)<=cfg.tinyObjectAreaFraction())
                flags.get(i).add(Warning.SMALL_IN_SCENE);
        }
        var relations=new ArrayList<Relation>();
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++) {
            var a=scene.items().get(i);var b=scene.items().get(j);
            long x1=Math.max((long)a.x(),(long)b.x()),y1=Math.max((long)a.y(),(long)b.y());
            long x2=Math.min((long)a.x()+a.width(),(long)b.x()+b.width());
            long y2=Math.min((long)a.y()+a.height(),(long)b.y()+b.height());
            long inter=Math.max(0L,x2-x1)*Math.max(0L,y2-y1);
            if(inter==0)continue;
            double areaA=(double)a.width()*a.height(),areaB=(double)b.width()*b.height();
            double ownA=inter/areaA,ownB=inter/areaB,iou=inter/(areaA+areaB-inter);
            boolean categoryDiff=!a.category().equals(b.category());
            boolean conflict=categoryDiff && iou>=cfg.classConflictIou();
            relations.add(new Relation(i,j,iou,ownA,ownB,conflict));
            peers.get(i).add(j);peers.get(j).add(i);
            maxIoU[i]=Math.max(maxIoU[i],iou);maxIoU[j]=Math.max(maxIoU[j],iou);
            maxOwn[i]=Math.max(maxOwn[i],ownA);maxOwn[j]=Math.max(maxOwn[j],ownB);
            if(categoryDiff){flags.get(i).add(Warning.OVERLAPS_DIFFERENT_CATEGORY);
                             flags.get(j).add(Warning.OVERLAPS_DIFFERENT_CATEGORY);}
            else {flags.get(i).add(Warning.OVERLAPS_SAME_CATEGORY);
                  flags.get(j).add(Warning.OVERLAPS_SAME_CATEGORY);}
            if(conflict){flags.get(i).add(Warning.CATEGORY_CONFLICT);
                         flags.get(j).add(Warning.CATEGORY_CONFLICT);}
            if(ownA>=cfg.containmentFraction() || ownB>=cfg.containmentFraction()){
                flags.get(i).add(Warning.NEAR_CONTAINMENT); flags.get(j).add(Warning.NEAR_CONTAINMENT);
            }
            if(ownA>=cfg.linkOverlapFraction() || ownB>=cfg.linkOverlapFraction()){
                flags.get(i).add(Warning.POSSIBLE_OCCLUSION);
                flags.get(j).add(Warning.POSSIBLE_OCCLUSION);
                union(parent,i,j);
            }
        }
        var groupMembers=new LinkedHashMap<Integer,List<Integer>>();
        for(int i=0;i<n;i++)groupMembers.computeIfAbsent(root(parent,i),k->new ArrayList<>()).add(i);
        var groups=new ArrayList<Group>();
        var groupIdByRoot=new HashMap<Integer,Integer>();
        for(var e:groupMembers.entrySet())if(e.getValue().size()>1){
            int id=groups.size();groupIdByRoot.put(e.getKey(),id);
            groups.add(new Group(id,e.getValue()));
        }
        var evidence=new ArrayList<Evidence>(n);
        for(int i=0;i<n;i++){
            Collections.sort(peers.get(i));
            evidence.add(new Evidence(i,flags.get(i),peers.get(i),maxIoU[i],maxOwn[i],
                    groupIdByRoot.getOrDefault(root(parent,i),-1)));
        }
        return new Result(scene,tiles,evidence,relations,groups,calls);
    }

    /** Coverage is deterministic, left-to-right then top-to-bottom; never partial. */
    public static List<Rect> planTiles(int width,int height,Config cfg) throws IOException {
        Objects.requireNonNull(cfg,"cfg");
        if(width<1 || height<1 || width>8192 || height>8192 || (long)width*height>32_000_000L)
            throw new IllegalArgumentException("SCENE_INVALID_FRAME");
        if(cfg.maxTiles()==0 || (width<=cfg.tileSide() && height<=cfg.tileSide())) return List.of();
        int tileW=Math.min(width,cfg.tileSide()),tileH=Math.min(height,cfg.tileSide());
        int step=Math.max(1,(int)Math.floor(cfg.tileSide()*(1-cfg.tileOverlap())));
        var xs=starts(width,tileW,step);var ys=starts(height,tileH,step);
        long tileCount=(long)xs.size()*ys.size();
        if(tileCount>cfg.maxTiles())throw new IOException("COMPLEX_TILE_BUDGET_EXCEEDED");
        if(tileCount*tileW*tileH>MAX_TOTAL_TILE_PIXELS)
            throw new IOException("COMPLEX_TILE_PIXEL_BUDGET_EXCEEDED");
        var tiles=new ArrayList<Rect>();
        for(int y:ys)for(int x:xs)tiles.add(new Rect(x,y,tileW,tileH));
        return List.copyOf(tiles);
    }
    private static List<Integer> starts(int dimension,int size,int step){
        var result=new ArrayList<Integer>();result.add(0);
        if(dimension<=size)return result;
        int last=dimension-size;
        for(int p=step;p<last;p+=step)result.add(p);
        if(result.get(result.size()-1)!=last)result.add(last);
        return result;
    }
    private static BufferedImage copyCrop(BufferedImage image,Rect tile){
        var out=new BufferedImage(tile.width(),tile.height(),BufferedImage.TYPE_INT_RGB);
        Graphics2D g=out.createGraphics();
        try{g.drawImage(image,0,0,tile.width(),tile.height(),tile.x(),tile.y(),
                        tile.x()+tile.width(),tile.y()+tile.height(),null);}finally{g.dispose();}
        return out;
    }
    private static boolean fraction(double v){return Double.isFinite(v) && v>=0 && v<=1;}
    private static int root(int[] p,int x){while(p[x]!=x){p[x]=p[p[x]];x=p[x];}return x;}
    private static void union(int[] p,int a,int b){a=root(p,a);b=root(p,b);if(a!=b)p[b]=a;}
}
