package cl.mc3d.kai.vision;

import cl.mc3d.kai.KAIHome;
import java.nio.file.*;
import java.util.*;

/** Locator only; KAI deliberately bundles no Vehicle Re-ID weights. */
public final class KAIVehicleReIdModelLocator {
    public record SearchReport(Path model,String source,int searchedCandidates,List<Path> sampleCandidates){public boolean found(){return model!=null;}}
    private static final List<String>NAMES=List.of(
            "veri_sbs_R50-ibn.pth","vehicle_reid_veri_sbs_r50_ibn.pth","vehicle_reid.pth","fastreid_vehicle.pth","vehicle_reid.pt","fastreid_vehicle.pt",
            "vehicle_reid.onnx","veri_reid.onnx","vehicleid_reid.onnx","fastreid_vehicle.onnx","veriwild_reid.onnx");
    private KAIVehicleReIdModelLocator(){}
    public static Path locate(Path preferred){return diagnose(preferred).model();}
    public static SearchReport diagnose(Path preferred){
        LinkedHashMap<Path,String>c=new LinkedHashMap<>();
        add(c,preferred,"preferred");
        add(c,path(System.getProperty("kai.vehicle.reid.model")),"property:kai.vehicle.reid.model");
        add(c,path(System.getenv("KAI_VEHICLE_REID")),"env:KAI_VEHICLE_REID");
        Path cwd=path(System.getProperty("user.dir"));
        for(String n:NAMES){
            add(c,KAIHome.getModelsHome().resolve("vision").resolve(n),"instance:models/vision");
            add(c,KAIHome.getModelsHome().resolve(n),"instance:models");
            add(c,KAIHome.getSharedModelsHome().resolve("vision").resolve(n),"shared:models/vision");
            add(c,KAIHome.getSharedModelsHome().resolve(n),"shared:models");
            add(c,KAIHome.getBaseHome().resolve("models/vision").resolve(n),"legacy:~/.kai/models/vision");
            add(c,KAIHome.getBaseHome().resolve("models").resolve(n),"legacy:~/.kai/models");
            if(cwd!=null){add(c,cwd.resolve(n),"user.dir");add(c,cwd.resolve("models").resolve(n),"user.dir/models");add(c,cwd.resolve("models/vision").resolve(n),"user.dir/models/vision");}
        }
        List<Path>sample=new ArrayList<>();for(var e:c.entrySet()){if(sample.size()<12)sample.add(e.getKey());if(Files.isRegularFile(e.getKey()))return new SearchReport(e.getKey().toAbsolutePath().normalize(),e.getValue(),c.size(),List.copyOf(sample));}
        return new SearchReport(null,"NOT_FOUND",c.size(),List.copyOf(sample));
    }
    private static void add(Map<Path,String>m,Path p,String s){if(p!=null)m.putIfAbsent(p.toAbsolutePath().normalize(),s);}
    private static Path path(String s){try{return s==null||s.isBlank()?null:Paths.get(s);}catch(Exception e){return null;}}
}
