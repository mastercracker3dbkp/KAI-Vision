package cl.mc3d.kai.vision;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Locale;

/** Selects the native KAI Vehicle Re-ID backend from the model artifact. */
public final class KAIVehicleReIdModelLoader {
    private KAIVehicleReIdModelLoader(){}
    public static KAIVehicleReIdModel load(Path path) throws IOException {
        try { return new KAISharedVehicleReIdModel(path); }
        catch (IOException e) { throw e; }
        catch (Exception e) { throw new IOException("Cannot open shared Vehicle Re-ID model: " + path, e); }
    }
    static KAIVehicleReIdModel loadLocal(Path path) throws IOException {
        if(path==null) throw new IOException("Vehicle Re-ID model path is null");
        String n=path.getFileName().toString().toLowerCase(Locale.ROOT);
        if(n.endsWith(".pth")||n.endsWith(".pt")) return KAIVehicleReIdFastReidPthModel.load(path);
        if(n.endsWith(".onnx")) return KAIVehicleReIdOnnxModel.load(path);
        throw new IOException("Unsupported Vehicle Re-ID model extension: "+path+" (expected .pth/.pt/.onnx)");
    }
}
