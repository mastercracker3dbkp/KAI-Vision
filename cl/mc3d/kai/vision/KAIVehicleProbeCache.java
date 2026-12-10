package cl.mc3d.kai.vision;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.HexFormat;

/** Persistent cache for a Vehicle Re-ID probe embedding. */
public final class KAIVehicleProbeCache {
    private static final int MAGIC = 0x4b565043; // KVPC
    private static final int FORMAT = 1;
    private static final String SCHEMA = "V6.32.0";

    public record Entry(float[] embedding, String backend) {
        public Entry {
            if (embedding == null || embedding.length == 0) throw new IllegalArgumentException("embedding required");
            embedding = embedding.clone();
            backend = backend == null || backend.isBlank() ? "UNKNOWN" : backend;
        }
        @Override public float[] embedding(){ return embedding.clone(); }
    }

    private KAIVehicleProbeCache() { }

    public static Entry load(Path probe, Path model) {
        if (!enabled() || refreshRequested()) return null;
        try {
            Path f = cacheFile(probe, model);
            if (!Files.isRegularFile(f)) return null;
            try (DataInputStream in = new DataInputStream(Files.newInputStream(f))) {
                if (in.readInt() != MAGIC || in.readInt() != FORMAT) return null;
                String schema = in.readUTF();
                if (!SCHEMA.equals(schema)) return null;
                int n = in.readInt();
                if (n <= 0 || n > 65536) return null;
                String backend = in.readUTF();
                float[] v = new float[n];
                for (int i=0;i<n;i++) v[i]=in.readFloat();
                return new Entry(v, backend);
            }
        } catch (Throwable ignored) {
            return null;
        }
    }

    public static void store(Path probe, Path model, float[] embedding, String backend) {
        if (!enabled() || embedding == null || embedding.length == 0) return;
        try {
            Path f = cacheFile(probe, model);
            Files.createDirectories(f.getParent());
            Path tmp = f.resolveSibling(f.getFileName().toString()+".tmp");
            try (DataOutputStream out = new DataOutputStream(Files.newOutputStream(tmp))) {
                out.writeInt(MAGIC); out.writeInt(FORMAT); out.writeUTF(SCHEMA);
                out.writeInt(embedding.length); out.writeUTF(backend == null ? "UNKNOWN" : backend);
                for(float x:embedding) out.writeFloat(x);
            }
            try { Files.move(tmp,f,StandardCopyOption.REPLACE_EXISTING,StandardCopyOption.ATOMIC_MOVE); }
            catch (java.nio.file.AtomicMoveNotSupportedException ex) { Files.move(tmp,f,StandardCopyOption.REPLACE_EXISTING); }
        } catch (Throwable t) {
            System.out.println("[KAI-VEHICLE-PROBE-CACHE] persistFailed=true reason="+oneLine(t));
        }
    }

    public static String keyId(Path probe, Path model) {
        try { return cacheKey(probe, model).substring(0,12); }
        catch(Throwable t){ return "-"; }
    }

    private static Path cacheFile(Path probe, Path model) throws IOException {
        String configured=System.getProperty("kai.vehicle.probe.cache.dir","").trim();
        Path dir=configured.isEmpty()?cl.mc3d.kai.KAIHome.getCacheHome().resolve("vehicle-probe"):Path.of(configured);
        return dir.toAbsolutePath().normalize().resolve(cacheKey(probe,model)+".kvpc");
    }

    private static String cacheKey(Path probe, Path model) throws IOException {
        Path p=probe.toAbsolutePath().normalize(),m=model.toAbsolutePath().normalize();
        String raw=SCHEMA+"|probe="+p+"|ps="+Files.size(p)+"|pm="+Files.getLastModifiedTime(p).toMillis()
                +"|model="+m+"|ms="+Files.size(m)+"|mm="+Files.getLastModifiedTime(m).toMillis()
                +"|iw="+System.getProperty("kai.vehicle.reid.inputWidth","256")
                +"|ih="+System.getProperty("kai.vehicle.reid.inputHeight","256");
        try { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(raw.getBytes(StandardCharsets.UTF_8))); }
        catch(Exception e){ throw new IOException(e); }
    }

    private static boolean enabled(){return Boolean.parseBoolean(System.getProperty("kai.vehicle.probe.cache.persist","true"));}
    private static boolean refreshRequested(){return Boolean.parseBoolean(System.getProperty("kai.vehicle.probe.cache.refresh","false"));}
    private static String oneLine(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return (r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');}
}
