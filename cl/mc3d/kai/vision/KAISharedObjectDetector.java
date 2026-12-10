package cl.mc3d.kai.vision;

import cl.mc3d.kai.*;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Node-local shared generic object detector. The model residency key is independent of the
 * logical class filter, so VehicleDetectionService and PersonDetectionService reuse the same
 * loaded YOLO/YOLOX weights instead of consuming RAM twice.
 */
public final class KAISharedObjectDetector implements AutoCloseable {
    private static final ConcurrentHashMap<String, Shared> SHARED = new ConcurrentHashMap<>();

    private final String cacheKey;
    private final Shared shared;
    private boolean closed;

    private KAISharedObjectDetector(String cacheKey, Shared shared) {
        this.cacheKey = cacheKey;
        this.shared = shared;
    }

    public static KAISharedObjectDetector open(Path path, String family) {
        Path p = path.toAbsolutePath().normalize();
        String f = normalizeFamily(family);
        String cacheKey = p + "|" + f;
        try {
            Shared s = SHARED.compute(cacheKey, (k, old) -> {
                if (old != null) { old.refs.incrementAndGet(); return old; }
                try { return new Shared(p, f); }
                catch (Exception e) { throw new SharedInitException(e); }
            });
            return new KAISharedObjectDetector(cacheKey, s);
        } catch (SharedInitException e) {
            Throwable c = e.getCause();
            throw c instanceof RuntimeException r ? r : new IllegalStateException("Cannot open shared object detector", c);
        }
    }

    public KAIVehicleDetector.Result detect(BufferedImage image, Set<Integer> classIds,
                                             float confidenceThreshold, float nmsIouThreshold) {
        if (closed) throw new IllegalStateException("detector is closed");
        return shared.detect(image, classIds, confidenceThreshold, nmsIouThreshold);
    }

    public String backendId() { return shared.backendId(); }
    public boolean proxy() { return shared.local == null; }

    @Override public synchronized void close() {
        if (closed) return;
        closed = true;
        SHARED.computeIfPresent(cacheKey, (k, s) -> {
            if (s.refs.decrementAndGet() <= 0) { s.close(); return null; }
            return s;
        });
    }

    private static String normalizeFamily(String family) {
        if (family == null || family.isBlank()) return "yolox";
        String f = family.trim().toLowerCase(Locale.ROOT);
        return f.equals("generic-yolo-lab") ? "yolo" : f;
    }

    private static final class Shared implements AutoCloseable {
        final Path path;
        final String family;
        final KAIModelKey key;
        final AtomicInteger refs = new AtomicInteger(1);
        KAIModelLease lease;
        KAIYoloObjectDetector local;
        KAILocalResourceServer server;
        KAIModelRuntimeRegistry.Registration evictionRegistration;
        volatile KAIModelResidency proxyOwner;

        Shared(Path path, String family) throws Exception {
            this.path = path;
            this.family = family;
            this.key = KAIModelKey.of("OBJECT_DETECTOR", path, Map.of("family", family));
            KAINodeRuntime runtime = KAINodeRuntime.start();
            KAIModelLease acquired = KAIModelResidencyManager.tryAcquire(key, runtime).orElse(null);
            KAIModelResidency observed = KAIModelResidencyManager.find(key).orElse(null);
            boolean owner = acquired != null && (observed == null || observed.ownedBy(runtime));
            if (owner) {
                lease = acquired;
                KAIModelPlacementDecision d = KAIResourceManager.decidePlacement(key, 0);
                lease.markPlacement(d);
                if (d.cpu()) KAIResourceManager.ensureCpuRam(key, key.size());
                local = new KAIYoloObjectDetector(KAIYoloOnnxModel.load(path), family);
                if (!KAIStandaloneTestScope.active()) server = KAILocalResourceServer.start(lease, this::handleLocal);
                lease.markState(d.gpu() ? KAIModelResidencyState.GPU_RESIDENT : KAIModelResidencyState.CPU_RESIDENT);
                evictionRegistration = KAIModelRuntimeRegistry.register(lease, this::evictOwnedRuntime);
            } else {
                if (KAIStandaloneTestScope.active())
                    throw new IllegalStateException("Standalone Task Builder requires local detector ownership: " + key.id());
                proxyOwner = awaitOwner();
            }
        }

        KAIVehicleDetector.Result detect(BufferedImage image, Set<Integer> classIds,
                                         float confidenceThreshold, float nmsIouThreshold) {
            Set<Integer> ids = classIds == null ? Set.of() : Set.copyOf(classIds);
            if (local != null) {
                try (KAIModelUse use = lease.beginTask()) {
                    return local.detect(image, ids, confidenceThreshold, nmsIouThreshold);
                }
            }
            Map<String,String> params = new LinkedHashMap<>();
            params.put("classIds", join(ids));
            params.put("confidence", Float.toString(confidenceThreshold));
            params.put("nmsIou", Float.toString(nmsIouThreshold));
            KAILocalResourceResponse r = KAILocalResourceClient.invoke(refreshOwner(),
                    KAILocalResourceRequest.of(key.id(), "object.detect", params, KAILocalPayloads.imagePng(image)));
            if (!r.success()) throw new IllegalStateException("Delegated object detection failed: " + r.error());
            return decode(r.payload());
        }

        String backendId() { return local != null ? local.backendId() : "NODE_LOCAL_PROXY/" + family; }

        private KAILocalResourceResponse handleLocal(KAILocalResourceRequest req) {
            long t0 = System.nanoTime();
            if (!"object.detect".equals(req.operation()))
                return KAILocalResourceResponse.error(req, "UNSUPPORTED_OPERATION", lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime()-t0);
            try {
                Set<Integer> ids = parseIds(req.meta("classIds", ""));
                float confidence = parseFloat(req.meta("confidence", "0.25"), 0.25f);
                float nms = parseFloat(req.meta("nmsIou", "0.45"), 0.45f);
                KAIVehicleDetector.Result result = local.detect(KAILocalPayloads.image(req.payload()), ids, confidence, nms);
                return KAILocalResourceResponse.ok(req, Map.of("backend", result.backend()), encode(result),
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime()-t0);
            } catch (Throwable e) {
                return KAILocalResourceResponse.error(req, e.getClass().getSimpleName()+": "+String.valueOf(e.getMessage()),
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime()-t0);
            }
        }

        private KAIModelResidency refreshOwner() {
            KAIModelResidency r = KAIModelResidencyManager.find(key).orElse(null);
            if (r != null) proxyOwner = r;
            if (proxyOwner == null) throw new IllegalStateException("Object detector owner unavailable");
            return proxyOwner;
        }

        private KAIModelResidency awaitOwner() {
            long deadline = System.nanoTime() + Math.max(5000L, Long.getLong("kai.resource.owner.wait.ms",180000L))*1_000_000L;
            do {
                KAIModelResidency r = KAIModelResidencyManager.find(key).orElse(null);
                if (r != null && (r.state()==KAIModelResidencyState.CPU_RESIDENT || r.state()==KAIModelResidencyState.GPU_RESIDENT)
                        && r.hasLocalEndpoint() && "KAI_LOCAL_IPC_V2".equals(r.localEndpointProtocol())) return r;
                try { Thread.sleep(100); } catch (InterruptedException e) { Thread.currentThread().interrupt(); break; }
            } while (System.nanoTime() < deadline);
            throw new IllegalStateException("Object detector owner did not become ready: " + key.id());
        }

        private void evictOwnedRuntime() {
            if (server != null) try { server.close(); } catch (Exception ignored) { }
            server = null;
            if (local != null) try { local.close(); } catch (Exception ignored) { }
            local = null;
        }

        @Override public void close() {
            if (evictionRegistration != null) try { evictionRegistration.close(); } catch (Exception ignored) { }
            evictionRegistration = null;
            evictOwnedRuntime();
            if (lease != null && lease.isOpen()) lease.close();
        }
    }

    private static byte[] encode(KAIVehicleDetector.Result r) {
        try {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            DataOutputStream o = new DataOutputStream(b);
            o.writeInt(r.detections().size());
            for (KAIVehicleDetection d : r.detections()) {
                o.writeInt(d.x());o.writeInt(d.y());o.writeInt(d.width());o.writeInt(d.height());
                o.writeFloat(d.confidence());o.writeInt(d.classId());o.writeUTF(d.className());
            }
            o.writeDouble(r.preprocessMs());o.writeDouble(r.inferenceMs());o.writeDouble(r.decodeMs());
            o.writeUTF(r.backend());o.writeInt(r.inputWidth());o.writeInt(r.inputHeight());o.flush();
            return b.toByteArray();
        } catch (IOException e) { throw new IllegalStateException(e); }
    }

    private static KAIVehicleDetector.Result decode(byte[] p) {
        try {
            DataInputStream in = new DataInputStream(new ByteArrayInputStream(p));
            int n = in.readInt();
            ArrayList<KAIVehicleDetection> ds = new ArrayList<>(n);
            for (int i=0;i<n;i++) ds.add(new KAIVehicleDetection(in.readInt(),in.readInt(),in.readInt(),in.readInt(),in.readFloat(),in.readInt(),in.readUTF()));
            return new KAIVehicleDetector.Result(ds,in.readDouble(),in.readDouble(),in.readDouble(),in.readUTF(),in.readInt(),in.readInt());
        } catch (IOException e) { throw new IllegalStateException(e); }
    }

    private static String join(Set<Integer> ids) {
        StringBuilder b = new StringBuilder();
        for (int id : ids) { if (b.length()>0) b.append(','); b.append(id); }
        return b.toString();
    }
    private static Set<Integer> parseIds(String s) {
        LinkedHashSet<Integer> out = new LinkedHashSet<>();
        if (s != null) for (String q : s.split(",")) try { if (!q.isBlank()) out.add(Integer.parseInt(q.trim())); } catch (Exception ignored) { }
        return out;
    }
    private static float parseFloat(String s, float d) { try { return s == null ? d : Float.parseFloat(s); } catch (Exception e) { return d; } }
    private static final class SharedInitException extends RuntimeException { SharedInitException(Throwable cause) { super(cause); } }
}
