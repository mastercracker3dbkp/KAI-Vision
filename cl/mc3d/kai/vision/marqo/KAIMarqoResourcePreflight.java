package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.KAIModelKey;
import cl.mc3d.kai.KAIModelPlacementDecision;
import cl.mc3d.kai.KAIModelPlacementPolicy;
import cl.mc3d.kai.KAIRamInfo;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;

/**
 * Node-local, READ-ONLY resource check owned by KAI-Vision.
 *
 * No orchestration, grids, remote metadata or transport dependencies are used.
 * The caller (a KAI agent or the local Swing laboratory) supplies the model files.
 * This is NOT a reservation and does not launch or enable any model.
 */
public final class KAIMarqoResourcePreflight {
    private static final long MIB=1024L*1024L;
    private static final long GIB=1024L*MIB;
    private KAIMarqoResourcePreflight() {}

    public record Snapshot(boolean resourcesPresent, boolean ramAdmitted, boolean gpuAdmitted,
                           boolean candidateHost, String reason, long checkpointBytes,
                           long estimatedRamBytes, long ramFreeBytes, long vramRequiredBytes,
                           long vramFreeBytes, String policy) {
        public Snapshot {
            reason=Objects.requireNonNull(reason);
            policy=Objects.requireNonNull(policy);
        }
    }

    /**
     * Local preflight: verifies both files and estimates RAM/VRAM through KAI-Engine.
     * Model checksum and architecture are validated by the existing Marqo loader;
     * successful preflight alone MUST NOT authorize inference.
     */
    public static Snapshot preflight(Path weights, Path config,
                                    KAIMarqoExecutionRouter.Policy policy, int device) {
        Objects.requireNonNull(policy, "policy");
        if (weights==null || config==null || !Files.isRegularFile(weights) || !Files.isRegularFile(config))
            return missing(policy,"LOCAL_MODEL_OR_CONFIG_NOT_FOUND");
        long bytes;
        try {
            bytes=Files.size(weights);
            if (bytes<=0 || Files.size(config)<=0)
                return missing(policy,"LOCAL_MODEL_OR_CONFIG_EMPTY");
        } catch (IOException ex) {
            return missing(policy,"LOCAL_MODEL_OR_CONFIG_UNREADABLE");
        }

        KAIRamInfo ram=KAIRamInfo.query();
        // Keep generous CPU replay scratch and existing inference residents safe.
        long needed=saturatingAdd(Math.max(2L*GIB,saturatingMultiply(bytes,4L)),256L*MIB);
        boolean ramOk=ram.available() && ram.freeBytes()>=needed;
        boolean gpuOk=false;long vramNeed=0,vramFree=0;
        if (policy!=KAIMarqoExecutionRouter.Policy.CPU_ONLY) {
            try {
                KAIModelKey key=KAIModelKey.of("MARQO_ECOMMERCE_B",weights);
                KAIModelPlacementDecision placement=KAIModelPlacementPolicy.decide(key,device);
                gpuOk=placement.gpu();
                vramNeed=placement.requiredVramBytes();
                vramFree=placement.freeVramBytes();
            } catch (RuntimeException | LinkageError ex) {
                gpuOk=false;
            }
        }
        boolean candidate=candidate(true,ramOk,gpuOk,policy);
        String reason=!ramOk?"HOST_RAM_NOT_ADMITTED_READ_ONLY":
            policy==KAIMarqoExecutionRouter.Policy.GPU_ONLY&&!gpuOk?"HOST_GPU_NOT_ADMITTED_READ_ONLY":
            gpuOk?"PREFLIGHT_CANDIDATE_GPU_NOT_RESERVED":"PREFLIGHT_CANDIDATE_CPU_NOT_RESERVED";
        return new Snapshot(true,ramOk,gpuOk,candidate,reason,bytes,needed,
                ram.freeBytes(),vramNeed,vramFree,policy.name());
    }
    private static Snapshot missing(KAIMarqoExecutionRouter.Policy policy,String reason){
        return new Snapshot(false,false,false,false,reason,0,0,0,0,0,policy.name());
    }
    static long saturatingAdd(long a,long b){return Long.MAX_VALUE-a<b?Long.MAX_VALUE:a+b;}
    static long saturatingMultiply(long a,long b){return a>Long.MAX_VALUE/b?Long.MAX_VALUE:a*b;}
    static boolean candidate(boolean hasResources,boolean sufficientRam,boolean sufficientGpu,
                             KAIMarqoExecutionRouter.Policy policy){
        return hasResources && sufficientRam &&
                (policy!=KAIMarqoExecutionRouter.Policy.GPU_ONLY || sufficientGpu);
    }
}
