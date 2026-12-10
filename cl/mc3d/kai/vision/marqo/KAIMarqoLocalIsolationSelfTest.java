package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.capability.KAIDataKind;
import java.nio.file.Files;
import java.nio.file.Path;

/** Regression proof: this module needs only KAI, never a distribution framework. */
public final class KAIMarqoLocalIsolationSelfTest {
    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }
    public static void main(String[] args) throws Exception {
        var descriptor=KAIMarqoKaiCapability.descriptor();
        check("vision".equals(descriptor.component()), "Owner must be KAI-Vision");
        check(descriptor.accepts(KAIDataKind.IMAGE), "Image input");
        check(descriptor.produces(KAIDataKind.EMBEDDING), "Embedding output");
        check(!descriptor.plannerVisible(), "Uncertified model must be hidden");
        check(Boolean.FALSE.equals(KAIMarqoKaiCapability.status().get("executionEnabled")), "Execution blocked");
        check(!KAIMarqoAvailability.available(), "Production must be disabled");
        var cpu=KAIMarqoExecutionRouter.Policy.CPU_ONLY;
        var gpu=KAIMarqoExecutionRouter.Policy.GPU_ONLY;
        var auto=KAIMarqoExecutionRouter.Policy.AUTO_FAILBACK;
        check(!KAIMarqoResourcePreflight.candidate(false,true,true,auto), "Missing model");
        check(!KAIMarqoResourcePreflight.candidate(true,false,true,auto), "No RAM");
        check(!KAIMarqoResourcePreflight.candidate(true,true,false,gpu), "GPU_ONLY without CUDA");
        check(KAIMarqoResourcePreflight.candidate(true,true,false,auto), "CPU fallback");
        check(KAIMarqoResourcePreflight.saturatingMultiply(Long.MAX_VALUE,4L)==Long.MAX_VALUE,"Overflow guard");
        check(!KAIMarqoResourcePreflight.preflight(null,null,cpu,0).candidateHost(),"Missing paths");

        Path dir=Files.createTempDirectory("kai-marqo-local-preflight-");
        String[] keys={"kai.ram.freeBytes.override","kai.ram.totalBytes.override","kai.model.placement.force"};
        String[] previous=new String[keys.length];
        for(int i=0;i<keys.length;i++)previous[i]=System.getProperty(keys[i]);
        try {
            Path weights=dir.resolve("model.safetensors"),config=dir.resolve("open_clip_config.json");
            Files.write(weights,new byte[]{1,2,3,4});
            Files.writeString(config,"{}");
            System.setProperty(keys[0],"5368709120");
            System.setProperty(keys[1],"10737418240");
            var admitted=KAIMarqoResourcePreflight.preflight(weights,config,cpu,0);
            check(admitted.resourcesPresent() && admitted.ramAdmitted() && admitted.candidateHost(),"Local CPU admission");
            check(!admitted.gpuAdmitted(),"CPU_ONLY must not probe GPU");
            System.setProperty(keys[0],"4096");
            var low=KAIMarqoResourcePreflight.preflight(weights,config,cpu,0);
            check(!low.candidateHost() && "HOST_RAM_NOT_ADMITTED_READ_ONLY".equals(low.reason()),"RAM guard");
            System.setProperty(keys[0],"5368709120");
            System.setProperty(keys[2],"CPU");
            check(!KAIMarqoResourcePreflight.preflight(weights,config,gpu,0).candidateHost(),"GPU_ONLY fail closed");
            check(KAIMarqoResourcePreflight.preflight(weights,config,auto,0).candidateHost(),"Fallback allowed");
        } finally {
            for(int i=0;i<keys.length;i++) {
                if(previous[i]==null)System.clearProperty(keys[i]);
                else System.setProperty(keys[i],previous[i]);
            }
            Files.deleteIfExists(dir.resolve("model.safetensors"));
            Files.deleteIfExists(dir.resolve("open_clip_config.json"));
            Files.deleteIfExists(dir);
        }
        System.out.println("[KAI-MARQO-LOCAL-ISOLATION] PASS owner=KAI localCpuAdmission=true gpuOnlyFailClosed=true inferBlocked=true");
    }
}
