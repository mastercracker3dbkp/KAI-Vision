package cl.mc3d.kai.vision;

import java.util.Set;

/** Focused V6.32.0 route-classification and policy-accounting test. */
public final class KAIVehicleRuntimeCertificationSelfTest {
    private KAIVehicleRuntimeCertificationSelfTest() { }

    public static void main(String[] args) {
        require(KAIVehicleRuntimeCertification.classifyBackend("KAI_NATIVE_FASTREID_PTH_PHOENIX_CUDA_RESIDENT_V6")
                == KAIVehicleRuntimeCertification.Route.CUDA_RESIDENT, "resident");
        require(KAIVehicleRuntimeCertification.classifyBackend("KAI_NATIVE_YOLO_ONNX_CUDA_CONV_V6")
                == KAIVehicleRuntimeCertification.Route.CUDA_HYBRID, "hybrid");
        require(KAIVehicleRuntimeCertification.classifyBackend("KAI_NATIVE_FASTREID_PTH_CPU_V6")
                == KAIVehicleRuntimeCertification.Route.CPU_FALLBACK, "cpu");
        require(KAIVehicleRuntimeCertification.classifyBackend("KAI_CLASSICAL_ANPR_JAVA_V1")
                == KAIVehicleRuntimeCertification.Route.CLASSICAL_JAVA, "classical");
        require(KAIVehicleRuntimeCertification.classifyBackends(Set.of("CUDA_RESIDENT", "KAI_NATIVE_FASTREID_PTH_CPU"))
                == KAIVehicleRuntimeCertification.Route.MIXED, "mixed");

        var after = new KAIVehicleReIdModel.RuntimeDiagnostics("CUDA_RESIDENT_FASTREID_GRAPH", true, true, true,
                "PROMOTED", 8, 0, 1, 8, 8, 800, 0, 120);
        var before = new KAIVehicleReIdModel.RuntimeDiagnostics("CUDA_RESIDENT_FASTREID_GRAPH", true, true, true,
                "PROMOTED", 3, 0, 1, 3, 3, 300, 0, 120);
        var delta = after.delta(before);
        require(delta.cudaResidentExecutions()==5 && delta.h2dCount()==5 && delta.d2hCount()==5, "delta resident boundary");
        require(delta.cpuFallbackExecutions()==0, "fallback zero");
        System.out.println("[KAI-VEHICLE-RUNTIME-CERT-SELFTEST] PASS route=CUDA_RESIDENT delta.cuda=5 h2d=5 d2h=5 cpuFallback=0 policy="
                + KAIVehicleRuntimeCertification.POLICY + " build=" + KAIVehicleRuntimeCertification.BUILD);
    }

    private static void require(boolean value, String what) {
        if (!value) throw new AssertionError(what);
    }
}
