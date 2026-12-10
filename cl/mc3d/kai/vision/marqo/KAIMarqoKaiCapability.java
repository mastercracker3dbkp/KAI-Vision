package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.capability.KAICapability;
import cl.mc3d.kai.capability.KAIDataKind;
import java.io.Serializable;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.List;
import java.util.Set;

/**
 * KAI-Vision owns this descriptor; CSF is only the infrastructure that schedules
 * the owning server agent. This descriptor is *not* published in any CSF catalog.
 *
 * Kept planner-invisible until certified model parity, physical CUDA and the
 * KAIManager executor wiring are completed. KAI-Engine's immutable STANDARD
 * catalog requires a separately reviewed integration to make it planner-visible.
 */
public final class KAIMarqoKaiCapability {
    public static final String ID = "vision.product-embedding-marqo-b";
    // Canonical KAI registry is the single authoritative descriptor source.
    // Do not create a second KAI or CSF capability catalog here.
    private static final KAICapability DESCRIPTOR =
        cl.mc3d.kai.capability.KAICapabilityRegistry.standard().require(ID);

    private KAIMarqoKaiCapability() {}

    /** Local KAI-Vision descriptor; not a CSF capability advertisement. */
    public static KAICapability descriptor() { return DESCRIPTOR; }

    /** Status owned and controlled by KAI, not registered in Falcon CSF. */
    public static Map<String,Serializable> status() {
        Map<String,Serializable> state = new LinkedHashMap<>();
        state.put("owner", "KAI");
        state.put("component", "KAI-Vision");
        state.put("id", DESCRIPTOR.id());
        state.put("modelId", KAIMarqoModelWeights.MODEL_ID);
        state.put("registeredInKai", true);
        state.put("plannerVisible", DESCRIPTOR.plannerVisible());
        state.put("executionEnabled", false);
        state.put("certified", false);
        state.put("state", KAIMarqoAvailability.requested() ? "BLOCKED_UNCERTIFIED" : "DISABLED");
        state.put("backendPolicy", System.getProperty("kai.vision.marqo.policy", "AUTO_FAILBACK"));
        state.put("reason", "OFFICIAL_CHECKPOINT_PARITY_AND_PHYSICAL_CUDA_PENDING");
        return Map.copyOf(state);
    }
}
