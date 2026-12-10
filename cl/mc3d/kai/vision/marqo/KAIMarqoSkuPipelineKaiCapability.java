package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.capability.KAICapability;
import cl.mc3d.kai.capability.KAICapabilityRegistry;

/** KAI-owned server pipeline descriptor; never register this in CSF. */
public final class KAIMarqoSkuPipelineKaiCapability {
    public static final String ID = "vision.product-sku-pipeline-marqo-b";
    private KAIMarqoSkuPipelineKaiCapability() {}
    /** KAI-Engine standard registry is the single source of descriptor truth. */
    public static KAICapability descriptor() { return KAICapabilityRegistry.standard().require(ID); }
    public static boolean plannerEnabled() { return descriptor().plannerVisible(); }
}
