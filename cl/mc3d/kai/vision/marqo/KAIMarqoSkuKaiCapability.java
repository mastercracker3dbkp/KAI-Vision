package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.capability.KAICapability;
import cl.mc3d.kai.capability.KAIDataKind;
import java.util.List;
import java.util.Set;

/** KAI-owned provisional descriptor; never register it as a Falcon CSF capability. */
public final class KAIMarqoSkuKaiCapability {
    public static final String ID = "vision.product-sku-retrieval-marqo-b";
    private static final KAICapability DESCRIPTION =
        cl.mc3d.kai.capability.KAICapabilityRegistry.standard().require(ID);
    private KAIMarqoSkuKaiCapability() {}
    public static KAICapability descriptor() {return DESCRIPTION;}
    /** Registered in KAI-Engine, but deliberately hidden and not execution-certified. */
    public static boolean plannerEnabled() {return false;}
    public static boolean imageInferenceEnabled() {return false;}
}
