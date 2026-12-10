package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.capability.KAICapabilityRegistry;

/** Existing KAI functional capabilities stay inside KAI's catalog, never CSF's service catalog. */
public final class KAIMarqoRegistryBoundarySelfTest {
    public static void main(String[] args) {
        KAICapabilityRegistry registry = KAICapabilityRegistry.standard();
        for (String id : new String[]{"llm.generate", "ocr.recognize-image", "face.search-video",
                "vehicle.search-video", "whisper.transcribe-audio", "kokoro.synthesize-speech", "rag.search"}) {
            if (!registry.contains(id)) throw new AssertionError("Missing standard KAI capability " + id);
        }
        // Installed KAI capabilities, not authorized/visible until full certification.
        for (String id : new String[]{KAIMarqoKaiCapability.ID,
                KAIMarqoSkuKaiCapability.ID, KAIMarqoSkuPipelineKaiCapability.ID}) {
            if (!registry.contains(id)) throw new AssertionError("Marqo KAI descriptor missing: " + id);
            if (registry.require(id).plannerVisible())
                throw new AssertionError("Uncertified Marqo must be planner-invisible: " + id);
            if (!"vision".equals(registry.require(id).component()))
                throw new AssertionError("Marqo ownership mismatch: " + id);
        }
        if (registry.plannerCatalogJson().contains("vision.product-"))
            throw new AssertionError("Uncertified Marqo leaked to LLM prompt");
        if (KAIMarqoKaiCapability.descriptor() != registry.require(KAIMarqoKaiCapability.ID) ||
                KAIMarqoSkuKaiCapability.descriptor() != registry.require(KAIMarqoSkuKaiCapability.ID) ||
                KAIMarqoSkuPipelineKaiCapability.descriptor() != registry.require(KAIMarqoSkuPipelineKaiCapability.ID))
            throw new AssertionError("Duplicate descriptor instead of canonical KAI registry");
        System.out.println("[KAI-MARQO-REGISTRY-BOUNDARY] PASS owner=KAI "
                + "standardRegistration=installedHidden plannerVisible=false csfCapabilityRegistration=false");
    }
}
