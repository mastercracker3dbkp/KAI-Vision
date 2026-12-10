package cl.mc3d.kai.ocr;

import java.awt.image.BufferedImage;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * General KAI OCR dispatcher. Consumers depend on this abstraction rather than
 * on PaddleOCR directly, so Document/RAG/Screen/Vehicle can share one OCR core.
 */
public final class KAIOcrEngine {
    private final Map<String, KAIOcrBackend> backends = new LinkedHashMap<>();
    private String selectedBackend;

    public KAIOcrEngine register(KAIOcrBackend backend) {
        Objects.requireNonNull(backend, "backend");
        backends.put(backend.id(), backend);
        if (selectedBackend == null) selectedBackend = backend.id();
        return this;
    }

    public KAIOcrEngine select(String backendId) {
        if (!backends.containsKey(backendId))
            throw new IllegalArgumentException("OCR backend is not registered: " + backendId);
        selectedBackend = backendId;
        return this;
    }

    public String selectedBackend() {
        return selectedBackend;
    }

    public KAIOcrBackend.Status status() {
        return selected().status();
    }

    public KAIOcrResult recognize(BufferedImage image, KAIOcrProfile profile) {
        return selected().recognize(image, profile == null ? KAIOcrProfile.GENERAL : profile);
    }

    private KAIOcrBackend selected() {
        if (selectedBackend == null) throw new IllegalStateException("No OCR backend registered");
        KAIOcrBackend backend = backends.get(selectedBackend);
        if (backend == null) throw new IllegalStateException("Selected OCR backend disappeared: " + selectedBackend);
        return backend;
    }
}
