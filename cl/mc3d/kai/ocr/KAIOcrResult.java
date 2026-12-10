package cl.mc3d.kai.ocr;

import java.util.List;

/** General-purpose OCR result independent of PaddleOCR, LPR, RAG or documents. */
public record KAIOcrResult(
        List<KAIOcrRegion> regions,
        String backend,
        String executionRoute,
        double detectionMs,
        double orientationMs,
        double recognitionMs,
        double totalMs,
        double detectorPreprocessMs,
        double detectorInferenceMs,
        double detectorPostprocessMs,
        double recognizerPreprocessMs,
        double recognizerInferenceMs,
        double recognizerDecodeMs,
        int modelLoads,
        long runtimeRun) {

    public KAIOcrResult {
        regions = regions == null ? List.of() : List.copyOf(regions);
        backend = backend == null ? "" : backend;
        executionRoute = executionRoute == null ? "" : executionRoute;
        if (modelLoads < 0) modelLoads = 0;
        if (runtimeRun < 0) runtimeRun = 0;
    }

    /** Backward-compatible constructor used by non-Paddle OCR plugins/self-tests. */
    public KAIOcrResult(List<KAIOcrRegion> regions, String backend, String executionRoute,
                        double detectionMs, double orientationMs, double recognitionMs, double totalMs) {
        this(regions, backend, executionRoute, detectionMs, orientationMs, recognitionMs, totalMs,
                0, 0, 0, 0, 0, 0, 0, 0);
    }

    public String plainText() {
        StringBuilder out = new StringBuilder();
        for (KAIOcrRegion region : regions) {
            if (region.text().isBlank()) continue;
            if (!out.isEmpty()) out.append(System.lineSeparator());
            out.append(region.text());
        }
        return out.toString();
    }
}
