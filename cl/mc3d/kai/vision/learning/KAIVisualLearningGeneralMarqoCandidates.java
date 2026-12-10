package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.marqo.KAIMarqoAvailability;
import cl.mc3d.kai.vision.marqo.KAIMarqoExecutionRouter;
import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Iteration 5: bounded, read-only general-object proposal -> Marqo retrieval.
 *
 * This is NOT a classifier, a trained YOLOX head, a new detector class or a
 * certified brand/model decision. Catalog matches are similarity hypotheses.
 * The production factory honours the Marqo readiness gate; deterministic
 * fixture injection is package-private and strictly for QA.
 * No writes to catalog, learning repository, model weights, KAI or CSF.
 */
public final class KAIVisualLearningGeneralMarqoCandidates {
    @FunctionalInterface interface EmbeddingPort {
        Encoded encode(BufferedImage cropped) throws Exception;
    }
    record Encoded(float[] vector, String route) {
        Encoded {
            Objects.requireNonNull(vector, "vector");
            vector = vector.clone();
            route = Objects.requireNonNull(route, "route");
        }
        @Override public float[] vector() { return vector.clone(); }
    }

    public enum State { MATCH_CANDIDATE, AMBIGUOUS, UNKNOWN, SKIPPED_TOO_SMALL, ERROR }

    public record Policy(int minimumSidePixels, int maxRegions, long maxCropPixels,
                         double contextFraction, int topK, double minimumCosine,
                         double minimumMargin) {
        public Policy {
            if (minimumSidePixels < 2 || minimumSidePixels > 1024 ||
                maxRegions < 1 || maxRegions > 128 || maxCropPixels < 64 ||
                maxCropPixels > 16_000_000L || !Double.isFinite(contextFraction) ||
                contextFraction < 0 || contextFraction > .3 || topK < 2 || topK > 30 ||
                !Double.isFinite(minimumCosine) || minimumCosine < -1 || minimumCosine > 1 ||
                !Double.isFinite(minimumMargin) || minimumMargin < 0 || minimumMargin > 2)
                throw new IllegalArgumentException("GENERAL_MARQO_INVALID_POLICY");
        }
        public static Policy defaults() {
            return new Policy(16, 32, 2_000_000, .04, 5, .80, .05);
        }
    }

    /** All original YOLOX geometry and classification are retained verbatim. */
    public record Suggestion(KAIVisualLearningGeneralRegionFusion.Region region, State state,
                             List<KAIMarqoSkuCatalog.Candidate> candidates,
                             long catalogVersion, String encodingRoute, String failureCode,
                             int cropX, int cropY, int cropWidth, int cropHeight) {
        public Suggestion {
            Objects.requireNonNull(region, "region");
            Objects.requireNonNull(state, "state");
            candidates = List.copyOf(candidates);
            Objects.requireNonNull(encodingRoute, "encodingRoute");
            Objects.requireNonNull(failureCode, "failureCode");
        }
        /** Not even the top-ranked candidate is a verified visual identification. */
        public boolean certifiedIdentity() { return false; }
        public String confirmedSku() { return ""; }
    }
    public record Batch(List<Suggestion> suggestions, long catalogVersion,
                        String checkpointSha256, boolean finalIdentityDecision,
                        boolean annotationsCreated, boolean weightsUpdated) {
        public Batch { suggestions = List.copyOf(suggestions); }
    }

    private static final long MAX_FRAME_PIXELS = 32_000_000L;
    private final KAIMarqoSkuCatalog catalog;
    private final Policy policy;
    private final EmbeddingPort encoder;
    private final boolean fixtureOnly;

    private KAIVisualLearningGeneralMarqoCandidates(KAIMarqoSkuCatalog catalog,
            Policy policy, EmbeddingPort encoder, boolean fixtureOnly) {
        this.catalog = Objects.requireNonNull(catalog, "catalog");
        this.policy = Objects.requireNonNull(policy, "policy");
        this.encoder = Objects.requireNonNull(encoder, "encoder");
        this.fixtureOnly = fixtureOnly;
    }

    /**
     * Production-bound adapter. Caller must pin the exact Marqo checkpoint used
     * by the execution router; no unverified embedding space can be mixed in.
     * The availability gate is checked again at every invocation.
     */
    public static KAIVisualLearningGeneralMarqoCandidates fromKAI(
            KAIMarqoExecutionRouter router, KAIMarqoSkuCatalog catalog,
            String expectedCheckpointSha256, Policy policy) {
        Objects.requireNonNull(router, "router");
        Objects.requireNonNull(catalog, "catalog");
        if (!catalog.checkpointSha256().equals(expectedCheckpointSha256))
            throw new IllegalArgumentException("GENERAL_MARQO_CHECKPOINT_MISMATCH");
        return new KAIVisualLearningGeneralMarqoCandidates(catalog, policy, crop -> {
            var encoded = router.encode(crop);
            return new Encoded(encoded.embedding(), encoded.route().name());
        }, false);
    }

    /** QA fixture only: not an alternative production initialization path. */
    KAIVisualLearningGeneralMarqoCandidates(KAIMarqoSkuCatalog catalog,
            Policy policy, EmbeddingPort encoder) {
        this(catalog, policy, encoder, true);
    }

    /**
     * Match candidate crops against Marqo using a bounded number of requests.
     * The source frame is NEVER mutated and no catalog or dataset is written.
     * Known YOLOX detections retain their original class/confidence and can
     * also receive independent, non-authoritative SKU hypotheses.
     */
    public Batch analyze(BufferedImage frame,
            List<KAIVisualLearningGeneralRegionFusion.Region> regions) throws IOException {
        Objects.requireNonNull(frame, "frame");
        Objects.requireNonNull(regions, "regions");
        if (!fixtureOnly) KAIMarqoAvailability.requireAvailable();
        int w = frame.getWidth(), h = frame.getHeight();
        if (w < 1 || h < 1 || (long) w * h > MAX_FRAME_PIXELS)
            throw new IllegalArgumentException("GENERAL_MARQO_IMAGE_LIMIT");
        if (regions.size() > policy.maxRegions())
            throw new IllegalArgumentException("GENERAL_MARQO_REGION_LIMIT");
        long pinnedVersion = catalog.version();
        var output = new ArrayList<Suggestion>();
        for (var region : regions) {
            Objects.requireNonNull(region, "region");
            if ((long)region.x() + region.width() > w ||
                    (long)region.y() + region.height() > h)
                throw new IllegalArgumentException("GENERAL_MARQO_OUTSIDE_IMAGE");
            if (region.width() < policy.minimumSidePixels() ||
                    region.height() < policy.minimumSidePixels()) {
                output.add(new Suggestion(region, State.SKIPPED_TOO_SMALL, List.of(),
                        pinnedVersion, "NONE", "REGION_TOO_SMALL", 0, 0, 0, 0));
                continue;
            }
            // Add little context, clipped to the frame. No inference on full frame.
            int padX = (int)Math.ceil(region.width() * policy.contextFraction());
            int padY = (int)Math.ceil(region.height() * policy.contextFraction());
            int x = Math.max(0, region.x() - padX);
            int y = Math.max(0, region.y() - padY);
            int right = (int)Math.min(w, (long)region.x() + region.width() + padX);
            int bottom = (int)Math.min(h, (long)region.y() + region.height() + padY);
            int cw = right - x, ch = bottom - y;
            if ((long)cw * ch > policy.maxCropPixels()) {
                output.add(new Suggestion(region, State.ERROR, List.of(), pinnedVersion,
                        "NONE", "CROP_PIXEL_LIMIT", x, y, cw, ch));
                continue;
            }
            BufferedImage crop = new BufferedImage(cw, ch, BufferedImage.TYPE_INT_RGB);
            Graphics2D graphics = crop.createGraphics();
            try { graphics.drawImage(frame, 0, 0, cw, ch, x, y, right, bottom, null); }
            finally { graphics.dispose(); }
            Suggestion result;
            try {
                Encoded encoded = Objects.requireNonNull(encoder.encode(crop), "embedding");
                var lookup = catalog.search(encoded.vector(), policy.topK(),
                        policy.minimumCosine(), policy.minimumMargin());
                if (lookup.catalogVersion() != pinnedVersion)
                    throw new IOException("GENERAL_MARQO_CATALOG_CHANGED");
                State status = switch (lookup.status()) {
                    case MATCH_CANDIDATE -> State.MATCH_CANDIDATE;
                    case AMBIGUOUS -> State.AMBIGUOUS;
                    case UNKNOWN -> State.UNKNOWN;
                };
                result = new Suggestion(region, status, lookup.candidates(), pinnedVersion,
                        encoded.route(), "", x, y, cw, ch);
            } catch (Exception ex) {
                result = new Suggestion(region, State.ERROR, List.of(), pinnedVersion,
                        "UNAVAILABLE", "ENCODING_OR_SEARCH_FAILED", x, y, cw, ch);
            }
            output.add(result);
            // Do not return a mixed-catalog result if the index was updated.
            if (catalog.version() != pinnedVersion)
                throw new IOException("GENERAL_MARQO_CATALOG_CHANGED");
        }
        if (catalog.version() != pinnedVersion)
            throw new IOException("GENERAL_MARQO_CATALOG_CHANGED");
        return new Batch(output, pinnedVersion, catalog.checkpointSha256(), false, false, false);
    }
}
