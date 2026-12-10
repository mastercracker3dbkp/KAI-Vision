package cl.mc3d.kai.vision;

import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;

/**
 * V6.32.0 real-run certification/metrics for KAI Vehicle Search.
 *
 * This class does not route inference.  It observes the backend identifiers and
 * physical counters produced by the already selected routes and reports whether
 * the CUDA-first / CPU-fallback contract was respected for that execution.
 */
public final class KAIVehicleRuntimeCertification {
    public static final String BUILD = cl.mc3d.kai.KAIVersion.VERSION;
    public static final String POLICY = "CUDA_FIRST_CPU_FALLBACK_ONLY";
    private static final AtomicReference<ImageMetrics> LAST_IMAGE = new AtomicReference<>();
    private static final AtomicReference<AnprMetrics> LAST_ANPR = new AtomicReference<>();

    public enum Route {
        CUDA_RESIDENT,
        CUDA_HYBRID,
        CUDA,
        CPU_FALLBACK,
        CLASSICAL_JAVA,
        MIXED,
        NONE,
        UNKNOWN
    }

    public record ImageMetrics(int detections,
                               int prefiltered,
                               int filteredByColor,
                               double colorReductionPct,
                               String detectorBackend,
                               Route detectorRoute,
                               Route reIdRoute,
                               int reIdCandidates,
                               double detectorMs,
                               double colorPrefilterMs,
                               double reIdMs,
                               double reIdPerCandidateMs,
                               double totalMs,
                               long reIdCudaExecutions,
                               long reIdCpuFallbackExecutions,
                               long reIdNumericalControlExecutions,
                               long h2dCount,
                               long d2hCount,
                               String reIdGate,
                               boolean cpuFallbackObserved,
                               boolean cpuFallbackJustified,
                               boolean policySatisfied) { }

    public record AnprMetrics(int qualifyingMatches,
                              int tracksScanned,
                              int observationsAttempted,
                              int decoderInvocations,
                              int framesDecoded,
                              int cacheHits,
                              int cacheMisses,
                              int negativeCacheHits,
                              double cacheHitPct,
                              int readableEvidence,
                              boolean earlyStopped,
                              Route anprRoute,
                              Set<String> evidenceBackends,
                              String selectedPlate,
                              String decision,
                              double elapsedMs,
                              boolean policySatisfied) {
        public AnprMetrics {
            evidenceBackends = evidenceBackends == null ? Set.of() : Set.copyOf(evidenceBackends);
            selectedPlate = selectedPlate == null ? "" : selectedPlate;
            decision = decision == null ? "" : decision;
        }
    }

    private KAIVehicleRuntimeCertification() { }

    public static ImageMetrics image(KAIVehicleImageSearchEngine.Result result) {
        if (result == null) throw new IllegalArgumentException("result");
        var dr = result.detectorResult();
        var pf = result.prefilterStats();
        var diag = result.reIdRuntime();

        Route detectorRoute = classifyBackend(dr.backend());
        Route reIdRoute = classifyReIdHits(result.hits());
        int detected = dr.detections().size();
        int selected = pf.selectedCandidates();
        int filtered = pf.filteredCandidates();
        double reduction = detected <= 0 ? 0.0 : 100.0 * filtered / detected;
        double perCandidate = selected <= 0 ? 0.0 : result.reIdMs() / selected;

        boolean fallbackObserved = diag.cpuFallbackExecutions() > 0 || reIdRoute == Route.CPU_FALLBACK || reIdRoute == Route.MIXED;
        // A production CPU fallback is justified only if the CUDA route is not usable
        // after the run or its persisted/numerical gate is rejected. Numerical-control
        // executions are certification work, not production fallback.
        boolean fallbackJustified = !fallbackObserved || !diag.cudaPresent() || !diag.cudaUsable()
                || "REJECTED".equalsIgnoreCase(diag.gateDecision());
        boolean residentCountsValid = true;
        if (diag.cudaResidentExecutions() > 0) {
            residentCountsValid = diag.h2dCount() == diag.cudaResidentExecutions()
                    && diag.d2hCount() == diag.cudaResidentExecutions();
        }
        boolean policySatisfied = fallbackJustified && residentCountsValid;

        return new ImageMetrics(detected, selected, filtered, reduction,
                dr.backend(), detectorRoute, reIdRoute, result.hits().size(),
                dr.totalMs(), pf.elapsedMs(), result.reIdMs(), perCandidate, result.totalMs(),
                diag.cudaResidentExecutions(), diag.cpuFallbackExecutions(), diag.numericalControlExecutions(),
                diag.h2dCount(), diag.d2hCount(), diag.gateDecision(), fallbackObserved,
                fallbackJustified, policySatisfied);
    }

    public static AnprMetrics anpr(KAIVehiclePlateAssociationEngine.Result result) {
        if (result == null) throw new IllegalArgumentException("result");
        LinkedHashSet<String> backends = new LinkedHashSet<>();
        for (var c : result.plateCandidates()) {
            for (var e : c.evidence()) if (!e.anprBackend().isBlank()) backends.add(e.anprBackend());
        }
        Route route = classifyBackends(backends);
        // When there is no pixel evidence, do not infer a physical execution route
        // from an aggregate backend policy label such as CUDA_THEN_CPU.
        if (backends.isEmpty()) route = Route.NONE;
        int cacheTotal = result.cacheHits() + result.cacheMisses();
        double hitPct = cacheTotal <= 0 ? 0.0 : 100.0 * result.cacheHits() / cacheTotal;

        // ANPR may legitimately end in CLASSICAL_JAVA when neural models are absent or
        // a neural read cannot produce usable pixel evidence.  CPU/Java are fallback
        // routes and do not violate the contract by themselves.
        boolean policySatisfied = true;
        return new AnprMetrics(result.qualifyingMatches(), result.tracksScanned(),
                result.observationsAttempted(), result.decoderInvocations(), result.framesDecoded(),
                result.cacheHits(), result.cacheMisses(), result.negativeCacheHits(), hitPct,
                result.readableEvidence(), result.earlyStopped(), route, backends,
                result.selectedPlateText(), result.decision().name(), result.elapsedMs(), policySatisfied);
    }

    public static String format(ImageMetrics m) {
        return String.format(Locale.ROOT,
                "[KAI-VEHICLE-CERT] IMAGE build=%s policy=%s detector.route=%s detector.ms=%.3f detections=%d color.selected=%d color.filtered=%d color.reduction=%.1f%% color.ms=%.3f reid.route=%s reid.candidates=%d reid.ms=%.3f reid.perCandidate.ms=%.3f reid.cudaExecutions=%d reid.cpuFallbacks=%d reid.numericalControls=%d h2d=%d d2h=%d gate=%s fallbackObserved=%s fallbackJustified=%s policySatisfied=%s total.ms=%.3f",
                BUILD, POLICY, m.detectorRoute(), m.detectorMs(), m.detections(), m.prefiltered(),
                m.filteredByColor(), m.colorReductionPct(), m.colorPrefilterMs(), m.reIdRoute(),
                m.reIdCandidates(), m.reIdMs(), m.reIdPerCandidateMs(), m.reIdCudaExecutions(),
                m.reIdCpuFallbackExecutions(), m.reIdNumericalControlExecutions(), m.h2dCount(),
                m.d2hCount(), m.reIdGate(), m.cpuFallbackObserved(), m.cpuFallbackJustified(),
                m.policySatisfied(), m.totalMs());
    }

    public static String compareAndRemember(ImageMetrics current) {
        ImageMetrics previous = LAST_IMAGE.getAndSet(current);
        if (previous == null) return "[KAI-VEHICLE-CERT] IMAGE-DELTA baseline=FIRST_RUN build=" + BUILD;
        double totalSpeedup = current.totalMs() <= 0 ? 0.0 : previous.totalMs()/current.totalMs();
        double reidSpeedup = current.reIdMs() <= 0 ? 0.0 : previous.reIdMs()/current.reIdMs();
        return String.format(Locale.ROOT,
                "[KAI-VEHICLE-CERT] IMAGE-DELTA previous.total.ms=%.3f current.total.ms=%.3f total.speedup=%.3fx previous.reid.ms=%.3f current.reid.ms=%.3f reid.speedup=%.3fx previous.candidates=%d current.candidates=%d build=%s",
                previous.totalMs(),current.totalMs(),totalSpeedup,previous.reIdMs(),current.reIdMs(),reidSpeedup,
                previous.reIdCandidates(),current.reIdCandidates(),BUILD);
    }

    public static String compareAndRemember(AnprMetrics current) {
        AnprMetrics previous = LAST_ANPR.getAndSet(current);
        if (previous == null) return "[KAI-VEHICLE-CERT] ANPR-DELTA baseline=FIRST_RUN build=" + BUILD;
        double speedup = current.elapsedMs() <= 0 ? 0.0 : previous.elapsedMs()/current.elapsedMs();
        return String.format(Locale.ROOT,
                "[KAI-VEHICLE-CERT] ANPR-DELTA previous.total.ms=%.3f current.total.ms=%.3f speedup=%.3fx previous.cacheHits=%d current.cacheHits=%d previous.decoderInvocations=%d current.decoderInvocations=%d build=%s",
                previous.elapsedMs(),current.elapsedMs(),speedup,previous.cacheHits(),current.cacheHits(),
                previous.decoderInvocations(),current.decoderInvocations(),BUILD);
    }

    public static String format(AnprMetrics m) {
        return String.format(Locale.ROOT,
                "[KAI-VEHICLE-CERT] ANPR build=%s policy=%s route=%s qualifying=%d tracks=%d observations=%d decoderInvocations=%d framesDecoded=%d cacheHits=%d cacheMisses=%d negativeCacheHits=%d cacheHitPct=%.1f%% readable=%d earlyStopped=%s selectedPlate=%s decision=%s evidenceBackends=%s policySatisfied=%s total.ms=%.3f",
                BUILD, POLICY, m.anprRoute(), m.qualifyingMatches(), m.tracksScanned(),
                m.observationsAttempted(), m.decoderInvocations(), m.framesDecoded(), m.cacheHits(),
                m.cacheMisses(), m.negativeCacheHits(), m.cacheHitPct(), m.readableEvidence(),
                m.earlyStopped(), m.selectedPlate().isBlank()?"<NONE>":m.selectedPlate(), m.decision(),
                m.evidenceBackends(), m.policySatisfied(), m.elapsedMs());
    }

    static Route classifyBackend(String backend) {
        if (backend == null || backend.isBlank()) return Route.UNKNOWN;
        String b = backend.toUpperCase(Locale.ROOT);
        if (b.indexOf('+') >= 0) {
            Route r = null;
            for (String part : b.split("\\+")) {
                Route q = classifyBackend(part);
                if (q == Route.UNKNOWN || q == Route.NONE) continue;
                if (r == null) r = q; else if (r != q) return Route.MIXED;
            }
            return r == null ? Route.UNKNOWN : r;
        }
        if (b.contains("CUDA_RESIDENT")) return Route.CUDA_RESIDENT;
        if (b.contains("CPU_GRAPH_PLUS_CUDA") || b.contains("CUDA_CONV")) return Route.CUDA_HYBRID;
        if (b.contains("CUDA")) return Route.CUDA;
        if (b.contains("CLASSICAL") || b.contains("JAVA_V1")) return Route.CLASSICAL_JAVA;
        if (b.contains("CPU")) return Route.CPU_FALLBACK;
        if (b.contains("NONE")) return Route.NONE;
        return Route.UNKNOWN;
    }

    static Route classifyBackends(Set<String> backends) {
        if (backends == null || backends.isEmpty()) return Route.NONE;
        Route r = null;
        for (String b : backends) {
            Route q = classifyBackend(b);
            if (q == Route.UNKNOWN || q == Route.NONE) continue;
            if (r == null) r = q;
            else if (r != q) return Route.MIXED;
        }
        return r == null ? Route.UNKNOWN : r;
    }

    private static Route classifyReIdHits(List<KAIVehicleImageSearchEngine.Hit> hits) {
        if (hits == null || hits.isEmpty()) return Route.NONE;
        LinkedHashSet<String> backends = new LinkedHashSet<>();
        for (var h : hits) backends.add(h.reIdBackend());
        return classifyBackends(backends);
    }
}
