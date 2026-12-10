package cl.mc3d.kai.vision.learning;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Iteration 18/18. Read-only, fail-closed evidence inventory for the general
 * YOLOX/Marqo learning program. A validated evidence file is NOT proof that its
 * contents represent a correct result: every complete package still requires
 * independent field review. This class never trains, promotes, loads, overwrites,
 * or deploys production YOLOX weights.
 */
public final class KAIVisualLearningYoloXProductionReadiness {
    private KAIVisualLearningYoloXProductionReadiness() {}
    private static final long MAX_EVIDENCE_BYTES = 16L * 1024 * 1024;

    public enum Requirement {
        JAVA25_NETBEANS_CLEAN_BUILD,
        REAL_YOLOX_S_ONNX_INFERENCE,
        REAL_MARQO_VISUAL_EMBEDDING_QUERY,
        FULL_DETECTOR_TRAINED_ONNX,
        UNSEEN_PHOTO_PER_CLASS_EVALUATION,
        REAL_VIDEO_MULTI_OBJECT_EVALUATION,
        HISTORICAL_VEHICLE_RETENTION,
        VISION_CPU_CUDA_PARITY,
        PRODUCTION_DETECTOR_ROLLBACK,
        KAI_AGENT_END_TO_END_INTEGRATION
    }

    public enum Status { BLOCKED_FOR_PRODUCTION, EVIDENCE_READY_FOR_INDEPENDENT_REVIEW }

    /** The file must be a real, bounded, non-symlink regular file, with its hash
     * fixed before evaluation. sampleCount=0 is never acceptable evidence.
     * Declared sample counts are NOT independently measured by this API. */
    public record Evidence(Requirement requirement, Path file, String sha256,
                           long sampleCount, String description) {
        public Evidence {
            Objects.requireNonNull(requirement);
            Objects.requireNonNull(file);
            if (sha256 == null || !sha256.matches("[a-f0-9]{64}"))
                throw new IllegalArgumentException("Invalid evidence SHA-256");
            if (sampleCount <= 0 || sampleCount > 1_000_000_000L)
                throw new IllegalArgumentException("Invalid evidence sample count");
            if (description == null || description.isBlank() || description.length() > 240)
                throw new IllegalArgumentException("Missing evidence description");
        }
    }

    public record Assessment(Status status, int checkedEvidenceFiles,
                             List<Requirement> missing, List<Requirement> invalid,
                             List<String> warnings) {
        public Assessment {
            missing = List.copyOf(missing);
            invalid = List.copyOf(invalid);
            warnings = List.copyOf(warnings);
        }
        public boolean mayPromoteProduction() { return false; }
        public boolean readyForIndependentReview() {
            return status == Status.EVIDENCE_READY_FOR_INDEPENDENT_REVIEW;
        }
    }

    /** No supplied artifacts means BLOCKED, even if laboratory self-tests pass. */
    public static Assessment baseline() { return evaluate(List.of()); }

    /** Purely reads evidence, never writes to any model, reference registry,
     * catalog, camera or source directory. A complete result is not certification. */
    public static Assessment evaluate(Collection<Evidence> supplied) {
        Objects.requireNonNull(supplied);
        Map<Requirement, Evidence> byRequirement = new EnumMap<>(Requirement.class);
        Set<String> digests = new HashSet<>();
        for (Evidence proof : supplied) {
            Objects.requireNonNull(proof);
            if (byRequirement.putIfAbsent(proof.requirement(), proof) != null)
                throw new IllegalArgumentException("Duplicate evidence gate: " + proof.requirement());
            if (!digests.add(proof.sha256()))
                throw new IllegalArgumentException("Reused evidence digest across unrelated gates");
        }
        List<Requirement> missing = new ArrayList<>();
        List<Requirement> invalid = new ArrayList<>();
        List<String> warnings = new ArrayList<>();
        int verifiedFiles = 0;
        for (Requirement gate : Requirement.values()) {
            Evidence proof = byRequirement.get(gate);
            if (proof == null) { missing.add(gate); continue; }
            try {
                if (verifyEvidence(proof)) ++verifiedFiles;
                else invalid.add(gate);
            } catch (IOException | SecurityException ex) {
                invalid.add(gate);
            }
        }
        if (!missing.isEmpty() || !invalid.isEmpty()) {
            warnings.add("REFERENCE_HEAD_ONLY: laboratorio != pesos productivos YOLOX-S");
            warnings.add("No sustituir ni publicar ONNX de producción");
        } else {
            warnings.add("Evidencias íntegras: pendientes revisión independiente de métricas y datos reales");
            warnings.add("Esta clase NUNCA certifica ni promociona producción automáticamente");
        }
        Status status = missing.isEmpty() && invalid.isEmpty()
                ? Status.EVIDENCE_READY_FOR_INDEPENDENT_REVIEW : Status.BLOCKED_FOR_PRODUCTION;
        return new Assessment(status, verifiedFiles, missing, invalid, warnings);
    }

    private static boolean verifyEvidence(Evidence proof) throws IOException {
        Path p = proof.file().toAbsolutePath().normalize();
        for (Path part = p; part != null; part = part.getParent())
            if (Files.isSymbolicLink(part)) return false;
        if (!Files.isRegularFile(p, LinkOption.NOFOLLOW_LINKS)) return false;
        long size = Files.size(p);
        if (size < 1 || size > MAX_EVIDENCE_BYTES) return false;
        MessageDigest md;
        try { md = MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException ex) { throw new IllegalStateException(ex); }
        try (InputStream in = Files.newInputStream(p)) {
            byte[] chunk = new byte[8192];
            long total = 0;
            for (int n; (n = in.read(chunk)) != -1;) {
                total += n;
                if (total > MAX_EVIDENCE_BYTES) return false;
                md.update(chunk, 0, n);
            }
            if (total != size) return false;
        }
        return HexFormat.of().formatHex(md.digest()).equals(proof.sha256());
    }
}
