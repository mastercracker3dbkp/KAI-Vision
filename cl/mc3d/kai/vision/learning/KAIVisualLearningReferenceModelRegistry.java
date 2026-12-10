package cl.mc3d.kai.vision.learning;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Iteration 16/18: isolated, content-addressed, reference-only model registry.
 * Registers ONLY accepted class-wise retention results from iteration 15.
 * A candidate may be activated for laboratory REFERENCE evaluation using an
 * explicit compare-and-swap promotion and rolled back to its previous ID.
 *
 * The binary is a Java-head parameter snapshot, NOT an ONNX model and NOT an
 * optimizer checkpoint; it is intentionally never wired into production YOLOX
 * or the LLM CUDA/CPU runtime. All operations fail closed on corrupt artifacts.
 */
public final class KAIVisualLearningReferenceModelRegistry {
    public static final String FORMAT = "KAI-YOLOX-MARQO-REFERENCE-REGISTRY-1";
    private static final String STATE = "active-reference.tsv";
    private static final String MANIFEST = "reference.tsv";
    private static final String WEIGHTS = "reference-parameters.bin";
    private static final String AUDIT = "retention-audit.tsv";
    private static final String DIGEST = "record.sha256";
    private static final int MAX_WEIGHTS_BYTES = 16_000_000;
    private static final String NONE = "-";
    private final Path root;
    private final Path objects;

    public record Entry(String id, KAIVisualLearningYoloXIncrementalRetention.Binding binding,
                        int features, int classes, int parameterCount) {
        public Entry {
            id = checkedId(id);
            Objects.requireNonNull(binding);
            if (features < 1 || classes < 1 || parameterCount < 1)
                throw new IllegalArgumentException("Invalid reference head dimensions");
        }
    }

    /** Active is a laboratory reference pointer, never a production detector. */
    public record Snapshot(String current, String previous) {
        public Snapshot {
            checkedOptionalId(current);
            checkedOptionalId(previous);
        }
        public Optional<String> referenceId() { return NONE.equals(current) ? Optional.empty() : Optional.of(current); }
    }

    @FunctionalInterface private interface IoOperation<T> { T execute() throws IOException; }

    public KAIVisualLearningReferenceModelRegistry(Path directory) throws IOException {
        Objects.requireNonNull(directory);
        root = directory.toAbsolutePath().normalize();
        // Do not follow symlinked parents, even if the final path is a directory.
        for (Path part = root; part != null; part = part.getParent())
            if (Files.isSymbolicLink(part)) throw new IOException("Symlinked reference registry path");
        Files.createDirectories(root);
        requireDirectory(root);
        objects = root.resolve("reference-objects");
        Files.createDirectories(objects);
        requireDirectory(objects);
        Path lock = root.resolve("registry.lock");
        if (Files.exists(lock, LinkOption.NOFOLLOW_LINKS) && Files.isSymbolicLink(lock))
            throw new IOException("Unsafe registry lock");
    }

    /**
     * Persist verified parameters and their exact iteration-15 retention audit.
     * This only accepts ACCEPTED_REFERENCE with every protected and new class
     * explicitly passing the gate. No arbitrary ONNX bytes can enter this API.
     */
    public Entry register(KAIVisualLearningYoloXIncrementalRetention.Outcome outcome) throws IOException {
        Objects.requireNonNull(outcome);
        if (!outcome.mayUseReferenceCandidate() || outcome.optimizationSteps() <= 0 ||
            outcome.byClass().size() < 2 ||
            outcome.byClass().stream().noneMatch(c -> c.protectedCategory()) ||
            outcome.byClass().stream().noneMatch(c -> !c.protectedCategory()) ||
            outcome.byClass().stream().anyMatch(c -> !c.passed() || c.heldOutPositiveBoxes() <= 0 ||
                !Double.isFinite(c.before()) || !Double.isFinite(c.after())) ||
            !Double.isFinite(outcome.negativeLossBefore()) || !Double.isFinite(outcome.negativeLossAfter()))
            throw new IllegalArgumentException("No accepted class-wise reference retention evidence");
        var binding = outcome.binding();
        if (binding.intermediateName().indexOf('\n') >= 0 || binding.intermediateName().indexOf('\t') >= 0 ||
            binding.intermediateName().indexOf('\r') >= 0)
            throw new IllegalArgumentException("Unsafe intermediate tensor name");
        var weights = outcome.selectedReferenceParameters();
        // The retention audit must cover every channel exactly once.
        if (outcome.byClass().size() != weights.classes() ||
            outcome.byClass().stream().map(c -> c.channel()).distinct().count() != weights.classes() ||
            outcome.byClass().stream().anyMatch(c -> c.channel() < 0 || c.channel() >= weights.classes()))
            throw new IllegalArgumentException("Incomplete or duplicated per-class retention evidence");
        String id = hashParameters(weights);
        if (!id.equals(outcome.trainedCandidateSha256()))
            throw new IllegalArgumentException("Accepted candidate and selected parameter SHA differ");
        byte[] raw = encode(weights);
        if (raw.length > MAX_WEIGHTS_BYTES) throw new IllegalArgumentException("Reference artifact exceeds limit");
        String audit = outcome.auditTsv();
        if (audit.length() > 65_536) throw new IllegalArgumentException("Reference audit exceeds limit");
        String manifest = FORMAT + "\nTYPE\tJAVA_REFERENCE_PARAMETERS_ONLY\n" +
            "ID\t" + id + "\nWEIGHTS\t" + sha(raw) + "\nAUDIT\t" + sha(audit.getBytes(StandardCharsets.UTF_8)) +
            "\nDATASET\t" + binding.datasetSha256() + "\nCLASS_MAP\t" + binding.classMapSha256() +
            "\nFROZEN_GRAPH\t" + binding.frozenGraphSha256() + "\nTAP\t" + binding.intermediateName() +
            "\nFEATURES\t" + weights.features() + "\nCLASSES\t" + weights.classes() +
            "\nOPTIMIZER\tNOT_INCLUDED\nPRODUCTION_ONNX\tFORBIDDEN\n";
        byte[] content = manifest.getBytes(StandardCharsets.UTF_8);
        return locked(() -> {
            Path dest = objects.resolve(id);
            if (Files.exists(dest, LinkOption.NOFOLLOW_LINKS)) {
                Entry entry = inspect(id);
                if (!Files.readString(dest.resolve(MANIFEST), StandardCharsets.UTF_8).equals(manifest))
                    throw new IOException("Existing reference ID has a different binding");
                return entry;
            }
            Path staged = Files.createTempDirectory(objects, ".reference-stage-");
            try {
                Files.write(staged.resolve(WEIGHTS), raw, StandardOpenOption.CREATE_NEW);
                Files.writeString(staged.resolve(AUDIT), audit, StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW);
                Files.write(staged.resolve(MANIFEST), content, StandardOpenOption.CREATE_NEW);
                Files.writeString(staged.resolve(DIGEST), sha(content) + "\n", StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE_NEW);
                try { Files.move(staged, dest, StandardCopyOption.ATOMIC_MOVE); }
                catch (AtomicMoveNotSupportedException ex) { throw new IOException("Atomic reference creation is required", ex); }
            } finally { cleanupStage(staged); }
            return inspect(id);
        });
    }

    /** Validate all stored bytes, metadata and the real parameter digest on EVERY read. */
    public Entry inspect(String candidateId) throws IOException {
        String id = checkedId(candidateId);
        requireDirectory(root);
        requireDirectory(objects);
        Path dir = objects.resolve(id);
        requireDirectory(dir);
        Path manifestPath = regular(dir.resolve(MANIFEST), 4096);
        Path weightsPath = regular(dir.resolve(WEIGHTS), MAX_WEIGHTS_BYTES);
        Path auditPath = regular(dir.resolve(AUDIT), 65_536);
        Path digestPath = regular(dir.resolve(DIGEST), 128);
        byte[] manifestRaw = Files.readAllBytes(manifestPath);
        if (!Files.readString(digestPath, StandardCharsets.UTF_8).equals(sha(manifestRaw) + "\n"))
            throw new IOException("Reference manifest digest mismatch");
        String m = new String(manifestRaw, StandardCharsets.UTF_8);
        String[] lines = m.split("\n", -1);
        if (lines.length != 14 || !lines[13].isEmpty() || !lines[0].equals(FORMAT) ||
            !lines[1].equals("TYPE\tJAVA_REFERENCE_PARAMETERS_ONLY") ||
            !lines[2].equals("ID\t" + id) ||
            !lines[3].startsWith("WEIGHTS\t") ||
            !lines[4].startsWith("AUDIT\t") ||
            !lines[5].startsWith("DATASET\t") ||
            !lines[6].startsWith("CLASS_MAP\t") ||
            !lines[7].startsWith("FROZEN_GRAPH\t") ||
            !lines[8].startsWith("TAP\t") ||
            !lines[9].startsWith("FEATURES\t") ||
            !lines[10].startsWith("CLASSES\t") ||
            !lines[11].equals("OPTIMIZER\tNOT_INCLUDED") ||
            !lines[12].equals("PRODUCTION_ONNX\tFORBIDDEN"))
            throw new IOException("Invalid reference metadata format");
        byte[] raw = Files.readAllBytes(weightsPath);
        String audit = Files.readString(auditPath, StandardCharsets.UTF_8);
        if (!lines[3].equals("WEIGHTS\t" + sha(raw)) ||
            !lines[4].equals("AUDIT\t" + sha(audit.getBytes(StandardCharsets.UTF_8))) ||
            !audit.startsWith(KAIVisualLearningYoloXIncrementalRetention.FORMAT + "\nVERDICT\tACCEPTED_REFERENCE\n"))
            throw new IOException("Reference weights or retention audit corrupted");
        try {
            var binding = new KAIVisualLearningYoloXIncrementalRetention.Binding(
                lines[5].substring(8), lines[6].substring(10), lines[7].substring(13), lines[8].substring(4));
            var params = decode(raw);
            if (!id.equals(hashParameters(params)) ||
                !lines[9].equals("FEATURES\t" + params.features()) ||
                !lines[10].equals("CLASSES\t" + params.classes()) ||
                !audit.contains("\nDATASET\t" + binding.datasetSha256() + "\n") ||
                !audit.contains("\nCLASSES\t" + binding.classMapSha256() + "\n") ||
                !audit.contains("\nFROZEN_GRAPH\t" + binding.frozenGraphSha256() + "\n") ||
                !audit.contains("\nTAP\t" + binding.intermediateName() + "\n") ||
                !audit.contains("\nEXPERIMENTAL_CANDIDATE\t" + id + "\n"))
                throw new IOException("Reference parameters and provenance disagree");
            return new Entry(id, binding, params.features(), params.classes(), params.parameterCount());
        } catch (IllegalArgumentException ex) { throw new IOException("Invalid model metadata", ex); }
    }

    public Snapshot state() throws IOException { return readState(); }
    public Optional<Entry> currentReference() throws IOException {
        Snapshot current = readState();
        if (current.referenceId().isEmpty()) return Optional.empty();
        return Optional.of(inspect(current.current()));
    }

    /** Explicit promotion with expected-pointer CAS; only within reference registry. */
    public Snapshot promote(String id, String expectedCurrent) throws IOException {
        String candidate = checkedId(id);
        checkedOptionalId(expectedCurrent);
        return locked(() -> {
            Snapshot prior = readState();
            if (!prior.current().equals(expectedCurrent))
                throw new IOException("Concurrent reference selection changed; refusing promotion");
            inspect(candidate);
            if (candidate.equals(prior.current())) return prior;
            Snapshot next = new Snapshot(candidate, prior.current());
            writeState(next);
            return next;
        });
    }

    /** One-step rollback; will not roll back to an unregistered or corrupt ID. */
    public Snapshot rollback(String expectedCurrent) throws IOException {
        checkedOptionalId(expectedCurrent);
        return locked(() -> {
            Snapshot prior = readState();
            if (NONE.equals(prior.current()) || !prior.current().equals(expectedCurrent))
                throw new IOException("Rollback expected pointer mismatch");
            if (!NONE.equals(prior.previous())) inspect(prior.previous());
            Snapshot next = new Snapshot(prior.previous(), prior.current());
            writeState(next);
            return next;
        });
    }

    private Snapshot readState() throws IOException {
        requireDirectory(root);
        Path p = root.resolve(STATE);
        if (!Files.exists(p, LinkOption.NOFOLLOW_LINKS)) return new Snapshot(NONE, NONE);
        String value = Files.readString(regular(p, 512), StandardCharsets.UTF_8);
        String[] a = value.split("\n", -1);
        if (a.length != 5 || !a[0].equals(FORMAT) || !a[1].startsWith("CURRENT\t") ||
            !a[2].startsWith("PREVIOUS\t") || !a[3].startsWith("SHA256\t") || !a[4].isEmpty())
            throw new IOException("Malformed reference pointer");
        String body = a[0] + "\n" + a[1] + "\n" + a[2] + "\n";
        if (!a[3].equals("SHA256\t" + sha(body.getBytes(StandardCharsets.UTF_8))))
            throw new IOException("Reference pointer digest mismatch");
        try { return new Snapshot(a[1].substring(8), a[2].substring(9)); }
        catch (IllegalArgumentException e) { throw new IOException("Bad reference pointer", e); }
    }

    private void writeState(Snapshot state) throws IOException {
        String body = FORMAT + "\nCURRENT\t" + state.current() + "\nPREVIOUS\t" + state.previous() + "\n";
        String payload = body + "SHA256\t" + sha(body.getBytes(StandardCharsets.UTF_8)) + "\n";
        Path stage = Files.createTempFile(root, ".reference-pointer-", ".tmp");
        try {
            Files.writeString(stage, payload, StandardCharsets.UTF_8);
            try { Files.move(stage, root.resolve(STATE), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING); }
            catch (AtomicMoveNotSupportedException ex) { throw new IOException("Atomic reference pointer required", ex); }
        } finally { Files.deleteIfExists(stage); }
    }

    private <T> T locked(IoOperation<T> action) throws IOException {
        requireDirectory(root);
        Path lockFile = root.resolve("registry.lock");
        if (Files.isSymbolicLink(lockFile)) throw new IOException("Unsafe registry lock");
        try (FileChannel channel = FileChannel.open(lockFile, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                                                  LinkOption.NOFOLLOW_LINKS);
             FileLock lock = channel.lock()) {
            return action.execute();
        }
    }

    private static byte[] encode(KAIYoloXHeadTrainingCore.Parameters p) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (DataOutputStream out = new DataOutputStream(bytes)) {
            out.writeInt(0x4b414952); // KAIR
            out.writeInt(1);
            out.writeInt(p.features()); out.writeInt(p.classes());
            for (double value : p.copyValues()) out.writeDouble(value);
        }
        return bytes.toByteArray();
    }
    private static KAIYoloXHeadTrainingCore.Parameters decode(byte[] raw) throws IOException {
        try (DataInputStream in = new DataInputStream(new ByteArrayInputStream(raw))) {
            if (raw.length < 40 || in.readInt() != 0x4b414952 || in.readInt() != 1)
                throw new IOException("Wrong reference binary format");
            int features = in.readInt(), classes = in.readInt();
            long count = (long)(features + 1) * (classes + 5);
            if (features < 1 || features > 4096 || classes < 1 || classes > 4096 ||
                count > 2_000_000 || raw.length != 16 + count * 8)
                throw new IOException("Invalid reference matrix dimension");
            double[] values = new double[(int)count];
            for (int i = 0; i < values.length; i++) values[i] = in.readDouble();
            try { return new KAIYoloXHeadTrainingCore.Parameters(features, classes, 0L).withValues(values); }
            catch (IllegalArgumentException ex) { throw new IOException("Invalid reference values", ex); }
        }
    }
    private static String hashParameters(KAIYoloXHeadTrainingCore.Parameters params) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            ByteBuffer data = ByteBuffer.allocate(Long.BYTES);
            for (double weight : params.copyValues()) {
                data.clear(); data.putLong(Double.doubleToLongBits(weight)); digest.update(data.array());
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
    }
    private static String sha(byte[] data) {
        try { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(data)); }
        catch (NoSuchAlgorithmException ex) { throw new IllegalStateException(ex); }
    }
    private static String checkedId(String value) {
        if (value == null || !value.matches("[0-9a-f]{64}"))
            throw new IllegalArgumentException("Invalid reference model ID");
        return value;
    }
    private static void checkedOptionalId(String value) {
        if (!NONE.equals(value)) checkedId(value);
    }
    private static void requireDirectory(Path directory) throws IOException {
        if (!Files.isDirectory(directory, LinkOption.NOFOLLOW_LINKS) || Files.isSymbolicLink(directory))
            throw new IOException("Unsafe reference registry directory: " + directory);
    }
    private static Path regular(Path file, long max) throws IOException {
        if (!Files.isRegularFile(file, LinkOption.NOFOLLOW_LINKS) || Files.isSymbolicLink(file) ||
            Files.size(file) < 1 || Files.size(file) > max)
            throw new IOException("Unsafe reference registry component: " + file.getFileName());
        return file;
    }
    private static void cleanupStage(Path staged) throws IOException {
        if (Files.exists(staged, LinkOption.NOFOLLOW_LINKS)) {
            for (String part : List.of(WEIGHTS, AUDIT, MANIFEST, DIGEST))
                Files.deleteIfExists(staged.resolve(part));
            Files.deleteIfExists(staged);
        }
    }
}
