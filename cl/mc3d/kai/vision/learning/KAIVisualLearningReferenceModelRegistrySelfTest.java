package cl.mc3d.kai.vision.learning;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;

/** Real filesystem tests for immutable experimental-head lifecycle and rollback. */
public final class KAIVisualLearningReferenceModelRegistrySelfTest {
    private static int checks;
    private static void yes(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
        checks++;
    }
    @FunctionalInterface private interface Trial { void run() throws Exception; }
    private static void reject(Trial trial, String reason) throws Exception {
        try { trial.run(); }
        catch (IllegalArgumentException | IllegalStateException | IOException expected) { checks++; return; }
        throw new AssertionError("Unsafe registry action accepted: " + reason);
    }
    private static String digest(KAIYoloXHeadTrainingCore.Parameters params) throws Exception {
        MessageDigest sha = MessageDigest.getInstance("SHA-256");
        ByteBuffer buffer = ByteBuffer.allocate(8);
        for (double v : params.copyValues()) {
            buffer.clear();buffer.putLong(Double.doubleToLongBits(v));sha.update(buffer.array());
        }
        return HexFormat.of().formatHex(sha.digest());
    }
    private static KAIVisualLearningYoloXIncrementalRetention.Outcome outcome(
            KAIYoloXHeadTrainingCore.Parameters weights, boolean accepted) throws Exception {
        var binding = new KAIVisualLearningYoloXIncrementalRetention.Binding("a".repeat(64),"b".repeat(64),
            "c".repeat(64),"/model/backbone/P3");
        var classes = List.of(
            new KAIVisualLearningYoloXIncrementalRetention.ClassLoss(0, 3, 0.13, 0.12, 0.02, true, true),
            new KAIVisualLearningYoloXIncrementalRetention.ClassLoss(1, 2, 0.43, 0.22, 0.0, false, true));
        return new KAIVisualLearningYoloXIncrementalRetention.Outcome(
            accepted ? KAIVisualLearningYoloXIncrementalRetention.Verdict.ACCEPTED_REFERENCE
                     : KAIVisualLearningYoloXIncrementalRetention.Verdict.REJECTED_RETENTION,
            classes,0.1,0.09,5,"0".repeat(64),digest(weights),binding,weights);
    }
    public static void main(String[] args) throws Exception {
        Path fixture = Files.createTempDirectory("kai-reference-model-iter16-");
        Path prod = fixture.resolve("vehicle_yolox_s.onnx");
        byte[] production = new byte[]{7,10,13,18};
        Files.write(prod,production);
        Path root = fixture.resolve("sandbox-reference-registry");
        var registry = new KAIVisualLearningReferenceModelRegistry(root);
        var original = new KAIYoloXHeadTrainingCore.Parameters(8,2,16L);
        var a = outcome(original,true);
        var first = registry.register(a);
        yes(first.id().equals(a.trainedCandidateSha256()),"model ID is actual parameter digest");
        yes(first.classes()==2 && first.features()==8,"head dimensions retained");
        yes(registry.state().referenceId().isEmpty(),"registration does not auto-activate");
        yes(registry.register(a).equals(first),"repeated registration idempotent");
        yes(registry.inspect(first.id()).binding().equals(a.binding()),"graph/data provenance checked");
        reject(() -> registry.register(outcome(original,false)),"rejected old-class candidate");
        reject(() -> registry.inspect("../vehicle_yolox_s.onnx"),"path traversal");
        var changed = original.copyValues(); changed[0] += 0.05;
        var secondParams = original.withValues(changed);
        var b = outcome(secondParams,true);
        var second = registry.register(b);
        yes(!first.id().equals(second.id()),"immutable generations get distinct IDs");
        var state1 = registry.promote(first.id(),"-");
        yes(state1.current().equals(first.id()) && state1.previous().equals("-"),"first explicit lab promotion");
        reject(() -> registry.promote(second.id(),"-"),"stale CAS cannot promote");
        var state2 = registry.promote(second.id(),first.id());
        yes(state2.current().equals(second.id()) && state2.previous().equals(first.id()),
            "explicit generation promotion and previous-pointer retained");
        yes(registry.currentReference().orElseThrow().equals(second),"current reference validated on read");
        reject(() -> registry.rollback(first.id()),"stale rollback not permitted");
        var returned = registry.rollback(second.id());
        yes(returned.current().equals(first.id()),"rollback atomically restores prior reference");
        yes(registry.inspect(second.id()).equals(second),"rolled-back version remains addressable");
        Path stored = root.resolve("reference-objects").resolve(second.id());
        Path weightFile = stored.resolve("reference-parameters.bin");
        byte[] weightBackup=Files.readAllBytes(weightFile);
        var corrupt=weightBackup.clone();corrupt[20]^=1;
        Files.write(weightFile,corrupt);
        reject(() -> registry.inspect(second.id()),"reference weight tampering");
        reject(() -> registry.promote(second.id(),first.id()),"corrupt model cannot be promoted");
        Files.write(weightFile,weightBackup);
        yes(registry.inspect(second.id()).equals(second),"artifact recovers after exact restoration");
        Path auditFile=stored.resolve("retention-audit.tsv");
        byte[] auditBackup=Files.readAllBytes(auditFile);
        Files.writeString(auditFile,"REJECTED\n");
        reject(() -> registry.inspect(second.id()),"retention audit tampering");
        Files.write(auditFile,auditBackup);
        Path pointer=root.resolve("active-reference.tsv");
        byte[] pointerBackup=Files.readAllBytes(pointer);
        Files.writeString(pointer,"CURRENT\t"+second.id()+"\n");
        reject(registry::state,"pointer tampering");
        Files.write(pointer,pointerBackup);
        yes(registry.currentReference().orElseThrow().equals(first),"valid current pointer restored");
        reject(() -> registry.register(new KAIVisualLearningYoloXIncrementalRetention.Outcome(
            a.verdict(),a.byClass(),a.negativeLossBefore(),a.negativeLossAfter(),a.optimizationSteps(),
            a.oldReferenceSha256(),"d".repeat(64),a.binding(),original)),"unbound accepted parameters");
        try {
            Path evil = stored.resolve("retention-audit.tsv");
            Files.delete(evil);
            Files.createSymbolicLink(evil, prod);
            reject(() -> registry.inspect(second.id()),"symlinked registry artifact");
            Files.delete(evil); Files.write(evil,auditBackup);
        } catch (UnsupportedOperationException | java.nio.file.FileSystemException ignored) {
            // Filesystems without symlink support still exercise all other checks.
        }
        yes(Arrays.equals(Files.readAllBytes(prod),production),"production ONNX never overwritten");
        yes(registry.state().current().equals(first.id()),"production-safe reference state remains consistent");
        System.out.println("KAI-GENERAL-YOLOX-ITER16 RESULT=PASS checks="+checks+" fixture="+root);
    }
}
