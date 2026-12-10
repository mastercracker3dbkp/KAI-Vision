package cl.mc3d.kai.vision.learning;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.HexFormat;
import static cl.mc3d.kai.vision.learning.KAIVisualLearningYoloXProductionReadiness.*;

/** Regression tests: blocking defaults, unique evidence, integrity and no promotion. */
public final class KAIVisualLearningYoloXProductionReadinessSelfTest {
    private static int checks;
    private static void ok(boolean condition) {
        ++checks;
        if (!condition) throw new AssertionError("Check " + checks + " failed");
    }
    private static void rejected(Runnable action) {
        try { action.run(); throw new AssertionError("Expected rejected input"); }
        catch (IllegalArgumentException expected) { ++checks; }
    }
    private static String sha(byte[] bytes) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
    }
    public static void main(String[] args) throws Exception {
        var empty = baseline();
        ok(empty.status() == Status.BLOCKED_FOR_PRODUCTION);
        ok(empty.checkedEvidenceFiles() == 0);
        ok(empty.missing().size() == Requirement.values().length);
        ok(empty.invalid().isEmpty());
        ok(!empty.readyForIndependentReview());
        ok(!empty.mayPromoteProduction());
        Path dir = Files.createTempDirectory("kai-iter18-readiness-");
        try {
            List<Evidence> evidence = new ArrayList<>();
            for (Requirement requirement : Requirement.values()) {
                byte[] bytes = ("REAL_RUN_REPORT_REQUIRED_" + requirement.name()).getBytes(StandardCharsets.UTF_8);
                Path report = dir.resolve(requirement.name() + ".report");
                Files.write(report, bytes);
                evidence.add(new Evidence(requirement,report,sha(bytes),1,"Test fixture only"));
            }
            var one = evaluate(evidence.subList(0,1));
            ok(one.status() == Status.BLOCKED_FOR_PRODUCTION);
            ok(one.checkedEvidenceFiles() == 1);
            ok(one.missing().size() == Requirement.values().length-1);
            ok(one.invalid().isEmpty());
            var all = evaluate(evidence);
            ok(all.readyForIndependentReview());
            ok(all.checkedEvidenceFiles() == Requirement.values().length);
            ok(all.missing().isEmpty());
            ok(all.invalid().isEmpty());
            ok(!all.mayPromoteProduction());
            var tampered = evidence.get(0).file();
            Files.writeString(tampered, "tampered");
            var broken = evaluate(evidence);
            ok(broken.status() == Status.BLOCKED_FOR_PRODUCTION);
            ok(broken.invalid().size() == 1);
            ok(broken.invalid().contains(evidence.get(0).requirement()));
            ok(broken.checkedEvidenceFiles() == Requirement.values().length-1);
            Files.delete(tampered);
            ok(evaluate(evidence).invalid().size() == 1);
            rejected(() -> evaluate(List.of(evidence.get(1),evidence.get(1))));
            rejected(() -> new Evidence(evidence.get(1).requirement(),evidence.get(1).file(),"broken",1,"test"));
            rejected(() -> new Evidence(evidence.get(1).requirement(),evidence.get(1).file(),evidence.get(1).sha256(),0,"test"));
            var reused = new Evidence(evidence.get(2).requirement(),evidence.get(1).file(),
                  evidence.get(1).sha256(),1,"test");
            rejected(() -> evaluate(List.of(evidence.get(1),reused)));
            ok(evaluate(List.of()).warnings().stream().anyMatch(s -> s.contains("ONNX")));
            ok(Requirement.values().length == 10);
            System.out.println("RESULT=PASS checks="+checks);
        } finally {
            try(var files = Files.list(dir)) { files.forEach(f -> {try {Files.deleteIfExists(f);}catch(Exception ignored){}}); }
            Files.deleteIfExists(dir);
        }
    }
}
