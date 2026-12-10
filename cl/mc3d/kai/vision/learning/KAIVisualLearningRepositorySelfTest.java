package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Box;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Review;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Split;
import java.awt.Color;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ConcurrentModificationException;
import java.util.List;
import javax.imageio.ImageIO;

/** Standalone test: no model, GPU, CSF, Marqo or ONNX. */
public final class KAIVisualLearningRepositorySelfTest {
    private static int checks;
    public static void main(String[] unused) throws Exception {
        Path dir = Files.createTempDirectory("kai-vision-learn-selftest-");
        Path photo = dir.resolve("Árbol con manzanas.png");
        Path secondPhoto = dir.resolve("pers01.png");
        create(photo, Color.GREEN);
        create(secondPhoto, Color.BLUE);
        Path root = dir.resolve("visual-dataset");
        KAIVisualLearningRepository repo = new KAIVisualLearningRepository(root);
        eq(repo.current().revision(), 0, "Empty repository version");
        eq(repo.current().samples().size(), 0, "Empty sample set");
        KAIVisualLearningRepository.Editor ed = repo.edit();
        ed.putCategory("person", "Persona").putCategory("plant", "Planta / árbol")
          .putCategory("apple", "Manzana roja");
        ed.importImage(photo, "frame.001", "capture.20261016");
        ed.importImage(secondPhoto, "frame.002", "capture.20261016");
        Box p = new Box("box-1", "plant", 0, 0, 16, 11);
        ed.putBox("frame.001", p);
        ed.putBox("frame.001", new Box("box-2", "apple", 3, 2, 4, 5));
        ed.putBox("frame.002", new Box("box-3", "person", 2, 1, 5, 9));
        ed.setReview("frame.001", Review.APPROVED);
        ed.setReview("frame.002", Review.IN_REVIEW);
        ed.setSplit("frame.001", Split.TRAIN).setSplit("frame.002", Split.TRAIN);
        var first = ed.commit();
        eq(first.revision(), 1, "Initial commit");
        eq(first.categories().size(), 3, "Categories persisted");
        eq(first.samples().get(0).boxes().size(), 2, "Multiple, overlapping boxes supported");
        eq(first.samples().get(0).review(), Review.APPROVED, "Review persisted");
        eq(first.samples().get(0).split(), Split.TRAIN, "Split persisted");
        repo.verifyAssets(first);
        eq(Files.isRegularFile(repo.assetPath(first.samples().get(0))), true, "Photo copied into repository");
        eq(Files.exists(root.resolve("HEAD")), true, "Committed version pointer");

        // Independent reopen: same categories, status, annotations and Unicode.
        KAIVisualLearningRepository reopened = new KAIVisualLearningRepository(root);
        var loaded = reopened.current();
        eq(loaded.revision(), 1, "Reopen revision");
        eq(loaded.categories().get(1).name(), "Planta / árbol", "UTF8 categories");
        eq(loaded.samples().get(0).originalName(), "Árbol con manzanas.png", "UTF8 image name");
        eq(loaded.samples().get(0).boxes().get(0).categoryId(), "plant", "Annotation mapping");
        eq(loaded.samples().get(0).width(), 16, "Image size loaded from image");

        KAIVisualLearningRepository.Editor oldEdit = reopened.edit();
        KAIVisualLearningRepository.Editor newEdit = reopened.edit();
        newEdit.removeBox("frame.001", "box-2");
        eq(newEdit.samples().get(0).review(), Review.DRAFT, "Edit invalidates prior approval");
        newEdit.setSplit("frame.001", Split.VALIDATION);
        expect(IllegalStateException.class, newEdit::commit, "Leakage across related image splits blocked");
        eq(reopened.current().revision(), 1, "Failed commit preserved revision");
        newEdit.setSplit("frame.002", Split.VALIDATION);
        newEdit.setReview("frame.001", Review.IN_REVIEW);
        var second = newEdit.commit();
        eq(second.revision(), 2, "Second immutable version");
        eq(reopened.revision(1).samples().get(0).boxes().size(), 2, "Older snapshot unchanged");
        eq(reopened.current().samples().get(0).boxes().size(), 1, "New snapshot updated");
        expect(ConcurrentModificationException.class, oldEdit::commit, "Stale editor fails closed");
        eq(reopened.current().revision(), 2, "Stale save did not overwrite");

        var restored = reopened.restore(1);
        eq(restored.revision(), 3, "Restore creates new immutable revision");
        eq(restored.samples().get(0).review(), Review.APPROVED, "Review restored");
        eq(restored.samples().get(0).boxes().size(), 2, "Boxes restored");
        eq(reopened.revision(2).samples().get(0).boxes().size(), 1, "Prior revision available");

        KAIVisualLearningRepository.Editor invalid = reopened.edit();
        expect(IllegalArgumentException.class, () -> invalid.putBox("frame.001", new Box("oob", "apple", 14, 0, 4, 5)),
               "Out-of-image bbox rejected");
        expect(IllegalArgumentException.class, () -> invalid.putBox("frame.001", new Box("nan", "apple", Double.NaN, 0, 2, 2)),
               "Invalid floating coordinates rejected");
        expect(IllegalArgumentException.class, () -> invalid.putBox("frame.001", new Box("bad", "unknown", 1, 1, 2, 2)),
               "Unknown classes rejected");
        expect(IllegalArgumentException.class, () -> invalid.putCategory("../escape", "bad"), "Path-like category ID rejected");
        expect(IllegalArgumentException.class, () -> invalid.importImage(photo, "frame.001", "groupX"),
               "Duplicate sample IDs rejected");
        expect(IllegalStateException.class, () -> invalid.removeCategory("apple"), "Referenced category cannot be removed");
        KAIVisualLearningRepository.Editor renamed = reopened.edit();
        renamed.putCategory("apple", "Manzana roja actualizada");
        eq(renamed.samples().get(0).review(), Review.DRAFT, "Renaming category invalidates approval");
        KAIVisualLearningRepository.Editor pending = reopened.edit();
        pending.putCategory("extra", "extra");
        pending.importImage(photo, "no-box", "other-group");
        expect(IllegalStateException.class, () -> pending.setReview("no-box", Review.APPROVED),
               "Approval requires at least one region");
        eq(reopened.current().revision(), 3, "Uncommitted editor never updates HEAD");
        KAIVisualLearningRepository.Editor leak = reopened.edit();
        leak.importImage(photo, "identical.photo", "different-group");
        leak.setSplit("identical.photo", Split.TEST);
        expect(IllegalStateException.class, leak::commit, "Identical photo cannot span train/test splits");
        eq(reopened.current().revision(), 3, "Cross-split image rejected without mutation");

        Path bad = dir.resolve("bad.bin");
        Files.writeString(bad, "not an image");
        expect(IOException.class, () -> pending.importImage(bad, "bad.img", "g1"), "Invalid image rejected");
        expect(IllegalArgumentException.class, () -> new KAIVisualLearningRepository.Box("xxx", "person", 1, 1, -1, 2),
               "Negative box dimension rejected");

        // Damage image; checksum check must fail, then restore its immutable bytes.
        Path asset = reopened.assetPath(restored.samples().get(0));
        byte[] content = Files.readAllBytes(asset);
        Files.writeString(asset, "tampered");
        expect(IOException.class, () -> reopened.verifyAssets(reopened.current()), "Tampered asset blocked before training");
        Files.write(asset, content);
        reopened.verifyAssets(reopened.current());
        // Snapshot checksum failure must be detected, no silent reset/rebuild.
        Path manifest = root.resolve("versions/v000000003/manifest.tsv");
        byte[] original = Files.readAllBytes(manifest);
        Files.writeString(manifest, "corrupted");
        expect(IOException.class, reopened::current, "Tampered snapshot rejected");
        Files.write(manifest, original);
        eq(reopened.current().revision(), 3, "Valid snapshot can be reopened");

        System.out.println("[KAI-VISION-LEARNING-REPO] PASS checks=" + checks
                + " versions=3 classes=3 photos=2 boxes=3 noGrid=true noTraining=true");
    }

    private static void create(Path path, Color c) throws IOException {
        BufferedImage img = new BufferedImage(16, 11, BufferedImage.TYPE_INT_RGB);
        var g = img.createGraphics();
        try {g.setColor(c);g.fillRect(0,0,16,11);} finally {g.dispose();}
        if (!ImageIO.write(img,"png",path.toFile())) throw new IOException("Cannot write PNG fixture");
    }
    private static void eq(Object got, Object expected, String what) {
        if (!(got instanceof Number && expected instanceof Number ? ((Number)got).doubleValue() == ((Number)expected).doubleValue() : got.equals(expected))) throw new AssertionError(what+": "+got+" vs "+expected);
        checks++;
    }
    private static void expect(Class<? extends Throwable> kind, Throwing task, String what) throws Exception {
        try {task.run();} catch (Throwable t) {
            if (!kind.isInstance(t)) throw new AssertionError(what+": wrong exception",t);
            checks++; return;
        }
        throw new AssertionError(what+": expected "+kind.getSimpleName());
    }
    @FunctionalInterface interface Throwing {void run() throws Exception;}
}
