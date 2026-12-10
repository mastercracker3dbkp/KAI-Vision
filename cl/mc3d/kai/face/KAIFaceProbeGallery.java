package cl.mc3d.kai.face;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * V6.32.0 multi-reference gallery for one search target.
 *
 * <p>Each reference keeps its own SFace embedding. Candidate faces are compared
 * against every reference and the best exact comparison wins. We intentionally
 * do not average embeddings because frontal/profile/lighting variants can lose
 * useful evidence when collapsed into a single centroid.</p>
 */
public final class KAIFaceProbeGallery {

    public record Reference(int index, Path source, KAIFaceSearchEngine.Probe probe) {
        public Reference {
            if (index < 0) throw new IllegalArgumentException("index must be >= 0");
            if (probe == null) throw new IllegalArgumentException("probe required");
            source = source == null ? null : source.toAbsolutePath().normalize();
        }
    }

    private final List<Reference> references;

    public KAIFaceProbeGallery(List<Reference> references) {
        if (references == null || references.isEmpty()) throw new IllegalArgumentException("at least one reference required");
        List<Reference> copy = new ArrayList<>(references.size());
        for (int i = 0; i < references.size(); i++) {
            Reference r = references.get(i);
            if (r == null) throw new IllegalArgumentException("null reference at index " + i);
            copy.add(new Reference(i, r.source(), r.probe()));
        }
        this.references = List.copyOf(copy);
    }

    public static KAIFaceProbeGallery singleton(KAIFaceSearchEngine.Probe probe) {
        return new KAIFaceProbeGallery(List.of(new Reference(0, null, probe)));
    }

    public static KAIFaceProbeGallery singleton(Path source, KAIFaceSearchEngine.Probe probe) {
        return new KAIFaceProbeGallery(List.of(new Reference(0, source, probe)));
    }

    /** Build a gallery from explicit image paths, preserving deterministic order. */
    public static KAIFaceProbeGallery create(KAIFaceSearchEngine engine, List<Path> referenceImages) throws Exception {
        if (engine == null) throw new IllegalArgumentException("search engine required");
        if (referenceImages == null || referenceImages.isEmpty()) throw new IllegalArgumentException("reference images required");
        int max = Math.max(1, Integer.getInteger("kai.face.gallery.maxReferences", 32));
        Set<Path> unique = new LinkedHashSet<>();
        for (Path p : referenceImages) {
            if (p == null) continue;
            Path n = p.toAbsolutePath().normalize();
            if (Files.isRegularFile(n)) unique.add(n);
        }
        if (unique.isEmpty()) throw new IllegalArgumentException("no readable gallery reference images");
        List<Reference> refs = new ArrayList<>(Math.min(max, unique.size()));
        int rejected = 0;
        for (Path path : unique) {
            if (refs.size() >= max) break;
            try {
                refs.add(new Reference(refs.size(), path, engine.createProbe(path)));
            } catch (Exception e) {
                rejected++;
                System.out.printf(Locale.ROOT, "[KAI-FACE-GALLERY] referenceRejected=%s reason=%s%n", path, e.toString());
            }
        }
        if (refs.isEmpty()) throw new IllegalArgumentException("all gallery references were rejected by decode/detector/quality gate");
        System.out.printf(Locale.ROOT, "[KAI-FACE-GALLERY] references=%d rejected=%d mode=EXACT_BEST_REFERENCE maxReferences=%d version=V6.32.0%n", refs.size(), rejected, max);
        return new KAIFaceProbeGallery(refs);
    }

    /** Build a gallery from one image or recursively from a directory. */
    public static KAIFaceProbeGallery create(KAIFaceSearchEngine engine, Path imageOrDirectory) throws Exception {
        if (imageOrDirectory == null) throw new IllegalArgumentException("gallery path required");
        Path root = imageOrDirectory.toAbsolutePath().normalize();
        if (Files.isRegularFile(root)) return create(engine, List.of(root));
        if (!Files.isDirectory(root)) throw new IllegalArgumentException("gallery path does not exist: " + root);
        boolean recursive = Boolean.parseBoolean(System.getProperty("kai.face.gallery.recursive", "true"));
        List<Path> refs = new ArrayList<>();
        try (var stream = recursive ? Files.walk(root) : Files.list(root)) {
            stream.filter(Files::isRegularFile)
                    .filter(KAIFaceDirectorySearchEngine::isSupportedImage)
                    .sorted(Comparator.comparing(Path::toString))
                    .forEach(refs::add);
        } catch (IOException e) {
            throw e;
        }
        return create(engine, refs);
    }

    public List<Reference> references() { return references; }
    public int size() { return references.size(); }
    public Reference reference(int index) { return references.get(index); }
    public boolean isSingleton() { return references.size() == 1; }
}
