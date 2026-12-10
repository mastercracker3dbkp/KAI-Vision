package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import javax.imageio.ImageIO;

/**
 * V6.32.0 one-probe quality-gated directory/image-set search.
 *
 * <p>The already-loaded detector and SFace model owned by {@link KAIFaceSearchEngine}
 * are reused for every image. File decode is allowed through a bounded worker queue,
 * while detector/embedding execution is serialized on the shared engine because the
 * current native CPU/CUDA model instances are intentionally treated as non-reentrant.
 * This bounds memory and avoids reloading model weights per image.</p>
 */
public final class KAIFaceDirectorySearchEngine {

    private static final Set<String> IMAGE_EXTENSIONS = Set.of("jpg", "jpeg", "png", "bmp");

    public record Config(boolean recursive,
                         int workers,
                         int queueCapacity,
                         int maxFiles,
                         int maxGlobalHits) {
        public Config {
            workers = Math.max(1, workers);
            queueCapacity = Math.max(workers, queueCapacity);
            maxFiles = Math.max(0, maxFiles);
            maxGlobalHits = Math.max(0, maxGlobalHits);
        }

        public static Config defaults() {
            int cpus = Math.max(1, Runtime.getRuntime().availableProcessors());
            int workers = Math.max(1, Integer.getInteger("kai.face.directory.workers", Math.min(2, cpus)));
            int queue = Math.max(workers, Integer.getInteger("kai.face.directory.queue", workers * 2));
            int maxFiles = Math.max(0, Integer.getInteger("kai.face.directory.maxFiles", 0));
            int top = Math.max(0, Integer.getInteger("kai.face.directory.maxGlobalHits", 200));
            boolean recursive = Boolean.parseBoolean(System.getProperty("kai.face.directory.recursive", "true"));
            return new Config(recursive, workers, queue, maxFiles, top);
        }
    }

    public record ImageResult(Path path,
                              KAIFaceSearchEngine.SearchResult result,
                              double decodeMs,
                              double elapsedMs) {
        public ImageResult {
            if (path == null) throw new IllegalArgumentException("path required");
            if (result == null) throw new IllegalArgumentException("result required");
        }
    }

    public record Failure(Path path, String message) {
        public Failure {
            if (path == null) throw new IllegalArgumentException("path required");
            message = message == null ? "unknown error" : message;
        }
    }

    public record GlobalHit(int rank,
                            Path path,
                            KAIFaceSearchEngine.Hit hit) {
        public GlobalHit {
            if (rank < 1) throw new IllegalArgumentException("rank must be >= 1");
            if (path == null || hit == null) throw new IllegalArgumentException("path and hit required");
        }
    }

    public record DirectoryResult(Path root,
                                  int discoveredImages,
                                  int processedImages,
                                  int failedImages,
                                  int filesWithMatches,
                                  int matchedFaces,
                                  long totalDetectedFaces,
                                  long totalEmbeddedFaces,
                                  long totalQualityRejectedFaces,
                                  Map<String,Integer> qualityRejections,
                                  int workers,
                                  int queueCapacity,
                                  boolean modelExecutionSerialized,
                                  double elapsedMs,
                                  List<ImageResult> images,
                                  List<GlobalHit> hits,
                                  List<Failure> failures) {
        public DirectoryResult {
            images = List.copyOf(images);
            hits = List.copyOf(hits);
            failures = List.copyOf(failures);
            qualityRejections = qualityRejections == null ? Map.of() : Map.copyOf(qualityRejections);
        }
    }

    private record RawHit(Path path, KAIFaceSearchEngine.Hit hit) { }
    private record WorkResult(ImageResult image, Failure failure) { }

    private final KAIFaceSearchEngine engine;

    public KAIFaceDirectorySearchEngine(KAIFaceSearchEngine engine) {
        if (engine == null) throw new IllegalArgumentException("search engine required");
        this.engine = engine;
    }

    public DirectoryResult search(KAIFaceSearchEngine.Probe probe, Path root) throws IOException {
        return search(KAIFaceProbeGallery.singleton(probe), root, Config.defaults());
    }

    public DirectoryResult search(KAIFaceProbeGallery gallery, Path root) throws IOException {
        return search(gallery, root, Config.defaults());
    }

    /** Search one file or every supported image below a directory. */
    public DirectoryResult search(KAIFaceSearchEngine.Probe probe, Path root, Config config) throws IOException {
        return search(KAIFaceProbeGallery.singleton(probe), root, config);
    }

    public DirectoryResult search(KAIFaceProbeGallery gallery, Path root, Config config) throws IOException {
        if (gallery == null) throw new IllegalArgumentException("gallery required");
        if (root == null) throw new IllegalArgumentException("root required");
        if (config == null) config = Config.defaults();
        Path normalized = root.toAbsolutePath().normalize();
        if (!Files.exists(normalized)) throw new IllegalArgumentException("search root does not exist: " + normalized);

        long begin = System.nanoTime();
        List<Path> files = discover(normalized, config.recursive(), config.maxFiles());
        AtomicInteger seq = new AtomicInteger();
        ThreadFactory tf = r -> {
            Thread t = new Thread(r, "kai-face-dir-" + seq.incrementAndGet());
            t.setDaemon(true);
            return t;
        };
        ThreadPoolExecutor pool = new ThreadPoolExecutor(
                config.workers(), config.workers(), 30L, TimeUnit.SECONDS,
                new ArrayBlockingQueue<>(config.queueCapacity()), tf,
                new ThreadPoolExecutor.CallerRunsPolicy());
        pool.allowCoreThreadTimeOut(true);

        List<CompletableFuture<WorkResult>> futures = new ArrayList<>(files.size());
        for (Path file : files) {
            futures.add(CompletableFuture.supplyAsync(() -> processFile(gallery, file), pool));
        }
        pool.shutdown();

        List<ImageResult> images = new ArrayList<>();
        List<Failure> failures = new ArrayList<>();
        List<RawHit> matched = new ArrayList<>();
        int filesWithMatches = 0;
        int matchedFaces = 0;
        long detected = 0;
        long embedded = 0;
        long qualityRejected = 0;
        Map<String,Integer> qualityReasons = new HashMap<>();

        for (CompletableFuture<WorkResult> future : futures) {
            WorkResult wr;
            try {
                wr = future.join();
            } catch (Throwable t) {
                Throwable c = rootCause(t);
                failures.add(new Failure(normalized, c.toString()));
                continue;
            }
            if (wr.failure() != null) {
                failures.add(wr.failure());
                continue;
            }
            ImageResult ir = wr.image();
            images.add(ir);
            KAIFaceSearchEngine.SearchResult sr = ir.result();
            detected += sr.detectedFaces();
            embedded += sr.embeddedFaces();
            qualityRejected += sr.qualityRejectedFaces();
            sr.qualityRejections().forEach((k,v) -> qualityReasons.merge(k, v, Integer::sum));
            if (sr.matchedFaces() > 0) filesWithMatches++;
            matchedFaces += sr.matchedFaces();
            for (KAIFaceSearchEngine.Hit hit : sr.hits()) {
                if (hit.matched()) matched.add(new RawHit(ir.path(), hit));
            }
        }

        images.sort(Comparator.comparing(x -> x.path().toString()));
        failures.sort(Comparator.comparing(x -> x.path().toString()));
        matched.sort(Comparator
                .comparingDouble((RawHit h) -> h.hit().cosineDistance())
                .thenComparing((RawHit h) -> -h.hit().cosineSimilarity())
                .thenComparing(h -> h.path().toString())
                .thenComparingInt(h -> h.hit().face().x())
                .thenComparingInt(h -> h.hit().face().y()));

        int limit = config.maxGlobalHits() == 0 ? matched.size() : Math.min(config.maxGlobalHits(), matched.size());
        List<GlobalHit> globalHits = new ArrayList<>(limit);
        for (int i = 0; i < limit; i++) {
            RawHit h = matched.get(i);
            globalHits.add(new GlobalHit(i + 1, h.path(), h.hit()));
        }

        double elapsedMs = (System.nanoTime() - begin) / 1e6;
        System.out.printf(Locale.ROOT,
                "[KAI-FACE-DIRECTORY] root=%s discovered=%d processed=%d failed=%d filesWithMatches=%d matchedFaces=%d detected=%d embedded=%d qualityRejected=%d qualityReasons=%s references=%d workers=%d queue=%d modelExecutionSerialized=true elapsed.ms=%.3f version=V6.32.0%n",
                normalized, files.size(), images.size(), failures.size(), filesWithMatches, matchedFaces,
                detected, embedded, qualityRejected, qualityReasons, gallery.size(), config.workers(), config.queueCapacity(), elapsedMs);
        return new DirectoryResult(normalized, files.size(), images.size(), failures.size(), filesWithMatches,
                matchedFaces, detected, embedded, qualityRejected, qualityReasons, config.workers(), config.queueCapacity(), true,
                elapsedMs, images, globalHits, failures);
    }

    private WorkResult processFile(KAIFaceProbeGallery gallery, Path file) {
        long start = System.nanoTime();
        try {
            long decodeStart = System.nanoTime();
            BufferedImage image = ImageIO.read(file.toFile());
            double decodeMs = (System.nanoTime() - decodeStart) / 1e6;
            if (image == null) throw new IOException("unsupported or corrupt image");
            KAIFaceSearchEngine.SearchResult result;
            // Reuse one loaded detector/SFace instance without assuming its native executor is reentrant.
            synchronized (engine) {
                result = engine.searchFrame(gallery, image);
            }
            return new WorkResult(new ImageResult(file, result, decodeMs, (System.nanoTime() - start) / 1e6), null);
        } catch (Exception e) {
            Throwable c = rootCause(e);
            return new WorkResult(null, new Failure(file, c.toString()));
        }
    }

    private static List<Path> discover(Path root, boolean recursive, int maxFiles) throws IOException {
        List<Path> out = new ArrayList<>();
        if (Files.isRegularFile(root)) {
            if (isSupportedImage(root)) out.add(root);
            return out;
        }
        if (!Files.isDirectory(root)) return out;
        try (var stream = recursive ? Files.walk(root) : Files.list(root)) {
            stream.filter(Files::isRegularFile)
                    .filter(KAIFaceDirectorySearchEngine::isSupportedImage)
                    .sorted(Comparator.comparing(Path::toString))
                    .forEach(p -> {
                        if (maxFiles == 0 || out.size() < maxFiles) out.add(p);
                    });
        }
        return out;
    }

    public static boolean isSupportedImage(Path path) {
        if (path == null || path.getFileName() == null) return false;
        String n = path.getFileName().toString();
        int dot = n.lastIndexOf('.');
        if (dot < 0 || dot == n.length() - 1) return false;
        return IMAGE_EXTENSIONS.contains(n.substring(dot + 1).toLowerCase(Locale.ROOT));
    }

    private static Throwable rootCause(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null && c.getCause() != c) c = c.getCause();
        return c;
    }
}
