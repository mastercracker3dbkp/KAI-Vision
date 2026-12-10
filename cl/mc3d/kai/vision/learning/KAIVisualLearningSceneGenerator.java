package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Box;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Review;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Sample;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.SceneLink;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.SceneObject;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Snapshot;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Split;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Random;
import javax.imageio.ImageIO;

/**
 * Offline, deterministic scene compositor. Requires reviewed (APPROVED, TRAIN)
 * source bounding boxes. Marqo embeddings are NEVER substituted for a bounding
 * box or a category. Output and exact source provenance are stored in ONE
 * versioned dataset commit. Every result remains DRAFT until human review.
 *
 * Opaque rectangles usually contain photographic backgrounds and produce poor
 * supervision: explicitly opt in with OpaquePolicy.ALLOW_RECTANGLES. Default
 * ALPHA_REQUIRED needs an actual transparent pixel inside the annotated crop.
 * No training, inference, CSF, Python or CUDA dependencies.
 */
public final class KAIVisualLearningSceneGenerator {
    public enum OpaquePolicy { ALPHA_REQUIRED, ALLOW_RECTANGLES }

    /** Source selection and desired size in output pixels (preliminary bounding box). */
    public record ObjectRequest(String sourceImageId, String sourceBoxId,
                                int targetWidth, int targetHeight) {
        public ObjectRequest {
            if (sourceImageId == null || sourceBoxId == null || sourceImageId.isBlank()
                    || sourceBoxId.isBlank() || targetWidth < 2 || targetHeight < 2
                    || targetWidth > 4096 || targetHeight > 4096)
                throw new IllegalArgumentException("Invalid scene object request");
        }
    }
    public record Options(int width, int height, int backgroundRgb, long seed,
                          double maxBoundingBoxIoU, OpaquePolicy opaquePolicy) {
        public Options {
            if (width < 16 || height < 16 || width > 4096 || height > 4096
                    || !Double.isFinite(maxBoundingBoxIoU) || maxBoundingBoxIoU < 0
                    || maxBoundingBoxIoU > 0.5 || opaquePolicy == null)
                throw new IllegalArgumentException("Invalid compositor options");
        }
        public static Options safeDefaults(int width, int height, long seed) {
            return new Options(width, height, 0xf2f2f2, seed, 0, OpaquePolicy.ALPHA_REQUIRED);
        }
    }
    public record Result(long revision, String sceneId, String imageSha256,
                         List<Box> boxes, List<SceneObject> sources) {
        public Result {
            boxes = List.copyOf(boxes);
            sources = List.copyOf(sources);
        }
    }

    private record Sprite(Sample original, Box originalBox, BufferedImage picture,
                          boolean rectangularPaste) {}
    private record Location(int x, int y, int width, int height) {}
    private final KAIVisualLearningRepository repository;

    public KAIVisualLearningSceneGenerator(KAIVisualLearningRepository repository) {
        this.repository = Objects.requireNonNull(repository, "repository");
    }

    /**
     * Generate one image and commit its annotations and provenance together.
     * All source pictures must already be APPROVED and assigned to TRAIN.
     * If any requirement fails, HEAD is unchanged. Unreferenced imported
     * image bytes may remain after an interrupted/failed commit, as in importImage.
     */
    public Result generate(String sceneId, Options options, List<ObjectRequest> requests) throws IOException {
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(requests, "requests");
        if (requests.isEmpty() || requests.size() > 128)
            throw new IllegalArgumentException("Scene requires 1..128 reviewed objects");
        if ((long)options.width() * options.height() > 8_388_608L)
            throw new IllegalArgumentException("Synthetic canvas pixel budget exceeded");
        long spritePixels = 0;
        for (ObjectRequest request : requests) {
            if (request == null) throw new IllegalArgumentException("Null scene object");
            spritePixels += (long)request.targetWidth() * request.targetHeight();
        }
        if (spritePixels > 16_777_216L)
            throw new IllegalArgumentException("Synthetic sprite pixel budget exceeded");
        Snapshot snapshot = repository.current();
        if (snapshot.revision() <= 0) throw new IllegalStateException("No reviewed source revision");
        repository.verifyAssets(snapshot);
        List<Sprite> sprites = new ArrayList<>();
        for (ObjectRequest request : requests) {
            Objects.requireNonNull(request, "null scene object");
            Sample source = snapshot.samples().stream()
                    .filter(s -> s.id().equals(request.sourceImageId())).findFirst()
                    .orElseThrow(() -> new IllegalArgumentException("Unknown source: " + request.sourceImageId()));
            if (source.review() != Review.APPROVED || source.split() != Split.TRAIN
                    || snapshot.sceneLinks().stream().anyMatch(x -> x.sceneImageId().equals(source.id())))
                throw new IllegalStateException("Only original APPROVED TRAIN sources are valid: " + source.id());
            Box annotated = source.boxes().stream().filter(b -> b.id().equals(request.sourceBoxId()))
                    .findFirst().orElseThrow(() -> new IllegalArgumentException("Source box not reviewed"));
            int sx = (int)Math.floor(annotated.x());
            int sy = (int)Math.floor(annotated.y());
            int right = (int)Math.ceil(annotated.x() + annotated.width());
            int bottom = (int)Math.ceil(annotated.y() + annotated.height());
            if ((long)source.width() * source.height() > 16_777_216L)
                throw new IllegalArgumentException("Source image pixel budget exceeded");
            BufferedImage original = ImageIO.read(repository.assetPath(source).toFile());
            if (original == null || original.getWidth() != source.width() || original.getHeight() != source.height())
                throw new IOException("Source dimensions changed: " + source.id());
            BufferedImage crop = original.getSubimage(sx, sy, right - sx, bottom - sy);
            boolean transparent = false;
            for (int y = 0; y < crop.getHeight() && !transparent; y++)
                for (int x = 0; x < crop.getWidth(); x++)
                    if ((crop.getRGB(x, y) >>> 24) != 255) { transparent = true; break; }
            if (!transparent && options.opaquePolicy() == OpaquePolicy.ALPHA_REQUIRED)
                throw new IllegalArgumentException("Opaque source crop needs explicit rectangular opt-in: " + source.id());
            sprites.add(new Sprite(source, annotated, crop, !transparent));
        }
        Random random = new Random(options.seed());
        BufferedImage scene = new BufferedImage(options.width(), options.height(), BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = scene.createGraphics();
        List<Box> boxes = new ArrayList<>();
        List<SceneObject> evidence = new ArrayList<>();
        try {
            graphics.setColor(new Color(options.backgroundRgb() & 0xffffff));
            graphics.fillRect(0, 0, options.width(), options.height());
            graphics.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            for (int i = 0; i < sprites.size(); i++) {
                Sprite sprite = sprites.get(i);
                ObjectRequest req = requests.get(i);
                if (req.targetWidth() > options.width() || req.targetHeight() > options.height())
                    throw new IllegalArgumentException("Sprite larger than canvas");
                BufferedImage scaled = new BufferedImage(req.targetWidth(), req.targetHeight(), BufferedImage.TYPE_INT_ARGB);
                Graphics2D resize = scaled.createGraphics();
                try {
                    resize.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                    resize.drawImage(sprite.picture(), 0, 0, req.targetWidth(), req.targetHeight(), null);
                } finally { resize.dispose(); }
                // Use alpha-visible extents rather than the transparent crop rectangle.
                int minX = scaled.getWidth(), minY = scaled.getHeight(), maxX = -1, maxY = -1;
                for (int y = 0; y < scaled.getHeight(); y++) {
                    for (int x = 0; x < scaled.getWidth(); x++) {
                        if ((scaled.getRGB(x,y) >>> 24) == 0) continue;
                        minX = Math.min(minX,x); minY = Math.min(minY,y);
                        maxX = Math.max(maxX,x); maxY = Math.max(maxY,y);
                    }
                }
                if (maxX < minX || maxY < minY)
                    throw new IllegalArgumentException("Completely transparent crop");
                Location location = null;
                for (int attempt = 0; attempt < 256; attempt++) {
                    int x = random.nextInt(options.width()-req.targetWidth()+1);
                    int y = random.nextInt(options.height()-req.targetHeight()+1);
                    Location candidate = new Location(x+minX,y+minY,maxX-minX+1,maxY-minY+1);
                    if (boxes.stream().allMatch(b -> iou(candidate,b) <= options.maxBoundingBoxIoU()+1e-12)) {
                        location = new Location(x,y,req.targetWidth(),req.targetHeight());
                        break;
                    }
                }
                if (location == null) throw new IllegalArgumentException("Cannot place all objects without excessive overlap");
                graphics.drawImage(scaled,location.x(),location.y(),null);
                Box placed = new Box(String.format(java.util.Locale.ROOT,"synth-%03d",i+1),
                        sprite.originalBox().categoryId(),location.x()+minX,location.y()+minY,
                        maxX-minX+1,maxY-minY+1);
                boxes.add(placed);
                evidence.add(new SceneObject(sprite.original().id(),sprite.original().sha256(),
                        sprite.originalBox().id(),sprite.originalBox().categoryId(),sprite.originalBox(),
                        placed,sprite.rectangularPaste()));
            }
        } finally { graphics.dispose(); }
        Path temp = Files.createTempFile(repository.root(), ".scene-", ".png");
        try {
            if (!ImageIO.write(scene,"png",temp.toFile())) throw new IOException("PNG encoder unavailable");
            KAIVisualLearningRepository.Editor editor = repository.edit();
            if (editor.baseRevision() != snapshot.revision())
                throw new java.util.ConcurrentModificationException("Sources changed during rendering");
            // Original sources stay intact. Group prevents assignment to TEST/VALIDATION.
            editor.importImage(temp, sceneId, "synthetic-scenes");
            for (Box box : boxes) editor.putBox(sceneId,box);
            editor.setSplit(sceneId,Split.TRAIN);
            editor.putSceneLink(new SceneLink(sceneId,options.seed(),snapshot.revision(),
                    options.backgroundRgb(),options.maxBoundingBoxIoU(),options.opaquePolicy().name(),evidence));
            Snapshot committed = editor.commit();
            Sample generated = committed.samples().stream().filter(s -> s.id().equals(sceneId))
                    .findFirst().orElseThrow();
            return new Result(committed.revision(),sceneId,generated.sha256(),boxes,evidence);
        } finally { Files.deleteIfExists(temp); }
    }

    private static double iou(Location a, Box b) {
        double intersection = Math.max(0,Math.min(a.x()+a.width(),b.x()+b.width())-Math.max(a.x(),b.x()))
                * Math.max(0,Math.min(a.y()+a.height(),b.y()+b.height())-Math.max(a.y(),b.y()));
        double union = (double)a.width()*a.height()+b.width()*b.height()-intersection;
        return intersection/union;
    }
}
