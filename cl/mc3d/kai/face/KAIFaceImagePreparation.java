package cl.mc3d.kai.face;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.nio.file.Path;
import javax.imageio.ImageIO;

/** Face input preparation. V6.32.0 also supports explicit per-detection preparation for 1:N image search. */
public final class KAIFaceImagePreparation {
    public enum Mode {
        ALREADY_112,
        HAAR_FACE_EYE_ALIGNED_PROJECTED,
        HAAR_FACE_DETECTED_NO_EYE_ALIGNMENT,
        NEURAL_FACE_LANDMARK_ALIGNED_PROJECTED,
        NEURAL_FACE_DETECTED_NO_LANDMARK_ALIGNMENT,
        CENTER_SQUARE_FALLBACK_NO_DETECTOR,
        CENTER_SQUARE_FALLBACK_NO_FACE
    }

    public record Prepared(KAIFaceTensor tensor, Mode mode, int sourceWidth, int sourceHeight,
                           KAIHaarFaceDetector.Detection face) { }

    public record AlignedPrepared(Prepared prepared, KAIHaarEyeAligner.Alignment alignment) { }

    private KAIFaceImagePreparation() { }

    public static Prepared prepare(Path p) throws Exception { return prepare(p, null); }

    public static Prepared prepare(Path p, KAIHaarFaceDetector detector) throws Exception {
        BufferedImage i = ImageIO.read(p.toFile());
        if (i == null) throw new IllegalArgumentException("unable to decode " + p);
        return prepare(i, detector);
    }

    public static Prepared prepare(BufferedImage i) { return prepare(i, null); }

    public static Prepared prepare(BufferedImage i, KAIHaarFaceDetector detector) {
        if (i.getWidth() == 112 && i.getHeight() == 112) {
            return new Prepared(KAISFacePreprocessor.packAligned(i), Mode.ALREADY_112, 112, 112, null);
        }
        if (detector != null) {
            java.util.List<KAIHaarFaceDetector.Detection> d = detector.detect(i);
            if (!d.isEmpty()) {
                KAIHaarFaceDetector.Detection f = d.get(0);
                int sx = Math.max(0, f.x()), sy = Math.max(0, f.y());
                int ex = Math.min(i.getWidth(), f.x() + f.width()), ey = Math.min(i.getHeight(), f.y() + f.height());
                BufferedImage o = resizeCrop(i, sx, sy, ex, ey);
                return new Prepared(KAISFacePreprocessor.packAligned(o), Mode.HAAR_FACE_DETECTED_NO_EYE_ALIGNMENT,
                        i.getWidth(), i.getHeight(), f);
            }
            int side = Math.min(i.getWidth(), i.getHeight());
            int sx = (i.getWidth() - side) / 2, sy = (i.getHeight() - side) / 2;
            BufferedImage o = resizeCrop(i, sx, sy, sx + side, sy + side);
            return new Prepared(KAISFacePreprocessor.packAligned(o), Mode.CENTER_SQUARE_FALLBACK_NO_FACE,
                    i.getWidth(), i.getHeight(), null);
        }
        int side = Math.min(i.getWidth(), i.getHeight());
        int sx = (i.getWidth() - side) / 2, sy = (i.getHeight() - side) / 2;
        BufferedImage o = resizeCrop(i, sx, sy, sx + side, sy + side);
        return new Prepared(KAISFacePreprocessor.packAligned(o), Mode.CENTER_SQUARE_FALLBACK_NO_DETECTOR,
                i.getWidth(), i.getHeight(), null);
    }

    public static AlignedPrepared prepareAligned(Path p,
                                                 KAIHaarFaceDetector.Detection face,
                                                 KAIHaarEyePairSelector.EyePair pair) throws Exception {
        BufferedImage image = ImageIO.read(p.toFile());
        if (image == null) throw new IllegalArgumentException("unable to decode " + p);
        return prepareAligned(image, face, pair);
    }

    /** V6.32.0 zero-extra-decode overload for multi-face image search. */
    public static AlignedPrepared prepareAligned(BufferedImage image,
                                                 KAIHaarFaceDetector.Detection face,
                                                 KAIHaarEyePairSelector.EyePair pair) {
        if (image == null) throw new IllegalArgumentException("image required");
        KAIHaarEyeAligner.Alignment alignment = new KAIHaarEyeAligner().align(image, face, pair);
        Prepared prepared = prepareAlignedCrop(alignment.alignedFace(), image.getWidth(), image.getHeight(), face);
        return new AlignedPrepared(prepared, alignment);
    }


    /** V6.32.0 backend-neutral detected-face preparation with accurate mode telemetry. */
    public static Prepared prepareDetectedFace(BufferedImage image, KAIFaceDetection face) {
        if (face == null) throw new IllegalArgumentException("face detection required");
        KAIHaarFaceDetector.Detection geometry = face.toHaarCompatible();
        Prepared p = prepareDetectedFace(image, geometry);
        if (face.detectorBackend().contains("SCRFD")) {
            return new Prepared(p.tensor(), Mode.NEURAL_FACE_DETECTED_NO_LANDMARK_ALIGNMENT,
                    p.sourceWidth(), p.sourceHeight(), p.face());
        }
        return p;
    }

    /** V6.32.0 alignment overload for neural five-point landmarks represented as an eye pair. */
    public static AlignedPrepared prepareAligned(BufferedImage image,
                                                 KAIFaceDetection face,
                                                 KAIHaarEyePairSelector.EyePair pair) {
        if (face == null) throw new IllegalArgumentException("face detection required");
        AlignedPrepared a = prepareAligned(image, face.toHaarCompatible(), pair);
        if (!face.detectorBackend().contains("SCRFD")) return a;
        Prepared p = a.prepared();
        return new AlignedPrepared(new Prepared(p.tensor(), Mode.NEURAL_FACE_LANDMARK_ALIGNED_PROJECTED,
                p.sourceWidth(), p.sourceHeight(), p.face()), a.alignment());
    }

    /**
     * Prepare one explicitly detected face. Unlike prepare(image, detector), this
     * never re-runs detection and therefore supports iterating all faces in a frame.
     */
    public static Prepared prepareDetectedFace(BufferedImage image, KAIHaarFaceDetector.Detection face) {
        if (image == null) throw new IllegalArgumentException("image required");
        if (face == null) throw new IllegalArgumentException("face detection required");
        int sx = Math.max(0, face.x()), sy = Math.max(0, face.y());
        int ex = Math.min(image.getWidth(), face.x() + face.width());
        int ey = Math.min(image.getHeight(), face.y() + face.height());
        if (ex <= sx || ey <= sy) throw new IllegalArgumentException("invalid face bounds " + face);
        BufferedImage out = resizeCrop(image, sx, sy, ex, ey);
        return new Prepared(KAISFacePreprocessor.packAligned(out),
                Mode.HAAR_FACE_DETECTED_NO_EYE_ALIGNMENT,
                image.getWidth(), image.getHeight(), face);
    }

    /**
     * Converts the face crop produced by KAIHaarEyeAligner to the SFace 112x112 input.
     * DeepFace keeps aspect ratio, resizes with linear interpolation, and black-pads the
     * shorter axis. V6.32.0 mirrors that geometry before the existing SFace tensor pack.
     */
    public static Prepared prepareAlignedCrop(BufferedImage alignedFace,
                                              int sourceWidth,
                                              int sourceHeight,
                                              KAIHaarFaceDetector.Detection face) {
        if (alignedFace == null || alignedFace.getWidth() <= 0 || alignedFace.getHeight() <= 0) {
            throw new IllegalArgumentException("aligned face crop required");
        }
        BufferedImage input112 = resizeWithPadding(alignedFace, 112, 112);
        return new Prepared(KAISFacePreprocessor.packAligned(input112),
                Mode.HAAR_FACE_EYE_ALIGNED_PROJECTED, sourceWidth, sourceHeight, face);
    }

    static BufferedImage resizeWithPadding(BufferedImage src, int targetWidth, int targetHeight) {
        double factor0 = targetHeight / (double) src.getHeight();
        double factor1 = targetWidth / (double) src.getWidth();
        double factor = Math.min(factor0, factor1);
        int newWidth = Math.max(1, (int) (src.getWidth() * factor));
        int newHeight = Math.max(1, (int) (src.getHeight() * factor));

        BufferedImage resized = new BufferedImage(newWidth, newHeight, BufferedImage.TYPE_INT_RGB);
        Graphics2D rg = resized.createGraphics();
        try {
            rg.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            rg.drawImage(src, 0, 0, newWidth, newHeight, null);
        } finally {
            rg.dispose();
        }

        BufferedImage out = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_INT_RGB);
        int diffX = targetWidth - newWidth;
        int diffY = targetHeight - newHeight;
        int startX = diffX / 2;
        int startY = diffY / 2;
        Graphics2D g = out.createGraphics();
        try {
            g.drawImage(resized, startX, startY, null);
        } finally {
            g.dispose();
        }
        return out;
    }

    private static BufferedImage resizeCrop(BufferedImage i, int sx, int sy, int ex, int ey) {
        BufferedImage o = new BufferedImage(112, 112, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = o.createGraphics();
        try {
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(i, 0, 0, 112, 112, sx, sy, ex, ey, null);
        } finally {
            g.dispose();
        }
        return o;
    }
}
