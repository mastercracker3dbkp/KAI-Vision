package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import javax.imageio.ImageIO;

/**
 * OpenCV FaceRecognizerSF-compatible 5-landmark alignment and input packing.
 * Output is 1x3x112x112 RGB float with raw 0..255 values, matching
 * blobFromImage(aligned, 1, 112x112, mean=0, swapRB=true, crop=false).
 */
public final class KAISFacePreprocessor {
    public static final int INPUT_WIDTH = 112;
    public static final int INPUT_HEIGHT = 112;

    // OpenCV FaceRecognizerSF canonical SFace landmarks.
    public static final float[][] DESTINATION = {
        {38.2946f, 51.6963f},
        {73.5318f, 51.5014f},
        {56.0252f, 71.7366f},
        {41.5493f, 92.3655f},
        {70.7299f, 92.2041f}
    };

    private KAISFacePreprocessor() { }

    public static KAIFaceTensor alignAndPack(Path imagePath, KAISFaceLandmarks5 landmarks) {
        if (imagePath == null || !Files.isRegularFile(imagePath)) {
            throw new IllegalArgumentException("image file not found: " + imagePath);
        }
        try {
            BufferedImage image = ImageIO.read(imagePath.toFile());
            if (image == null) throw new IllegalArgumentException("unsupported/corrupt image: " + imagePath);
            return alignAndPack(image, landmarks);
        } catch (IOException e) {
            throw new IllegalStateException("unable to decode image: " + imagePath, e);
        }
    }

    public static KAIFaceTensor alignAndPack(BufferedImage image, KAISFaceLandmarks5 landmarks) {
        if (image == null || landmarks == null) throw new IllegalArgumentException("image/landmarks required");
        double[] forward = similarityTransform(landmarks.points(), DESTINATION);
        double[] inverse = invertAffine(forward);
        float[] chw = new float[3 * INPUT_WIDTH * INPUT_HEIGHT];
        int plane = INPUT_WIDTH * INPUT_HEIGHT;
        for (int y = 0; y < INPUT_HEIGHT; y++) {
            for (int x = 0; x < INPUT_WIDTH; x++) {
                double sx = inverse[0] * x + inverse[1] * y + inverse[2];
                double sy = inverse[3] * x + inverse[4] * y + inverse[5];
                int rgb = bilinearRgb(image, sx, sy);
                int i = y * INPUT_WIDTH + x;
                chw[i] = (rgb >>> 16) & 0xff;          // R
                chw[plane + i] = (rgb >>> 8) & 0xff;  // G
                chw[2 * plane + i] = rgb & 0xff;      // B
            }
        }
        return new KAIFaceTensor(3, INPUT_HEIGHT, INPUT_WIDTH, chw);
    }

    /** Pack an already-aligned 112x112 image, preserving OpenCV SFace input semantics. */
    public static KAIFaceTensor packAligned(BufferedImage aligned) {
        if (aligned == null || aligned.getWidth() != INPUT_WIDTH || aligned.getHeight() != INPUT_HEIGHT) {
            throw new IllegalArgumentException("SFace aligned input must be 112x112");
        }
        float[] chw = new float[3 * INPUT_WIDTH * INPUT_HEIGHT];
        int plane = INPUT_WIDTH * INPUT_HEIGHT;
        for (int y = 0; y < INPUT_HEIGHT; y++) for (int x = 0; x < INPUT_WIDTH; x++) {
            int rgb = aligned.getRGB(x, y);
            int i = y * INPUT_WIDTH + x;
            chw[i] = (rgb >>> 16) & 0xff;
            chw[plane + i] = (rgb >>> 8) & 0xff;
            chw[2 * plane + i] = rgb & 0xff;
        }
        return new KAIFaceTensor(3, INPUT_HEIGHT, INPUT_WIDTH, chw);
    }

    /**
     * Closed-form 2-D similarity least squares (src -> dst). For the normal
     * non-reflected face-landmark case this is equivalent to the Umeyama
     * transform used by OpenCV FaceRecognizerSF.
     */
    public static double[] similarityTransform(float[][] src, float[][] dst) {
        if (src == null || dst == null || src.length != 5 || dst.length != 5) {
            throw new IllegalArgumentException("SFace transform requires five source/destination points");
        }
        double sx = 0, sy = 0, dx = 0, dy = 0;
        for (int i = 0; i < 5; i++) {
            if (src[i] == null || dst[i] == null || src[i].length < 2 || dst[i].length < 2) {
                throw new IllegalArgumentException("invalid landmark point");
            }
            sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1];
        }
        sx /= 5.0; sy /= 5.0; dx /= 5.0; dy /= 5.0;
        double denom = 0.0, dot = 0.0, cross = 0.0;
        for (int i = 0; i < 5; i++) {
            double xs = src[i][0] - sx, ys = src[i][1] - sy;
            double xd = dst[i][0] - dx, yd = dst[i][1] - dy;
            denom += xs * xs + ys * ys;
            dot += xs * xd + ys * yd;
            cross += xs * yd - ys * xd;
        }
        if (!(denom > 1e-12)) throw new IllegalArgumentException("degenerate SFace landmarks");
        double a = dot / denom;
        double b = cross / denom;
        double tx = dx - a * sx + b * sy;
        double ty = dy - b * sx - a * sy;
        return new double[]{a, -b, tx, b, a, ty};
    }

    private static double[] invertAffine(double[] m) {
        double det = m[0] * m[4] - m[1] * m[3];
        if (Math.abs(det) < 1e-15) throw new IllegalArgumentException("singular SFace affine transform");
        double ia = m[4] / det, ib = -m[1] / det;
        double id = -m[3] / det, ie = m[0] / det;
        double ic = -(ia * m[2] + ib * m[5]);
        double iff = -(id * m[2] + ie * m[5]);
        return new double[]{ia, ib, ic, id, ie, iff};
    }

    /** OpenCV BORDER_CONSTANT default (zero) + bilinear interpolation. */
    private static int bilinearRgb(BufferedImage image, double x, double y) {
        int x0 = (int) Math.floor(x), y0 = (int) Math.floor(y);
        double fx = x - x0, fy = y - y0;
        double[] acc = new double[3];
        for (int dy = 0; dy <= 1; dy++) {
            int yy = y0 + dy;
            double wy = dy == 0 ? 1.0 - fy : fy;
            for (int dx = 0; dx <= 1; dx++) {
                int xx = x0 + dx;
                double wx = dx == 0 ? 1.0 - fx : fx;
                if (xx < 0 || yy < 0 || xx >= image.getWidth() || yy >= image.getHeight()) continue;
                int rgb = image.getRGB(xx, yy);
                double w = wx * wy;
                acc[0] += ((rgb >>> 16) & 0xff) * w;
                acc[1] += ((rgb >>> 8) & 0xff) * w;
                acc[2] += (rgb & 0xff) * w;
            }
        }
        int r = clamp255((int) Math.round(acc[0]));
        int g = clamp255((int) Math.round(acc[1]));
        int b = clamp255((int) Math.round(acc[2]));
        return (r << 16) | (g << 8) | b;
    }

    private static int clamp255(int v) { return Math.max(0, Math.min(255, v)); }
}
