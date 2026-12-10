package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.Objects;

/**
 * DeepFace-style eye alignment for the HAAR pipeline.
 *
 * V6.32.0 scope is intentionally narrow: given a face box and the eye pair selected
 * in V6.32.0, extract a 2x face-sized working image, rotate it about the working-image
 * center, project the original face box through the same rotation, and crop the projected
 * face. No detector, eye-pair selection, SFace math, threshold, or CUDA code lives here.
 *
 * The projection math follows DeepFace detection.project_facial_area. Rotation uses the
 * same angle convention as cv2.getRotationMatrix2D and a cubic kernel (A=-0.75) with
 * constant-black borders, matching OpenCV INTER_CUBIC semantics closely while remaining
 * dependency-free Java.
 */
public final class KAIHaarEyeAligner {
    public record ProjectedBox(int x1, int y1, int x2, int y2) {
        public int width() { return x2 - x1; }
        public int height() { return y2 - y1; }
    }

    public record Alignment(
            BufferedImage alignedFace,
            double angleDegrees,
            int subWidth,
            int subHeight,
            int relativeX,
            int relativeY,
            ProjectedBox projectedBox) {
        public Alignment {
            Objects.requireNonNull(alignedFace, "alignedFace");
            Objects.requireNonNull(projectedBox, "projectedBox");
        }
    }

    public Alignment align(BufferedImage image,
                           KAIHaarFaceDetector.Detection face,
                           KAIHaarEyePairSelector.EyePair pair) {
        Objects.requireNonNull(image, "image");
        Objects.requireNonNull(face, "face");
        Objects.requireNonNull(pair, "pair");
        validateFace(image, face);

        int relativeX = (int) (0.5 * face.width());
        int relativeY = (int) (0.5 * face.height());
        BufferedImage sub = extractSubImage(image, face, relativeX, relativeY);

        // Pair angle is observer image-left -> image-right. This is algebraically the same
        // angle DeepFace obtains from anatomical left_eye -> right_eye for the OpenCV backend.
        double angle = pair.angleDegrees();
        BufferedImage rotated = rotateOpenCvConvention(sub, angle);
        ProjectedBox box = projectFacialArea(
                relativeX,
                relativeY,
                relativeX + face.width(),
                relativeY + face.height(),
                angle,
                sub.getHeight(),
                sub.getWidth());

        if (box.width() <= 0 || box.height() <= 0) {
            throw new IllegalStateException("projected face box is empty: " + box);
        }
        BufferedImage crop = copyRegion(rotated, box.x1(), box.y1(), box.width(), box.height());
        return new Alignment(crop, angle, sub.getWidth(), sub.getHeight(),
                relativeX, relativeY, box);
    }

    static BufferedImage extractSubImage(BufferedImage image,
                                         KAIHaarFaceDetector.Detection face,
                                         int relativeX,
                                         int relativeY) {
        int outW = face.width() + 2 * relativeX;
        int outH = face.height() + 2 * relativeY;
        if (outW <= 0 || outH <= 0) throw new IllegalArgumentException("invalid expanded face size");
        BufferedImage out = new BufferedImage(outW, outH, BufferedImage.TYPE_INT_RGB);

        int x1 = face.x() - relativeX;
        int y1 = face.y() - relativeY;
        int x2 = face.x() + face.width() + relativeX;
        int y2 = face.y() + face.height() + relativeY;

        int srcX1 = Math.max(0, x1);
        int srcY1 = Math.max(0, y1);
        int srcX2 = Math.min(image.getWidth(), x2);
        int srcY2 = Math.min(image.getHeight(), y2);
        if (srcX2 <= srcX1 || srcY2 <= srcY1) return out;

        // Equivalent to DeepFace start_x=max(0, relative_x-x), start_y=...
        int dstX = Math.max(0, relativeX - face.x());
        int dstY = Math.max(0, relativeY - face.y());
        for (int sy = srcY1, dy = dstY; sy < srcY2; sy++, dy++) {
            for (int sx = srcX1, dx = dstX; sx < srcX2; sx++, dx++) {
                if (dx >= 0 && dy >= 0 && dx < outW && dy < outH) {
                    out.setRGB(dx, dy, image.getRGB(sx, sy));
                }
            }
        }
        return out;
    }

    static BufferedImage rotateOpenCvConvention(BufferedImage src, double angleDegrees) {
        int w = src.getWidth(), h = src.getHeight();
        if (w <= 0 || h <= 0) throw new IllegalArgumentException("empty image");
        if (Math.abs(angleDegrees) < 1e-12) return copyRegion(src, 0, 0, w, h);

        // cv2.getRotationMatrix2D(center=(w//2,h//2), angle, scale=1)
        double theta = Math.toRadians(angleDegrees);
        double alpha = Math.cos(theta);
        double beta = Math.sin(theta);
        double cx = w / 2; // integer division intentionally matches Python w // 2
        double cy = h / 2;
        double m00 = alpha;
        double m01 = beta;
        double m02 = (1.0 - alpha) * cx - beta * cy;
        double m10 = -beta;
        double m11 = alpha;
        double m12 = beta * cx + (1.0 - alpha) * cy;

        // warpAffine samples via the inverse transform unless WARP_INVERSE_MAP is set.
        double det = m00 * m11 - m01 * m10;
        if (Math.abs(det) < 1e-15) throw new IllegalStateException("singular rotation transform");
        double i00 = m11 / det;
        double i01 = -m01 / det;
        double i10 = -m10 / det;
        double i11 = m00 / det;
        double i02 = -(i00 * m02 + i01 * m12);
        double i12 = -(i10 * m02 + i11 * m12);

        BufferedImage dst = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                double sx = i00 * x + i01 * y + i02;
                double sy = i10 * x + i11 * y + i12;
                dst.setRGB(x, y, bicubicRgb(src, sx, sy));
            }
        }
        return dst;
    }

    static ProjectedBox projectFacialArea(int x1, int y1, int x2, int y2,
                                          double angleDegrees,
                                          int height,
                                          int width) {
        int direction = angleDegrees >= 0.0 ? 1 : -1;
        double normalized = Math.abs(angleDegrees) % 360.0;
        if (normalized == 0.0) {
            return new ProjectedBox(clamp(x1, 0, width), clamp(y1, 0, height),
                    clamp(x2, 0, width), clamp(y2, 0, height));
        }
        double a = Math.toRadians(normalized);
        double x = (x1 + x2) / 2.0 - width / 2.0;
        double y = (y1 + y2) / 2.0 - height / 2.0;
        double xNew = x * Math.cos(a) + y * direction * Math.sin(a);
        double yNew = -x * direction * Math.sin(a) + y * Math.cos(a);
        xNew += width / 2.0;
        yNew += height / 2.0;
        double halfW = (x2 - x1) / 2.0;
        double halfH = (y2 - y1) / 2.0;
        int rx1 = Math.max((int) (xNew - halfW), 0);
        int ry1 = Math.max((int) (yNew - halfH), 0);
        int rx2 = Math.min((int) (xNew + halfW), width);
        int ry2 = Math.min((int) (yNew + halfH), height);
        return new ProjectedBox(rx1, ry1, rx2, ry2);
    }

    private static int bicubicRgb(BufferedImage image, double x, double y) {
        int baseX = (int) Math.floor(x);
        int baseY = (int) Math.floor(y);
        double r = 0.0, g = 0.0, b = 0.0;
        for (int j = -1; j <= 2; j++) {
            int yy = baseY + j;
            double wy = cubicWeight(y - yy);
            if (wy == 0.0) continue;
            for (int i = -1; i <= 2; i++) {
                int xx = baseX + i;
                double wx = cubicWeight(x - xx);
                double weight = wx * wy;
                if (weight == 0.0 || xx < 0 || yy < 0 || xx >= image.getWidth() || yy >= image.getHeight()) continue;
                int rgb = image.getRGB(xx, yy);
                r += ((rgb >>> 16) & 0xff) * weight;
                g += ((rgb >>> 8) & 0xff) * weight;
                b += (rgb & 0xff) * weight;
            }
        }
        int ir = clamp255((int) Math.round(r));
        int ig = clamp255((int) Math.round(g));
        int ib = clamp255((int) Math.round(b));
        return (ir << 16) | (ig << 8) | ib;
    }

    // OpenCV INTER_CUBIC coefficient.
    private static double cubicWeight(double x) {
        final double A = -0.75;
        x = Math.abs(x);
        if (x <= 1.0) return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
        if (x < 2.0) return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
        return 0.0;
    }

    private static BufferedImage copyRegion(BufferedImage src, int x, int y, int w, int h) {
        BufferedImage out = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        for (int yy = 0; yy < h; yy++) {
            for (int xx = 0; xx < w; xx++) out.setRGB(xx, yy, src.getRGB(x + xx, y + yy));
        }
        return out;
    }

    private static void validateFace(BufferedImage image, KAIHaarFaceDetector.Detection face) {
        if (face.width() <= 0 || face.height() <= 0) throw new IllegalArgumentException("invalid face box " + face);
        if (face.x() >= image.getWidth() || face.y() >= image.getHeight()
                || face.x() + face.width() <= 0 || face.y() + face.height() <= 0) {
            throw new IllegalArgumentException("face box outside image " + face);
        }
    }

    private static int clamp(int v, int lo, int hi) { return Math.max(lo, Math.min(hi, v)); }
    private static int clamp255(int v) { return Math.max(0, Math.min(255, v)); }
}
