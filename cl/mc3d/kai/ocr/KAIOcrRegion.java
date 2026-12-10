package cl.mc3d.kai.ocr;

import java.awt.Polygon;
import java.util.Arrays;
import java.util.Objects;

/** One recognized text region in source-image coordinates. */
public record KAIOcrRegion(
        Polygon polygon,
        String text,
        float confidence,
        int orientationDegrees,
        float[] characterConfidence) {

    public KAIOcrRegion {
        Objects.requireNonNull(polygon, "polygon");
        text = text == null ? "" : text;
        if (!Float.isFinite(confidence)) confidence = 0.0f;
        confidence = Math.max(0.0f, Math.min(1.0f, confidence));
        characterConfidence = characterConfidence == null
                ? new float[0]
                : characterConfidence.clone();
    }

    @Override
    public float[] characterConfidence() {
        return characterConfidence.clone();
    }

    @Override
    public String toString() {
        return "KAIOcrRegion{text='" + text + "', confidence=" + confidence
                + ", orientation=" + orientationDegrees
                + ", chars=" + Arrays.toString(characterConfidence) + "}";
    }
}
