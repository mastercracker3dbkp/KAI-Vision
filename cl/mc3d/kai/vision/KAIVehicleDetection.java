package cl.mc3d.kai.vision;

/** One vehicle/object detection in coordinates of the original Target image. */
public record KAIVehicleDetection(
        int x,
        int y,
        int width,
        int height,
        float confidence,
        int classId,
        String className) {
    public KAIVehicleDetection {
        if (x < 0 || y < 0 || width <= 0 || height <= 0) throw new IllegalArgumentException("invalid bbox");
        if (!Float.isFinite(confidence) || confidence < 0f || confidence > 1.0001f) throw new IllegalArgumentException("invalid confidence");
        className = className == null || className.isBlank() ? "class-" + classId : className;
    }
    public int x2() { return x + width; }
    public int y2() { return y + height; }
}
