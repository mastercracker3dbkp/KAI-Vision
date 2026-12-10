package cl.mc3d.kai.face;

/** Five SFace/OpenCV landmarks: left eye, right eye, nose, left mouth, right mouth. */
public record KAISFaceLandmarks5(
        float leftEyeX, float leftEyeY,
        float rightEyeX, float rightEyeY,
        float noseX, float noseY,
        float leftMouthX, float leftMouthY,
        float rightMouthX, float rightMouthY) {

    public float[][] points() {
        return new float[][]{
            {leftEyeX, leftEyeY}, {rightEyeX, rightEyeY}, {noseX, noseY},
            {leftMouthX, leftMouthY}, {rightMouthX, rightMouthY}
        };
    }

    public static KAISFaceLandmarks5 fromOpenCvFaceRow(float[] row) {
        if (row == null || row.length < 14) {
            throw new IllegalArgumentException("OpenCV face row must contain bbox + 5 landmarks");
        }
        return new KAISFaceLandmarks5(
                row[4], row[5], row[6], row[7], row[8], row[9],
                row[10], row[11], row[12], row[13]);
    }
}
