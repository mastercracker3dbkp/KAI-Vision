package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.util.Objects;

/** Neural-first detector with deterministic Haar failover. */
public final class KAIAutoFaceDetector implements KAIFaceDetector {
    private final KAIFaceDetector primary;
    private final KAIFaceDetector fallback;
    private volatile boolean primaryRejected;
    private volatile String rejectionReason = "";

    public KAIAutoFaceDetector(KAIFaceDetector primary, KAIFaceDetector fallback) {
        this.primary = Objects.requireNonNull(primary, "primary");
        this.fallback = Objects.requireNonNull(fallback, "fallback");
    }

    @Override public String backendId() {
        return primaryRejected ? "AUTO["+primary.backendId()+" REJECTED -> "+fallback.backendId()+"]"
                : "AUTO["+primary.backendId()+" -> "+fallback.backendId()+"]";
    }

    @Override
    public DetectionBatch detectFaces(BufferedImage image) {
        if (!primaryRejected) {
            try { return primary.detectFaces(image); }
            catch (Throwable t) {
                primaryRejected = true;
                rejectionReason = oneLine(t);
                System.out.println("[KAI-FACE-DETECTOR] neuralRejected=true fallback="+fallback.backendId()+" reason="+rejectionReason);
            }
        }
        DetectionBatch b = fallback.detectFaces(image);
        return new DetectionBatch(b.detections(), "AUTO_FAILOVER/"+b.backend(), b.sourceWidth(), b.sourceHeight(),
                b.detectorMs(), b.duplicatesSuppressed(), b.scalePolicy()+" primaryRejected="+primary.backendId()+" reason="+rejectionReason);
    }

    private static String oneLine(Throwable t) {
        Throwable r=t; while(r.getCause()!=null)r=r.getCause();
        return (r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');
    }
}
