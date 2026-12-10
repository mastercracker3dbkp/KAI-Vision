package cl.mc3d.kai.ocr;

import java.awt.image.BufferedImage;

/** Pluggable OCR backend contract used by KAI consumers. */
public interface KAIOcrBackend {
    String id();
    Status status();
    KAIOcrResult recognize(BufferedImage image, KAIOcrProfile profile);

    record Status(boolean configured, boolean runtimeReady, String detail) {
        public Status {
            detail = detail == null ? "" : detail;
        }
    }
}
