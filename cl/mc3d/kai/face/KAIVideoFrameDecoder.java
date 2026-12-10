package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.nio.file.Path;

/**
 * V6.32.0 timestamp-preserving decoded-video-frame contract with optional timeslot bounds.
 *
 * <p>The face stack depends only on this Java contract. Concrete video decoding
 * backends may be replaced without changing detection, SFace or tracking code.</p>
 */
public interface KAIVideoFrameDecoder {

    record VideoInfo(Path source,
                     int width,
                     int height,
                     long durationUs,
                     double averageFps,
                     long reportedFrames,
                     String format,
                     String backend) {
        public VideoInfo {
            if (source == null) throw new IllegalArgumentException("source required");
            width = Math.max(0, width);
            height = Math.max(0, height);
            durationUs = Math.max(0L, durationUs);
            averageFps = Math.max(0.0, averageFps);
            reportedFrames = Math.max(-1L, reportedFrames);
            format = format == null ? "" : format;
            backend = backend == null ? "UNKNOWN" : backend;
        }
    }

    record DecodeRequest(long minimumIntervalUs,
                         int maxFrames,
                         long startTimestampUs,
                         long endTimestampUs) {
        public DecodeRequest {
            minimumIntervalUs = Math.max(1_000L, minimumIntervalUs);
            maxFrames = Math.max(0, maxFrames);
            startTimestampUs = Math.max(0L, startTimestampUs);
            if (endTimestampUs >= 0L && endTimestampUs <= startTimestampUs) {
                throw new IllegalArgumentException("endTimestampUs must be greater than startTimestampUs");
            }
        }

        /** Backward-compatible full-video request. */
        public DecodeRequest(long minimumIntervalUs, int maxFrames) {
            this(minimumIntervalUs, maxFrames, 0L, -1L);
        }

        public boolean boundedStart() { return startTimestampUs > 0L; }
        public boolean boundedEnd() { return endTimestampUs >= 0L; }
    }

    record Frame(long sequence,
                 long pts,
                 long timestampUs,
                 BufferedImage image) {
        public Frame {
            if (sequence < 0) throw new IllegalArgumentException("sequence must be >= 0");
            if (image == null) throw new IllegalArgumentException("frame image required");
        }
    }

    record DecodeStats(VideoInfo info,
                       int emittedFrames,
                       long firstTimestampUs,
                       long lastTimestampUs,
                       boolean consumerStopped,
                       double elapsedMs) {
        public DecodeStats {
            if (info == null) throw new IllegalArgumentException("video info required");
            emittedFrames = Math.max(0, emittedFrames);
        }
    }

    @FunctionalInterface
    interface FrameConsumer {
        /** Return false to stop decoding early. */
        boolean onFrame(Frame frame) throws Exception;
    }

    String backendId();

    VideoInfo probe(Path source) throws Exception;

    DecodeStats decode(Path source, DecodeRequest request, FrameConsumer consumer) throws Exception;
}
