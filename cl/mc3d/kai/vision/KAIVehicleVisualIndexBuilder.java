package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIVideoFrameDecoder;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/** V6.32.0 Probe-independent persistent Vehicle Visual Index builder. */
public final class KAIVehicleVisualIndexBuilder {

    public record Config(int decoderIntervalMs,
                         int maxDecodedFrames,
                         KAIVehicleTracker.Config trackerConfig,
                         int maxTrackBoxes,
                         KAIVehicleVideoSearchEngine.TimeRange relativeTimeRange,
                         String zoneFilter,
                         boolean continueOnSourceError) {
        public Config {
            decoderIntervalMs = Math.max(20, decoderIntervalMs);
            maxDecodedFrames = Math.max(0, maxDecodedFrames);
            trackerConfig = trackerConfig == null ? KAIVehicleTracker.Config.defaults() : trackerConfig;
            maxTrackBoxes = Math.max(1, maxTrackBoxes);
            relativeTimeRange = relativeTimeRange == null ? KAIVehicleVideoSearchEngine.TimeRange.full() : relativeTimeRange;
            zoneFilter = zoneFilter == null ? "" : zoneFilter.trim();
        }
        public static Config defaults() {
            return new Config(
                    Math.max(20, Integer.getInteger("kai.vehicle.index.decoderIntervalMs", 250)),
                    Math.max(0, Integer.getInteger("kai.vehicle.index.maxDecodedFrames", 0)),
                    KAIVehicleTracker.Config.defaults(),
                    Math.max(1, Integer.getInteger("kai.vehicle.index.maxTrackBoxes", 1000)),
                    KAIVehicleVideoSearchEngine.TimeRange.full(),
                    System.getProperty("kai.vehicle.index.zone", ""),
                    Boolean.parseBoolean(System.getProperty("kai.vehicle.index.continueOnSourceError", "true")));
        }
    }

    public record SourceError(KAIVehicleZoneSearchEngine.CameraSource source, String errorType, String message) {
        public SourceError {
            Objects.requireNonNull(source, "source");
            errorType = errorType == null || errorType.isBlank() ? "ERROR" : errorType;
            message = message == null ? "" : message;
        }
    }

    public record BuildResult(KAIVehicleVisualIndex.Index index,
                              int requestedSources,
                              int indexedSources,
                              int failedSources,
                              int skippedByZoneFilter,
                              int decodedFrames,
                              int framesWithVehicles,
                              int detectedVehicles,
                              int embeddedVehicles,
                              int tracks,
                              long storedBoxes,
                              long truncatedBoxes,
                              double detectorMs,
                              double reIdMs,
                              double elapsedMs,
                              List<SourceError> sourceErrors) {
        public BuildResult {
            Objects.requireNonNull(index, "index");
            sourceErrors = sourceErrors == null ? List.of() : List.copyOf(sourceErrors);
        }
    }

    @FunctionalInterface
    interface EmbeddingProvider {
        KAIVehicleReIdModel.Embedding embed(BufferedImage image);
    }

    private static final class TrackAccumulator {
        final KAIVehicleZoneSearchEngine.CameraSource source;
        final long trackId;
        final ArrayList<KAIVehicleVisualIndex.TimedBox> boxes = new ArrayList<>();
        float[] embeddingSum;
        long firstSeenUs = Long.MAX_VALUE;
        long lastSeenUs = Long.MIN_VALUE;
        int observations;
        int truncatedBoxes;
        int bestClassId = -1;
        String bestClassName = "unknown";
        float bestDetectorConfidence = -Float.MAX_VALUE;

        TrackAccumulator(KAIVehicleZoneSearchEngine.CameraSource source, long trackId) {
            this.source = source; this.trackId = trackId;
        }

        void accept(long timestampUs, KAIVehicleDetection detection, float[] embedding, int maxTrackBoxes) {
            if (embeddingSum == null) embeddingSum = new float[embedding.length];
            if (embedding.length != embeddingSum.length) throw new IllegalArgumentException("Vehicle Re-ID embedding dimension changed while indexing");
            for (int i = 0; i < embedding.length; i++) embeddingSum[i] += embedding[i];
            observations++;
            firstSeenUs = Math.min(firstSeenUs, timestampUs);
            lastSeenUs = Math.max(lastSeenUs, timestampUs);
            if (detection.confidence() > bestDetectorConfidence) {
                bestDetectorConfidence = detection.confidence();
                bestClassId = detection.classId();
                bestClassName = detection.className();
            }
            KAIVehicleVisualIndex.TimedBox box = new KAIVehicleVisualIndex.TimedBox(timestampUs,
                    detection.x(), detection.y(), detection.width(), detection.height(), detection.confidence(),
                    detection.classId(), detection.className());
            if (boxes.size() < maxTrackBoxes) boxes.add(box);
            else {
                // Preserve the first observation and a recent tail.
                if (maxTrackBoxes == 1) boxes.set(0, box);
                else {
                    boxes.remove(1);
                    boxes.add(box);
                }
                truncatedBoxes++;
            }
        }

        KAIVehicleVisualIndex.Entry finish() throws IOException {
            if (embeddingSum == null || observations == 0) throw new IllegalStateException("empty visual-index track");
            KAIVehicleVisualIndex.normalizeInPlace(embeddingSum);
            Path video = source.video();
            long size = Files.isRegularFile(video) ? Files.size(video) : -1L;
            long mtime = Files.isRegularFile(video) ? Files.getLastModifiedTime(video).toMillis() : -1L;
            return new KAIVehicleVisualIndex.Entry(source.zoneId(), source.cameraId(), video, size, mtime,
                    source.startedAt(), trackId, firstSeenUs, lastSeenUs, observations,
                    bestClassId, bestClassName, bestDetectorConfidence, embeddingSum, boxes);
        }
    }

    private final KAIVehicleDetector detector;
    private final EmbeddingProvider embedder;
    private final KAIVideoFrameDecoder decoder;
    private final String reIdModelSha256;
    private final String reIdProfile;

    public KAIVehicleVisualIndexBuilder(KAIVehicleDetector detector,
                                        KAIVehicleReIdModel reIdModel,
                                        KAIVideoFrameDecoder decoder) throws IOException {
        this(detector, reIdModel::embed, decoder,
                KAIVehicleVisualIndex.sha256(Objects.requireNonNull(reIdModel, "reIdModel").path()),
                reIdModel.summary());
    }

    KAIVehicleVisualIndexBuilder(KAIVehicleDetector detector,
                                 EmbeddingProvider embedder,
                                 KAIVideoFrameDecoder decoder,
                                 String reIdModelSha256,
                                 String reIdProfile) {
        this.detector = Objects.requireNonNull(detector, "detector");
        this.embedder = Objects.requireNonNull(embedder, "embedder");
        this.decoder = Objects.requireNonNull(decoder, "decoder");
        this.reIdModelSha256 = Objects.requireNonNull(reIdModelSha256, "reIdModelSha256");
        this.reIdProfile = reIdProfile == null ? "" : reIdProfile;
    }

    public BuildResult build(List<KAIVehicleZoneSearchEngine.CameraSource> sources, Config config) throws Exception {
        sources = sources == null ? List.of() : List.copyOf(sources);
        config = config == null ? Config.defaults() : config;
        final Config cfg = config;
        long all0 = System.nanoTime();
        ArrayList<KAIVehicleVisualIndex.Entry> entries = new ArrayList<>();
        ArrayList<SourceError> errors = new ArrayList<>();
        int indexedSources = 0, skipped = 0, decodedFrames = 0, framesWithVehicles = 0;
        int detectedVehicles = 0, embeddedVehicles = 0;
        long storedBoxes = 0L, truncatedBoxes = 0L;
        double detectorMs = 0.0, reIdMs = 0.0;
        int embeddingDimensions = -1;

        for (KAIVehicleZoneSearchEngine.CameraSource source : sources) {
            if (!cfg.zoneFilter().isBlank() && !source.zoneId().equalsIgnoreCase(cfg.zoneFilter())) { skipped++; continue; }
            try {
                final KAIVideoFrameDecoder.VideoInfo info = decoder.probe(source.video());
                final KAIVehicleVideoSearchEngine.TimeRange range = cfg.relativeTimeRange().clampTo(info.durationUs());
                final KAIVehicleTracker tracker = new KAIVehicleTracker(cfg.trackerConfig());
                final Map<Long, TrackAccumulator> tracks = new LinkedHashMap<>();
                final int[] localFrames = {0}, localFramesVehicles = {0}, localDetected = {0}, localEmbedded = {0};
                final double[] localDetectorMs = {0.0}, localReIdMs = {0.0};
                final int[] localDims = {-1};

                decoder.decode(source.video(), new KAIVideoFrameDecoder.DecodeRequest(
                                cfg.decoderIntervalMs() * 1000L, cfg.maxDecodedFrames(), range.startUs(), range.endUs()),
                        frame -> {
                            if (frame.timestampUs() < range.startUs()) return true;
                            if (range.hasEnd() && frame.timestampUs() >= range.endUs()) return false;
                            localFrames[0]++;
                            KAIVehicleDetector.Result dr = detector.detect(frame.image());
                            localDetectorMs[0] += dr.totalMs();
                            localDetected[0] += dr.detections().size();
                            if (!dr.detections().isEmpty()) localFramesVehicles[0]++;
                            KAIVehicleTracker.Update update = tracker.update(frame.timestampUs(), dr.detections());
                            IdentityHashMap<KAIVehicleDetection, KAIVehicleTracker.Observation> byDetection = new IdentityHashMap<>();
                            for (KAIVehicleTracker.Observation o : update.observations()) byDetection.put(o.detection(), o);
                            for (KAIVehicleDetection d : dr.detections()) {
                                KAIVehicleTracker.Observation observation = byDetection.get(d);
                                if (observation == null) continue;
                                BufferedImage crop = KAIVehicleImageSearchEngine.crop(frame.image(), d,
                                        Float.parseFloat(System.getProperty("kai.vehicle.search.cropPadding", "0.05")));
                                long rt = System.nanoTime();
                                KAIVehicleReIdModel.Embedding embedding = embedder.embed(crop);
                                localReIdMs[0] += (System.nanoTime() - rt) / 1e6;
                                localEmbedded[0]++;
                                float[] vector = embedding.vector();
                                if (localDims[0] < 0) localDims[0] = vector.length;
                                else if (localDims[0] != vector.length) throw new IllegalArgumentException("Vehicle Re-ID embedding dimension changed in source " + source.sourceKey());
                                tracks.computeIfAbsent(observation.trackId(), id -> new TrackAccumulator(source, id))
                                        .accept(frame.timestampUs(), d, vector, cfg.maxTrackBoxes());
                            }
                            return true;
                        });

                for (TrackAccumulator acc : tracks.values()) {
                    KAIVehicleVisualIndex.Entry e = acc.finish();
                    if (embeddingDimensions < 0) embeddingDimensions = e.embedding().length;
                    else if (embeddingDimensions != e.embedding().length) throw new IllegalArgumentException("Vehicle Re-ID embedding dimensions differ across camera sources");
                    entries.add(e);
                    storedBoxes += e.boxes().size();
                    truncatedBoxes += acc.truncatedBoxes;
                }
                indexedSources++;
                decodedFrames += localFrames[0];
                framesWithVehicles += localFramesVehicles[0];
                detectedVehicles += localDetected[0];
                embeddedVehicles += localEmbedded[0];
                detectorMs += localDetectorMs[0];
                reIdMs += localReIdMs[0];
            } catch (Exception ex) {
                errors.add(new SourceError(source, ex.getClass().getSimpleName(), String.valueOf(ex.getMessage())));
                if (!cfg.continueOnSourceError()) throw ex;
            }
        }

        if (embeddingDimensions <= 0) {
            throw new IllegalStateException("Visual Index contains no vehicle embeddings; no index file was produced");
        }
        KAIVehicleVisualIndex.Metadata metadata = new KAIVehicleVisualIndex.Metadata(
                KAIVehicleVisualIndex.FORMAT_VERSION, KAIVehicleVisualIndex.BUILD, Instant.now(), embeddingDimensions,
                indexedSources, reIdModelSha256, reIdProfile);
        KAIVehicleVisualIndex.Index index = new KAIVehicleVisualIndex.Index(metadata, entries);
        return new BuildResult(index, sources.size(), indexedSources, errors.size(), skipped, decodedFrames,
                framesWithVehicles, detectedVehicles, embeddedVehicles, entries.size(), storedBoxes, truncatedBoxes,
                detectorMs, reIdMs, (System.nanoTime() - all0) / 1e6, errors);
    }
}
