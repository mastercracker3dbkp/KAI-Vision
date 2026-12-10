package cl.mc3d.kai.vision;

import cl.mc3d.kai.face.KAIVideoFrameDecoder;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.time.OffsetDateTime;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.PriorityQueue;
import java.util.Set;

/**
 * V6.32.0 Multi-camera / Zone Vehicle Search.
 *
 * <p>One Vehicle Probe is evaluated against multiple camera videos. Every source keeps its own
 * camera-local trackId; cross-camera identity fusion is intentionally NOT performed here. Instead,
 * a stable cameraTrackKey (zone/camera/track) is returned. Optional source start timestamps map
 * source PTS to absolute observedAt instants and prepare the next spatio-temporal iteration.</p>
 */
public final class KAIVehicleZoneSearchEngine {

    public record CameraSource(String zoneId,
                               String cameraId,
                               Path video,
                               Instant startedAt,
                               Double latitude,
                               Double longitude) {
        public CameraSource {
            zoneId = normalizeId(zoneId, "zoneId");
            cameraId = normalizeId(cameraId, "cameraId");
            video = Objects.requireNonNull(video, "video").toAbsolutePath().normalize();
            if ((latitude == null) != (longitude == null))
                throw new IllegalArgumentException("camera latitude/longitude must both be present or both be blank");
            if (latitude != null && (!Double.isFinite(latitude) || latitude < -90.0 || latitude > 90.0))
                throw new IllegalArgumentException("invalid camera latitude " + latitude);
            if (longitude != null && (!Double.isFinite(longitude) || longitude < -180.0 || longitude > 180.0))
                throw new IllegalArgumentException("invalid camera longitude " + longitude);
        }
        public CameraSource(String zoneId, String cameraId, Path video, Instant startedAt) {
            this(zoneId, cameraId, video, startedAt, null, null);
        }
        public boolean hasLocation() { return latitude != null && longitude != null; }
        public String sourceKey() { return zoneId + "/" + cameraId + "@" + video; }
    }

    public record Manifest(Path source, List<CameraSource> cameras) {
        public Manifest {
            source = source == null ? null : source.toAbsolutePath().normalize();
            cameras = cameras == null ? List.of() : List.copyOf(cameras);
        }
    }

    public record Config(KAIVehicleVideoSearchEngine.Config videoConfig,
                         KAIVehicleVideoSearchEngine.TimeRange relativeTimeRange,
                         String zoneFilter,
                         int maxGlobalHits,
                         int maxGlobalTracks,
                         boolean continueOnSourceError) {
        public Config {
            videoConfig = videoConfig == null ? KAIVehicleVideoSearchEngine.Config.defaults() : videoConfig;
            relativeTimeRange = relativeTimeRange == null ? KAIVehicleVideoSearchEngine.TimeRange.full() : relativeTimeRange;
            zoneFilter = zoneFilter == null ? "" : zoneFilter.trim();
            maxGlobalHits = Math.max(1, maxGlobalHits);
            maxGlobalTracks = Math.max(1, maxGlobalTracks);
        }
        public Config(KAIVehicleVideoSearchEngine.Config videoConfig,
                      KAIVehicleVideoSearchEngine.TimeRange relativeTimeRange,
                      String zoneFilter, int maxGlobalHits, int maxGlobalTracks) {
            this(videoConfig, relativeTimeRange, zoneFilter, maxGlobalHits, maxGlobalTracks, true);
        }
        public static Config defaults() {
            return new Config(
                    KAIVehicleVideoSearchEngine.Config.defaults(),
                    KAIVehicleVideoSearchEngine.TimeRange.full(),
                    System.getProperty("kai.vehicle.zone.id", ""),
                    Math.max(1, Integer.getInteger("kai.vehicle.zone.maxGlobalHits", 2000)),
                    Math.max(1, Integer.getInteger("kai.vehicle.zone.maxGlobalTracks", 1000)),
                    Boolean.parseBoolean(System.getProperty("kai.vehicle.zone.continueOnSourceError", "true")));
        }
    }

    public record SourceResult(CameraSource source,
                               KAIVehicleVideoSearchEngine.VideoResult videoResult) {
        public SourceResult {
            Objects.requireNonNull(source, "source");
            Objects.requireNonNull(videoResult, "videoResult");
        }
    }


    public record SourceError(CameraSource source, String errorType, String message) {
        public SourceError {
            Objects.requireNonNull(source, "source");
            errorType = errorType == null || errorType.isBlank() ? "ERROR" : errorType;
            message = message == null ? "" : message;
        }
    }

    public record ZoneHit(int globalRank,
                          String zoneId,
                          String cameraId,
                          String cameraTrackKey,
                          Path source,
                          Instant observedAt,
                          KAIVehicleVideoSearchEngine.VideoHit videoHit) {
        public ZoneHit {
            zoneId = normalizeId(zoneId, "zoneId");
            cameraId = normalizeId(cameraId, "cameraId");
            source = Objects.requireNonNull(source, "source").toAbsolutePath().normalize();
            Objects.requireNonNull(videoHit, "videoHit");
            cameraTrackKey = cameraTrackKey == null ? KAIVehicleZoneSearchEngine.cameraTrackKey(zoneId, cameraId, videoHit.trackId()) : cameraTrackKey;
        }
        public String observedAtText() { return observedAt == null ? "-" : observedAt.toString(); }
    }

    public record ZoneTrack(int globalRank,
                            String zoneId,
                            String cameraId,
                            String cameraTrackKey,
                            Path source,
                            Instant firstObservedAt,
                            Instant lastObservedAt,
                            Instant bestObservedAt,
                            KAIVehicleVideoSearchEngine.TrackSummary track) {
        public ZoneTrack {
            zoneId = normalizeId(zoneId, "zoneId");
            cameraId = normalizeId(cameraId, "cameraId");
            source = Objects.requireNonNull(source, "source").toAbsolutePath().normalize();
            Objects.requireNonNull(track, "track");
            cameraTrackKey = cameraTrackKey == null ? KAIVehicleZoneSearchEngine.cameraTrackKey(zoneId, cameraId, track.trackId()) : cameraTrackKey;
        }
        public String firstObservedAtText() { return firstObservedAt == null ? "-" : firstObservedAt.toString(); }
        public String lastObservedAtText() { return lastObservedAt == null ? "-" : lastObservedAt.toString(); }
        public String bestObservedAtText() { return bestObservedAt == null ? "-" : bestObservedAt.toString(); }
    }

    public record Result(int requestedSources,
                         int searchedSources,
                         int failedSources,
                         int skippedByZoneFilter,
                         int zones,
                         int cameras,
                         long candidateObservations,
                         int uniqueCameraTracks,
                         int storedGlobalHits,
                         long truncatedGlobalHits,
                         int storedGlobalTracks,
                         long truncatedGlobalTracks,
                         float bestCosineSimilarity,
                         String bestZoneId,
                         String bestCameraId,
                         Instant bestObservedAt,
                         double elapsedMs,
                         Config config,
                         List<SourceResult> sources,
                         List<SourceError> sourceErrors,
                         List<ZoneHit> hits,
                         List<ZoneTrack> tracks) {
        public Result {
            Objects.requireNonNull(config, "config");
            sources = sources == null ? List.of() : List.copyOf(sources);
            sourceErrors = sourceErrors == null ? List.of() : List.copyOf(sourceErrors);
            hits = hits == null ? List.of() : List.copyOf(hits);
            tracks = tracks == null ? List.of() : List.copyOf(tracks);
        }
        public String bestObservedAtText() { return bestObservedAt == null ? "-" : bestObservedAt.toString(); }
    }

    @FunctionalInterface
    public interface VideoSearchProvider {
        KAIVehicleVideoSearchEngine.VideoResult search(KAIVehicleImageSearchEngine.Probe probe,
                                                        Path source,
                                                        KAIVehicleVideoSearchEngine.Config config,
                                                        KAIVehicleVideoSearchEngine.TimeRange timeRange) throws Exception;
    }

    private record HitCandidate(CameraSource source, KAIVehicleVideoSearchEngine.VideoHit hit) { }
    private record TrackCandidate(CameraSource source, KAIVehicleVideoSearchEngine.TrackSummary track) { }

    private final VideoSearchProvider provider;

    public KAIVehicleZoneSearchEngine(KAIVehicleImageSearchEngine imageSearch, KAIVideoFrameDecoder decoder) {
        Objects.requireNonNull(imageSearch, "imageSearch");
        Objects.requireNonNull(decoder, "decoder");
        KAIVehicleVideoSearchEngine videoEngine = new KAIVehicleVideoSearchEngine(imageSearch, decoder);
        this.provider = videoEngine::search;
    }

    public KAIVehicleZoneSearchEngine(VideoSearchProvider provider) {
        this.provider = Objects.requireNonNull(provider, "provider");
    }

    public Result search(KAIVehicleImageSearchEngine.Probe probe,
                         List<CameraSource> cameraSources,
                         Config config) throws Exception {
        Objects.requireNonNull(probe, "probe");
        cameraSources = cameraSources == null ? List.of() : List.copyOf(cameraSources);
        config = config == null ? Config.defaults() : config;
        final Config cfg = config;
        // To make the global top-K exact, each camera must retain at least K local hits.
        // Otherwise a camera-local hit ranked > video.maxStoredHits could still belong in the
        // cross-camera global top-K.
        KAIVehicleVideoSearchEngine.Config baseVideo = cfg.videoConfig();
        final KAIVehicleVideoSearchEngine.Config effectiveVideoConfig = new KAIVehicleVideoSearchEngine.Config(
                baseVideo.decoderIntervalMs(), baseVideo.maxDecodedFrames(),
                Math.max(baseVideo.maxStoredHits(), cfg.maxGlobalHits()),
                baseVideo.trackingEnabled(), baseVideo.trackerConfig(), baseVideo.maxTrackBoxes());
        final long started = System.nanoTime();

        Comparator<HitCandidate> weakestHitFirst = Comparator
                .comparingDouble((HitCandidate c) -> c.hit().hit().cosineSimilarity())
                .thenComparingDouble(c -> c.hit().hit().detection().confidence())
                .thenComparing(c -> c.source().sourceKey());
        PriorityQueue<HitCandidate> topHits = new PriorityQueue<>(Math.min(cfg.maxGlobalHits(), 1024), weakestHitFirst);

        Comparator<TrackCandidate> weakestTrackFirst = Comparator
                .comparingDouble((TrackCandidate c) -> c.track().bestCosineSimilarity())
                .thenComparingDouble(c -> c.track().bestDetectorConfidence())
                .thenComparing(c -> c.source().sourceKey());
        PriorityQueue<TrackCandidate> topTracks = new PriorityQueue<>(Math.min(cfg.maxGlobalTracks(), 1024), weakestTrackFirst);

        ArrayList<SourceResult> searched = new ArrayList<>();
        ArrayList<SourceError> sourceErrors = new ArrayList<>();
        LinkedHashSet<String> zones = new LinkedHashSet<>();
        LinkedHashSet<String> cameras = new LinkedHashSet<>();
        int skipped = 0;
        long candidates = 0L;
        long tracks = 0L;

        for (CameraSource source : cameraSources) {
            if (!matchesZone(source.zoneId(), cfg.zoneFilter())) {
                skipped++;
                continue;
            }
            zones.add(source.zoneId());
            cameras.add(source.zoneId() + "/" + source.cameraId());
            try {
                KAIVehicleVideoSearchEngine.VideoResult vr = provider.search(
                        probe, source.video(), effectiveVideoConfig, cfg.relativeTimeRange());
                searched.add(new SourceResult(source, vr));
                candidates += vr.candidateObservations();
                tracks += vr.uniqueTracks();

                for (KAIVehicleVideoSearchEngine.VideoHit hit : vr.hits()) {
                    offerBounded(topHits, new HitCandidate(source, hit), cfg.maxGlobalHits(), weakestHitFirst);
                }
                for (KAIVehicleVideoSearchEngine.TrackSummary track : vr.tracks()) {
                    offerBounded(topTracks, new TrackCandidate(source, track), cfg.maxGlobalTracks(), weakestTrackFirst);
                }
            } catch (Exception ex) {
                sourceErrors.add(new SourceError(source, ex.getClass().getSimpleName(), String.valueOf(ex.getMessage())));
                if (!cfg.continueOnSourceError()) throw ex;
            }
        }

        ArrayList<HitCandidate> hitOrder = new ArrayList<>(topHits);
        hitOrder.sort(Comparator
                .comparingDouble((HitCandidate c) -> c.hit().hit().cosineSimilarity()).reversed()
                .thenComparing(Comparator.comparingDouble((HitCandidate c) -> c.hit().hit().detection().confidence()).reversed())
                .thenComparing(c -> c.source().zoneId())
                .thenComparing(c -> c.source().cameraId())
                .thenComparingLong(c -> c.hit().timestampUs()));
        ArrayList<ZoneHit> rankedHits = new ArrayList<>(hitOrder.size());
        for (int i = 0; i < hitOrder.size(); i++) {
            HitCandidate c = hitOrder.get(i);
            rankedHits.add(new ZoneHit(i + 1, c.source().zoneId(), c.source().cameraId(),
                    cameraTrackKey(c.source().zoneId(), c.source().cameraId(), c.hit().trackId()),
                    c.source().video(), absoluteTime(c.source().startedAt(), c.hit().timestampUs()), c.hit()));
        }

        ArrayList<TrackCandidate> trackOrder = new ArrayList<>(topTracks);
        trackOrder.sort(Comparator
                .comparingDouble((TrackCandidate c) -> c.track().bestCosineSimilarity()).reversed()
                .thenComparingLong(c -> c.track().firstSeenUs())
                .thenComparing(c -> c.source().zoneId())
                .thenComparing(c -> c.source().cameraId()));
        ArrayList<ZoneTrack> rankedTracks = new ArrayList<>(trackOrder.size());
        for (int i = 0; i < trackOrder.size(); i++) {
            TrackCandidate c = trackOrder.get(i);
            KAIVehicleVideoSearchEngine.TrackSummary t = c.track();
            rankedTracks.add(new ZoneTrack(i + 1, c.source().zoneId(), c.source().cameraId(),
                    cameraTrackKey(c.source().zoneId(), c.source().cameraId(), t.trackId()), c.source().video(),
                    absoluteTime(c.source().startedAt(), t.firstSeenUs()),
                    absoluteTime(c.source().startedAt(), t.lastSeenUs()),
                    absoluteTime(c.source().startedAt(), t.bestTimestampUs()), t));
        }

        ZoneHit best = rankedHits.isEmpty() ? null : rankedHits.get(0);
        return new Result(cameraSources.size(), searched.size(), sourceErrors.size(), skipped, zones.size(), cameras.size(),
                candidates, (int)Math.min(Integer.MAX_VALUE, tracks), rankedHits.size(),
                Math.max(0L, candidates - rankedHits.size()), rankedTracks.size(),
                Math.max(0L, tracks - rankedTracks.size()),
                best == null ? Float.NaN : best.videoHit().hit().cosineSimilarity(),
                best == null ? "" : best.zoneId(), best == null ? "" : best.cameraId(),
                best == null ? null : best.observedAt(), (System.nanoTime() - started) / 1e6,
                cfg, searched, sourceErrors, rankedHits, rankedTracks);
    }

    public static Manifest loadManifest(Path manifestPath) throws IOException {
        Objects.requireNonNull(manifestPath, "manifestPath");
        Path abs = manifestPath.toAbsolutePath().normalize();
        long maxBytes = Math.max(1024L, Long.getLong("kai.vehicle.manifest.maxBytes", 16L * 1024L * 1024L));
        long size = Files.size(abs);
        if (size > maxBytes) throw new IllegalArgumentException("manifest exceeds kai.vehicle.manifest.maxBytes: size=" + size + " max=" + maxBytes);
        Path base = abs.getParent();
        List<String> lines = Files.readAllLines(abs, StandardCharsets.UTF_8);
        int maxSources = Math.max(1, Integer.getInteger("kai.vehicle.manifest.maxSources", 100_000));
        int maxLineChars = Math.max(256, Integer.getInteger("kai.vehicle.manifest.maxLineChars", 1_000_000));
        ArrayList<CameraSource> out = new ArrayList<>();
        LinkedHashSet<String> exactSourceKeys = new LinkedHashSet<>();
        boolean headerConsumed = false;
        for (int lineNo = 1; lineNo <= lines.size(); lineNo++) {
            String raw = lines.get(lineNo - 1);
            if (raw.length() > maxLineChars) throw new IllegalArgumentException("manifest line " + lineNo + " exceeds kai.vehicle.manifest.maxLineChars=" + maxLineChars);
            if (lineNo == 1 && !raw.isEmpty() && raw.charAt(0) == '\uFEFF') raw = raw.substring(1);
            String trimmed = raw.trim();
            if (trimmed.isEmpty() || trimmed.startsWith("#")) continue;
            List<String> cols = parseCsv(raw);
            if (!headerConsumed && looksLikeHeader(cols)) {
                headerConsumed = true;
                continue;
            }
            headerConsumed = true;
            if (cols.size() < 3 || cols.size() > 6 || cols.size() == 5) {
                throw new IllegalArgumentException("manifest line " + lineNo + " must have zoneId,cameraId,video[,startedAt[,latitude,longitude]]");
            }
            String zone = cols.get(0).trim();
            String camera = cols.get(1).trim();
            String videoText = cols.get(2).trim();
            if (videoText.isEmpty()) throw new IllegalArgumentException("manifest line " + lineNo + " video is blank");
            Path video = Path.of(videoText);
            if (!video.isAbsolute() && base != null) video = base.resolve(video);
            Instant startedAt = null;
            if (cols.size() >= 4 && !cols.get(3).trim().isEmpty()) {
                startedAt = parseInstant(cols.get(3).trim(), lineNo);
            }
            Double latitude = null, longitude = null;
            if (cols.size() == 6) {
                String latText = cols.get(4).trim(), lonText = cols.get(5).trim();
                if (latText.isEmpty() != lonText.isEmpty())
                    throw new IllegalArgumentException("manifest line " + lineNo + " latitude/longitude must both be present or both be blank");
                if (!latText.isEmpty()) {
                    try { latitude = Double.valueOf(latText); longitude = Double.valueOf(lonText); }
                    catch (NumberFormatException ex) { throw new IllegalArgumentException("manifest line " + lineNo + " invalid latitude/longitude"); }
                }
            }
            CameraSource parsed = new CameraSource(zone, camera, video, startedAt, latitude, longitude);
            String exactKey = parsed.zoneId() + "\u0000" + parsed.cameraId() + "\u0000" + parsed.video();
            if (!exactSourceKeys.add(exactKey))
                throw new IllegalArgumentException("manifest line " + lineNo + " duplicate source for " + parsed.zoneId() + "/" + parsed.cameraId() + " video=" + parsed.video());
            out.add(parsed);
            if (out.size() > maxSources)
                throw new IllegalArgumentException("manifest exceeds kai.vehicle.manifest.maxSources=" + maxSources);
        }
        if (out.isEmpty()) throw new IllegalArgumentException("manifest contains no camera sources");
        return new Manifest(abs, out);
    }

    private static boolean looksLikeHeader(List<String> cols) {
        if (cols.size() < 3) return false;
        return cols.get(0).trim().equalsIgnoreCase("zoneId")
                && cols.get(1).trim().equalsIgnoreCase("cameraId")
                && (cols.get(2).trim().equalsIgnoreCase("video") || cols.get(2).trim().equalsIgnoreCase("videoPath"));
    }

    private static Instant parseInstant(String text, int lineNo) {
        try { return Instant.parse(text); }
        catch (DateTimeParseException ignored) { }
        try { return OffsetDateTime.parse(text).toInstant(); }
        catch (DateTimeParseException ex) {
            throw new IllegalArgumentException("manifest line " + lineNo + " startedAt must be ISO-8601 with timezone, e.g. 2026-09-17T18:00:00-03:00");
        }
    }

    /** Minimal RFC4180-style parser: commas and doubled quotes inside quoted fields are supported. */
    static List<String> parseCsv(String line) {
        ArrayList<String> out = new ArrayList<>();
        StringBuilder cell = new StringBuilder();
        boolean quoted = false;
        for (int i = 0; i < line.length(); i++) {
            char ch = line.charAt(i);
            if (ch == '"') {
                if (quoted && i + 1 < line.length() && line.charAt(i + 1) == '"') {
                    cell.append('"'); i++;
                } else quoted = !quoted;
            } else if (ch == ',' && !quoted) {
                out.add(cell.toString()); cell.setLength(0);
            } else cell.append(ch);
        }
        if (quoted) throw new IllegalArgumentException("unterminated quoted CSV field");
        out.add(cell.toString());
        return out;
    }

    public static String cameraTrackKey(String zoneId, String cameraId, long trackId) {
        return normalizeId(zoneId, "zoneId") + "/" + normalizeId(cameraId, "cameraId") + "#" + (trackId > 0 ? trackId : "UNTRACKED");
    }

    private static Instant absoluteTime(Instant startedAt, long timestampUs) {
        return startedAt == null || timestampUs < 0L ? null : startedAt.plusNanos(timestampUs * 1000L);
    }

    private static boolean matchesZone(String sourceZone, String filter) {
        return filter == null || filter.isBlank() || sourceZone.equalsIgnoreCase(filter.trim());
    }

    private static String normalizeId(String value, String name) {
        String v = value == null ? "" : value.trim();
        if (v.isEmpty()) throw new IllegalArgumentException(name + " required");
        return v;
    }

    private static <T> void offerBounded(PriorityQueue<T> queue, T value, int max, Comparator<? super T> weakestFirst) {
        if (queue.size() < max) queue.add(value);
        else if (weakestFirst.compare(value, queue.peek()) > 0) { queue.poll(); queue.add(value); }
    }
}
