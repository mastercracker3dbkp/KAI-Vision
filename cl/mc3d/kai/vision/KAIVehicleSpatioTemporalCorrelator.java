package cl.mc3d.kai.vision;

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.PriorityQueue;
import java.util.Set;

/**
 * V6.32.0 spatio-temporal correlation over persisted Vehicle Visual Index matches.
 *
 * <p>This class does not assert cross-camera identity. It produces ranked candidate routes by
 * combining visual Re-ID evidence with physically plausible transitions between geo-located
 * cameras. Straight-line (haversine) distance is intentionally used as a conservative lower bound;
 * road-network routing can be layered on later without changing the result contract.</p>
 */
public final class KAIVehicleSpatioTemporalCorrelator {
    private static final double EARTH_RADIUS_M = 6_371_008.8;

    private KAIVehicleSpatioTemporalCorrelator() { }

    public record Config(int maxVisualCandidates,
                         int maxRoutes,
                         int beamWidth,
                         int maxHops,
                         double maxSpeedKmh,
                         long maxTransitionSeconds,
                         double visualWeight,
                         double transitionWeight,
                         boolean sameZoneOnly) {
        public Config {
            maxVisualCandidates = Math.max(2, maxVisualCandidates);
            maxRoutes = Math.max(1, maxRoutes);
            beamWidth = Math.max(maxRoutes, beamWidth);
            maxHops = Math.max(2, Math.min(32, maxHops));
            if (!Double.isFinite(maxSpeedKmh) || maxSpeedKmh <= 0.0) throw new IllegalArgumentException("maxSpeedKmh must be > 0");
            maxTransitionSeconds = Math.max(1L, maxTransitionSeconds);
            if (!Double.isFinite(visualWeight) || visualWeight < 0.0) throw new IllegalArgumentException("visualWeight must be >= 0");
            if (!Double.isFinite(transitionWeight) || transitionWeight < 0.0) throw new IllegalArgumentException("transitionWeight must be >= 0");
            double sum = visualWeight + transitionWeight;
            if (sum <= 0.0) throw new IllegalArgumentException("visualWeight + transitionWeight must be > 0");
            visualWeight /= sum;
            transitionWeight /= sum;
        }
        public static Config defaults() {
            return new Config(
                    Math.max(2, Integer.getInteger("kai.vehicle.route.maxVisualCandidates", 200)),
                    Math.max(1, Integer.getInteger("kai.vehicle.route.maxRoutes", 50)),
                    Math.max(10, Integer.getInteger("kai.vehicle.route.beamWidth", 200)),
                    Math.max(2, Integer.getInteger("kai.vehicle.route.maxHops", 6)),
                    Double.parseDouble(System.getProperty("kai.vehicle.route.maxSpeedKmh", "180.0")),
                    Math.max(1L, Long.getLong("kai.vehicle.route.maxTransitionSeconds", 3600L)),
                    Double.parseDouble(System.getProperty("kai.vehicle.route.visualWeight", "0.75")),
                    Double.parseDouble(System.getProperty("kai.vehicle.route.transitionWeight", "0.25")),
                    Boolean.parseBoolean(System.getProperty("kai.vehicle.route.sameZoneOnly", "true")));
        }
    }

    public record CameraLocation(String zoneId,
                                 String cameraId,
                                 double latitude,
                                 double longitude) {
        public CameraLocation {
            zoneId = requireId(zoneId, "zoneId");
            cameraId = requireId(cameraId, "cameraId");
            if (!Double.isFinite(latitude) || latitude < -90.0 || latitude > 90.0) throw new IllegalArgumentException("invalid latitude " + latitude);
            if (!Double.isFinite(longitude) || longitude < -180.0 || longitude > 180.0) throw new IllegalArgumentException("invalid longitude " + longitude);
        }
        public String key() { return zoneId + "/" + cameraId; }
    }

    public record RouteHop(int hop,
                           KAIVehicleVisualIndex.Match visualMatch,
                           CameraLocation location,
                           Instant midpoint) {
        public RouteHop {
            if (hop <= 0) throw new IllegalArgumentException("hop must be positive");
            Objects.requireNonNull(visualMatch, "visualMatch");
            Objects.requireNonNull(location, "location");
            Objects.requireNonNull(midpoint, "midpoint");
        }
        public KAIVehicleVisualIndex.Entry entry() { return visualMatch.entry(); }
    }

    public record Transition(int fromHop,
                             int toHop,
                             String fromCameraTrackKey,
                             String toCameraTrackKey,
                             double straightLineMeters,
                             double midpointGapSeconds,
                             double maximumAvailableTravelSeconds,
                             double minimumRequiredSpeedKmh,
                             double midpointSpeedKmh,
                             double compatibilityScore) {
        public Transition {
            if (fromHop <= 0 || toHop <= fromHop) throw new IllegalArgumentException("invalid hop transition");
            if (!Double.isFinite(straightLineMeters) || straightLineMeters < 0.0) throw new IllegalArgumentException("invalid distance");
            if (!Double.isFinite(midpointGapSeconds) || midpointGapSeconds <= 0.0) throw new IllegalArgumentException("invalid midpoint gap");
            if (!Double.isFinite(maximumAvailableTravelSeconds) || maximumAvailableTravelSeconds <= 0.0) throw new IllegalArgumentException("invalid travel window");
            if (!Double.isFinite(minimumRequiredSpeedKmh) || minimumRequiredSpeedKmh < 0.0) throw new IllegalArgumentException("invalid minimum speed");
            if (!Double.isFinite(midpointSpeedKmh) || midpointSpeedKmh < 0.0) throw new IllegalArgumentException("invalid midpoint speed");
            compatibilityScore = clamp01(compatibilityScore);
        }
    }

    public record RouteCandidate(int rank,
                                 double combinedScore,
                                 double visualScore,
                                 double spatioTemporalScore,
                                 double totalStraightLineMeters,
                                 double elapsedSeconds,
                                 List<RouteHop> hops,
                                 List<Transition> transitions) {
        public RouteCandidate {
            if (rank < 0) throw new IllegalArgumentException("rank must be >= 0");
            combinedScore = clamp01(combinedScore);
            visualScore = clamp01(visualScore);
            spatioTemporalScore = clamp01(spatioTemporalScore);
            totalStraightLineMeters = Math.max(0.0, totalStraightLineMeters);
            elapsedSeconds = Math.max(0.0, elapsedSeconds);
            hops = hops == null ? List.of() : List.copyOf(hops);
            transitions = transitions == null ? List.of() : List.copyOf(transitions);
        }
        public String routeKey() {
            StringBuilder b = new StringBuilder();
            for (RouteHop h : hops) {
                if (!b.isEmpty()) b.append(" -> ");
                b.append(h.entry().cameraTrackKey());
            }
            return b.toString();
        }
    }

    public record Result(int inputVisualMatches,
                         int candidateNodes,
                         int missingAbsoluteTime,
                         int missingCameraLocation,
                         int transitionsEvaluated,
                         int rejectedByOrder,
                         int rejectedByZone,
                         int rejectedByGap,
                         int rejectedBySpeed,
                         int routesGenerated,
                         int routesReturned,
                         double bestCombinedScore,
                         double elapsedMs,
                         Config config,
                         List<RouteCandidate> routes) {
        public Result {
            Objects.requireNonNull(config, "config");
            routes = routes == null ? List.of() : List.copyOf(routes);
        }
    }

    private record Node(KAIVehicleVisualIndex.Match match,
                        CameraLocation location,
                        Instant first,
                        Instant last,
                        Instant midpoint) {
        String key() { return match.entry().cameraTrackKey(); }
    }

    private record Edge(Node from, Node to, Transition transition) { }

    private static final class PathState {
        final List<Node> nodes;
        final List<Transition> transitions;
        final Set<String> usedKeys;
        final double visualSum;
        final double transitionSum;
        final double distanceMeters;

        PathState(Node seed) {
            this.nodes = List.of(seed);
            this.transitions = List.of();
            this.usedKeys = Set.of(seed.key());
            this.visualSum = visual01(seed.match.cosineSimilarity());
            this.transitionSum = 0.0;
            this.distanceMeters = 0.0;
        }

        PathState(PathState prior, Node next, Transition transition) {
            ArrayList<Node> ns = new ArrayList<>(prior.nodes); ns.add(next); this.nodes = List.copyOf(ns);
            Transition numbered = new Transition(prior.nodes.size(), prior.nodes.size() + 1,
                    transition.fromCameraTrackKey(), transition.toCameraTrackKey(),
                    transition.straightLineMeters(), transition.midpointGapSeconds(),
                    transition.maximumAvailableTravelSeconds(), transition.minimumRequiredSpeedKmh(),
                    transition.midpointSpeedKmh(), transition.compatibilityScore());
            ArrayList<Transition> ts = new ArrayList<>(prior.transitions); ts.add(numbered); this.transitions = List.copyOf(ts);
            HashSet<String> us = new HashSet<>(prior.usedKeys); us.add(next.key()); this.usedKeys = Set.copyOf(us);
            this.visualSum = prior.visualSum + visual01(next.match.cosineSimilarity());
            this.transitionSum = prior.transitionSum + numbered.compatibilityScore();
            this.distanceMeters = prior.distanceMeters + numbered.straightLineMeters();
        }

        Node last() { return nodes.get(nodes.size() - 1); }
        int hops() { return nodes.size(); }
        double visualScore() { return visualSum / nodes.size(); }
        double transitionScore() { return transitions.isEmpty() ? 0.0 : transitionSum / transitions.size(); }
        double combined(Config cfg) {
            double evidence = 0.85 + 0.15 * Math.min(1.0, (nodes.size() - 1.0) / Math.max(1.0, cfg.maxHops() - 1.0));
            return clamp01((cfg.visualWeight() * visualScore() + cfg.transitionWeight() * transitionScore()) * evidence);
        }
        double elapsedSeconds() {
            if (nodes.size() < 2) return 0.0;
            return secondsBetween(nodes.get(0).midpoint, nodes.get(nodes.size() - 1).midpoint);
        }
        String key() {
            StringBuilder b = new StringBuilder();
            for (Node n : nodes) { if (!b.isEmpty()) b.append('|'); b.append(n.key()); }
            return b.toString();
        }
    }

    private static final class Counters {
        int transitionsEvaluated;
        int rejectedByOrder;
        int rejectedByZone;
        int rejectedByGap;
        int rejectedBySpeed;
    }

    public static Result correlate(KAIVehicleVisualIndex.SearchResult visual,
                                   List<KAIVehicleZoneSearchEngine.CameraSource> cameraSources,
                                   Config config) {
        Objects.requireNonNull(visual, "visual");
        config = config == null ? Config.defaults() : config;
        final Config cfg = config;
        long t0 = System.nanoTime();

        Map<String, CameraLocation> locations = cameraLocations(cameraSources);
        ArrayList<Node> nodes = new ArrayList<>();
        int missingTime = 0, missingLocation = 0;
        int limit = Math.min(cfg.maxVisualCandidates(), visual.matches().size());
        for (int i = 0; i < limit; i++) {
            KAIVehicleVisualIndex.Match match = visual.matches().get(i);
            KAIVehicleVisualIndex.Entry e = match.entry();
            Instant first = e.firstObservedAt();
            Instant last = e.lastObservedAt();
            if (first == null || last == null) { missingTime++; continue; }
            CameraLocation location = locations.get(cameraKey(e.zoneId(), e.cameraId()));
            if (location == null) { missingLocation++; continue; }
            Instant midpoint = midpoint(first, last);
            nodes.add(new Node(match, location, first, last, midpoint));
        }
        nodes.sort(Comparator.comparing((Node n) -> n.midpoint)
                .thenComparing(n -> n.match.entry().zoneId())
                .thenComparing(n -> n.match.entry().cameraId())
                .thenComparingLong(n -> n.match.entry().trackId()));

        Counters counters = new Counters();
        Map<String, List<Edge>> outgoing = new HashMap<>();
        for (int i = 0; i < nodes.size(); i++) {
            Node a = nodes.get(i);
            ArrayList<Edge> edges = new ArrayList<>();
            for (int j = i + 1; j < nodes.size(); j++) {
                Node b = nodes.get(j);
                Transition t = transition(a, b, cfg, counters);
                if (t != null) edges.add(new Edge(a, b, t));
            }
            if (!edges.isEmpty()) outgoing.put(a.key(), List.copyOf(edges));
        }

        Comparator<PathState> strongestFirst = Comparator
                .comparingDouble((PathState p) -> p.combined(cfg)).reversed()
                .thenComparing(Comparator.comparingInt(PathState::hops).reversed())
                .thenComparing(PathState::key);

        ArrayList<PathState> beam = new ArrayList<>();
        for (Node n : nodes) beam.add(new PathState(n));
        beam.sort(strongestFirst);
        if (beam.size() > cfg.beamWidth()) beam = new ArrayList<>(beam.subList(0, cfg.beamWidth()));

        LinkedHashMap<String, PathState> routeMap = new LinkedHashMap<>();
        for (int depth = 1; depth < cfg.maxHops() && !beam.isEmpty(); depth++) {
            ArrayList<PathState> nextBeam = new ArrayList<>();
            for (PathState path : beam) {
                List<Edge> edges = outgoing.getOrDefault(path.last().key(), List.of());
                for (Edge edge : edges) {
                    Node next = edge.to();
                    if (path.usedKeys.contains(next.key())) continue;
                    PathState extended = new PathState(path, next, edge.transition());
                    routeMap.merge(extended.key(), extended,
                            (oldV, newV) -> strongestFirst.compare(newV, oldV) < 0 ? newV : oldV);
                    nextBeam.add(extended);
                }
            }
            nextBeam.sort(strongestFirst);
            if (nextBeam.size() > cfg.beamWidth()) nextBeam = new ArrayList<>(nextBeam.subList(0, cfg.beamWidth()));
            beam = nextBeam;
        }

        ArrayList<PathState> ordered = new ArrayList<>(routeMap.values());
        ordered.sort(strongestFirst);
        int generated = ordered.size();
        if (ordered.size() > cfg.maxRoutes()) ordered = new ArrayList<>(ordered.subList(0, cfg.maxRoutes()));
        ArrayList<RouteCandidate> routes = new ArrayList<>(ordered.size());
        for (int i = 0; i < ordered.size(); i++) routes.add(toRoute(i + 1, ordered.get(i), cfg));

        return new Result(visual.matches().size(), nodes.size(), missingTime, missingLocation,
                counters.transitionsEvaluated, counters.rejectedByOrder, counters.rejectedByZone,
                counters.rejectedByGap, counters.rejectedBySpeed, generated, routes.size(),
                routes.isEmpty() ? Double.NaN : routes.get(0).combinedScore(),
                (System.nanoTime() - t0) / 1e6, cfg, routes);
    }

    private static RouteCandidate toRoute(int rank, PathState path, Config cfg) {
        ArrayList<RouteHop> hops = new ArrayList<>(path.nodes.size());
        for (int i = 0; i < path.nodes.size(); i++) {
            Node n = path.nodes.get(i);
            hops.add(new RouteHop(i + 1, n.match, n.location, n.midpoint));
        }
        return new RouteCandidate(rank, path.combined(cfg), path.visualScore(), path.transitionScore(),
                path.distanceMeters, path.elapsedSeconds(), hops, path.transitions);
    }

    private static Transition transition(Node a, Node b, Config cfg, Counters c) {
        c.transitionsEvaluated++;
        if (!b.midpoint.isAfter(a.midpoint)) { c.rejectedByOrder++; return null; }
        if (a.location.cameraId().equalsIgnoreCase(b.location.cameraId())
                && a.location.zoneId().equalsIgnoreCase(b.location.zoneId())) { c.rejectedByOrder++; return null; }
        if (cfg.sameZoneOnly() && !a.location.zoneId().equalsIgnoreCase(b.location.zoneId())) { c.rejectedByZone++; return null; }

        double midpointGap = secondsBetween(a.midpoint, b.midpoint);
        if (midpointGap <= 0.0) { c.rejectedByOrder++; return null; }
        if (midpointGap > cfg.maxTransitionSeconds()) { c.rejectedByGap++; return null; }

        // Maximum physically available interval gives a conservative lower bound on required speed.
        double maxAvailable = secondsBetween(a.first, b.last);
        if (maxAvailable <= 0.0) { c.rejectedByOrder++; return null; }
        double distance = haversineMeters(a.location.latitude(), a.location.longitude(), b.location.latitude(), b.location.longitude());
        double minimumRequiredKmh = kmh(distance, maxAvailable);
        double midpointKmh = kmh(distance, midpointGap);
        if (minimumRequiredKmh > cfg.maxSpeedKmh()) { c.rejectedBySpeed++; return null; }

        double speedLoad = clamp01(minimumRequiredKmh / cfg.maxSpeedKmh());
        double speedScore = 1.0 - speedLoad * speedLoad;
        double gapLoad = clamp01(midpointGap / cfg.maxTransitionSeconds());
        double gapScore = 1.0 - gapLoad;
        double compatibility = clamp01(0.70 * speedScore + 0.30 * gapScore);
        int fromHop = 1, toHop = 2; // rewritten when materialized into a concrete route
        return new Transition(fromHop, toHop, a.key(), b.key(), distance, midpointGap, maxAvailable,
                minimumRequiredKmh, midpointKmh, compatibility);
    }

    private static Map<String, CameraLocation> cameraLocations(List<KAIVehicleZoneSearchEngine.CameraSource> sources) {
        LinkedHashMap<String, CameraLocation> out = new LinkedHashMap<>();
        if (sources == null) return out;
        for (KAIVehicleZoneSearchEngine.CameraSource source : sources) {
            if (source == null || !source.hasLocation()) continue;
            CameraLocation location = new CameraLocation(source.zoneId(), source.cameraId(), source.latitude(), source.longitude());
            out.put(cameraKey(source.zoneId(), source.cameraId()), location);
        }
        return out;
    }

    private static String cameraKey(String zoneId, String cameraId) {
        return requireId(zoneId, "zoneId").toLowerCase(Locale.ROOT) + "/" + requireId(cameraId, "cameraId").toLowerCase(Locale.ROOT);
    }

    private static String requireId(String v, String name) {
        String s = v == null ? "" : v.trim();
        if (s.isEmpty()) throw new IllegalArgumentException(name + " required");
        return s;
    }

    private static Instant midpoint(Instant first, Instant last) {
        long nanos = Duration.between(first, last).toNanos();
        return first.plusNanos(nanos / 2L);
    }

    private static double secondsBetween(Instant a, Instant b) {
        return Duration.between(a, b).toNanos() / 1_000_000_000.0;
    }

    static double haversineMeters(double lat1, double lon1, double lat2, double lon2) {
        double p1 = Math.toRadians(lat1), p2 = Math.toRadians(lat2);
        double dp = Math.toRadians(lat2 - lat1), dl = Math.toRadians(lon2 - lon1);
        double h = Math.sin(dp / 2.0) * Math.sin(dp / 2.0)
                + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2.0) * Math.sin(dl / 2.0);
        return 2.0 * EARTH_RADIUS_M * Math.asin(Math.min(1.0, Math.sqrt(h)));
    }

    private static double kmh(double meters, double seconds) {
        return seconds <= 0.0 ? Double.POSITIVE_INFINITY : (meters / seconds) * 3.6;
    }

    private static double visual01(float cosine) {
        if (!Float.isFinite(cosine)) return 0.0;
        // Vehicle Re-ID cosine lives in [-1,1]; map only for score fusion, keep original cosine in output.
        return clamp01((cosine + 1.0) * 0.5);
    }

    private static double clamp01(double v) {
        if (!Double.isFinite(v)) return 0.0;
        return Math.max(0.0, Math.min(1.0, v));
    }
}
