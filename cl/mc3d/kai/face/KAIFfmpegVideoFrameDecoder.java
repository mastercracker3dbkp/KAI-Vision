package cl.mc3d.kai.face;

import java.awt.image.BufferedImage;
import java.io.BufferedReader;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.HashMap;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import javax.imageio.ImageIO;

/**
 * V6.32.0 FFmpeg CLI video decoder backend with source-PTS timeslot seek.
 *
 * <p>Frames are transported as a bounded one-at-a-time PNG image2pipe stream;
 * no frame directory is materialized. FFmpeg showinfo provides the original
 * selected-frame PTS/PTS time, which is paired with each decoded BufferedImage.
 * This keeps the face pipeline Java/AWT-facing while supporting common video
 * containers when ffmpeg/ffprobe are installed.</p>
 */
public final class KAIFfmpegVideoFrameDecoder implements KAIVideoFrameDecoder {

    public record Tools(String ffmpeg, String ffprobe) {
        public Tools {
            if (ffmpeg == null || ffmpeg.isBlank()) throw new IllegalArgumentException("ffmpeg required");
            if (ffprobe == null || ffprobe.isBlank()) throw new IllegalArgumentException("ffprobe required");
        }
    }

    private record Stamp(long sequence, long pts, long timestampUs) { }

    private static final Pattern SHOWINFO = Pattern.compile(
            "\\bn:\\s*(\\d+)\\s+pts:\\s*(-?\\d+)\\s+pts_time:([+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?)");
    private static final byte[] PNG_SIGNATURE = new byte[]{
            (byte)0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a
    };
    private static final int PNG_IEND = 0x49454e44;
    private static final int MAX_PNG_CHUNK = Math.max(1 << 20,
            Integer.getInteger("kai.face.video.maxPngChunkBytes", 256 * 1024 * 1024));

    private final Tools tools;

    public KAIFfmpegVideoFrameDecoder(Tools tools) {
        if (tools == null) throw new IllegalArgumentException("tools required");
        this.tools = tools;
    }

    public static KAIFfmpegVideoFrameDecoder locate() {
        Tools t = locateTools();
        return t == null ? null : new KAIFfmpegVideoFrameDecoder(t);
    }

    public static Tools locateTools() {
        String ffmpeg = firstNonBlank(System.getProperty("kai.video.ffmpeg"), System.getenv("KAI_FFMPEG"));
        String ffprobe = firstNonBlank(System.getProperty("kai.video.ffprobe"), System.getenv("KAI_FFPROBE"));

        if (ffmpeg != null && ffprobe == null) ffprobe = siblingTool(ffmpeg, "ffprobe");
        if (ffprobe != null && ffmpeg == null) ffmpeg = siblingTool(ffprobe, "ffmpeg");

        if (ffmpeg == null) ffmpeg = availableCommand(isWindows() ? "ffmpeg.exe" : "ffmpeg");
        else if (!commandWorks(ffmpeg, "-version")) ffmpeg = null;
        if (ffprobe == null) ffprobe = availableCommand(isWindows() ? "ffprobe.exe" : "ffprobe");
        else if (!commandWorks(ffprobe, "-version")) ffprobe = null;

        return ffmpeg != null && ffprobe != null ? new Tools(ffmpeg, ffprobe) : null;
    }

    @Override public String backendId() { return "FFMPEG_CLI_IMAGE2PIPE_PTS"; }

    @Override
    public VideoInfo probe(Path source) throws Exception {
        Path p = validateSource(source);
        List<String> cmd = List.of(tools.ffprobe(), "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height,avg_frame_rate,nb_frames:format=duration,format_name",
                "-of", "default=noprint_wrappers=1:nokey=0", p.toString());
        Process process = new ProcessBuilder(cmd).redirectErrorStream(true).start();
        Map<String,String> kv = new HashMap<>();
        StringBuilder raw = new StringBuilder();
        try (BufferedReader br = new BufferedReader(new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                raw.append(line).append('\n');
                int eq = line.indexOf('=');
                if (eq > 0) kv.put(line.substring(0, eq).trim(), line.substring(eq + 1).trim());
            }
        }
        int exit = process.waitFor();
        if (exit != 0) throw new IOException("ffprobe failed exit=" + exit + " output=" + trim(raw.toString(), 2000));
        int width = parseInt(kv.get("width"), 0);
        int height = parseInt(kv.get("height"), 0);
        double fps = parseFraction(kv.get("avg_frame_rate"));
        long frames = parseLong(kv.get("nb_frames"), -1L);
        double durationSec = parseDouble(kv.get("duration"), 0.0);
        long durationUs = durationSec <= 0.0 ? 0L : Math.round(durationSec * 1_000_000.0);
        return new VideoInfo(p, width, height, durationUs, fps, frames,
                kv.getOrDefault("format_name", ""), backendId());
    }

    @Override
    public DecodeStats decode(Path source, DecodeRequest request, FrameConsumer consumer) throws Exception {
        if (request == null) throw new IllegalArgumentException("decode request required");
        if (consumer == null) throw new IllegalArgumentException("frame consumer required");
        Path p = validateSource(source);
        VideoInfo info = probe(p);
        double intervalSec = request.minimumIntervalUs() / 1_000_000.0;
        // Small tolerance avoids IEEE-754 boundary misses on CFR timestamps such as 0.4-0.3 < 0.1.
        double selectIntervalSec = Math.max(0.001, intervalSec - Math.min(0.001, intervalSec * 0.01));
        String seconds = String.format(Locale.ROOT, "%.6f", selectIntervalSec);
        String vf = "select=isnan(prev_selected_t)+gte(t-prev_selected_t\\," + seconds + "),showinfo";

        List<String> cmd = new ArrayList<>();
        cmd.add(tools.ffmpeg());
        cmd.add("-hide_banner");
        cmd.add("-loglevel"); cmd.add("info");
        // V6.32.0: input-side seek avoids decoding the video before the requested
        // timeslot. -copyts preserves absolute source timestamps so showinfo PTS
        // remains directly comparable with the user's from/to values.
        boolean ranged = request.boundedStart() || request.boundedEnd();
        if (request.boundedStart()) {
            cmd.add("-ss"); cmd.add(formatSeconds(request.startTimestampUs()));
        }
        if (request.boundedEnd()) {
            cmd.add("-to"); cmd.add(formatSeconds(request.endTimestampUs()));
        }
        if (ranged) cmd.add("-copyts");
        cmd.add("-i"); cmd.add(p.toString());
        cmd.add("-map"); cmd.add("0:v:0");
        cmd.add("-an"); cmd.add("-sn"); cmd.add("-dn");
        cmd.add("-vf"); cmd.add(vf);
        cmd.add("-fps_mode"); cmd.add("passthrough");
        if (request.maxFrames() > 0) { cmd.add("-frames:v"); cmd.add(Integer.toString(request.maxFrames())); }
        cmd.add("-f"); cmd.add("image2pipe");
        cmd.add("-c:v"); cmd.add("png");
        cmd.add("-");

        Process process = new ProcessBuilder(cmd).start();
        BlockingQueue<Stamp> stamps = new LinkedBlockingQueue<>();
        ArrayDeque<String> stderrTail = new ArrayDeque<>();
        Thread stderrThread = new Thread(() -> readStderr(process.getErrorStream(), stamps, stderrTail), "kai-video-ffmpeg-stderr");
        stderrThread.setDaemon(true);
        stderrThread.start();

        long begin = System.nanoTime();
        int emitted = 0;
        long firstTs = -1L, lastTs = -1L;
        boolean stopped = false;
        Exception consumerFailure = null;
        try (InputStream stdout = process.getInputStream()) {
            while (true) {
                byte[] png = readPng(stdout);
                if (png == null) break;
                Stamp stamp = stamps.poll(10, TimeUnit.SECONDS);
                if (stamp == null) throw new IOException("ffmpeg produced a frame without showinfo PTS; stderr=" + tail(stderrTail));
                // Defensive range check in addition to ffmpeg's input seek. The end
                // bound is exclusive, matching [from,to) timeslot semantics.
                if (stamp.timestampUs() < request.startTimestampUs()) continue;
                if (request.boundedEnd() && stamp.timestampUs() >= request.endTimestampUs()) {
                    stopped = true;
                    process.destroy();
                    break;
                }
                BufferedImage image = ImageIO.read(new ByteArrayInputStream(png));
                if (image == null) throw new IOException("unable to decode PNG frame sequence=" + stamp.sequence());
                if (firstTs < 0) firstTs = stamp.timestampUs();
                lastTs = stamp.timestampUs();
                emitted++;
                boolean keepGoing;
                try {
                    keepGoing = consumer.onFrame(new Frame(emitted - 1L, stamp.pts(), stamp.timestampUs(), image));
                } catch (Exception e) {
                    consumerFailure = e;
                    keepGoing = false;
                }
                if (!keepGoing) {
                    stopped = true;
                    process.destroy();
                    break;
                }
            }
        } finally {
            if (stopped && process.isAlive()) process.destroy();
        }

        int exit;
        if (process.isAlive()) exit = process.waitFor();
        else exit = process.exitValue();
        stderrThread.join(3000L);
        if (consumerFailure != null) throw consumerFailure;
        if (!stopped && exit != 0) throw new IOException("ffmpeg decode failed exit=" + exit + " stderr=" + tail(stderrTail));
        return new DecodeStats(info, emitted, firstTs, lastTs, stopped,
                (System.nanoTime() - begin) / 1e6);
    }

    private static void readStderr(InputStream err, BlockingQueue<Stamp> stamps, ArrayDeque<String> tail) {
        try (BufferedReader br = new BufferedReader(new InputStreamReader(err, StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                synchronized (tail) {
                    if (tail.size() >= 40) tail.removeFirst();
                    tail.addLast(line);
                }
                Matcher m = SHOWINFO.matcher(line);
                if (m.find()) {
                    try {
                        long n = Long.parseLong(m.group(1));
                        long pts = Long.parseLong(m.group(2));
                        double sec = Double.parseDouble(m.group(3));
                        long us = Math.round(sec * 1_000_000.0);
                        stamps.put(new Stamp(n, pts, us));
                    } catch (Exception ignored) { }
                }
            }
        } catch (Exception ignored) { }
    }

    private static byte[] readPng(InputStream in) throws IOException {
        int first = in.read();
        if (first < 0) return null;
        ByteArrayOutputStream out = new ByteArrayOutputStream(256 * 1024);
        out.write(first);
        byte[] restSig = readExactly(in, PNG_SIGNATURE.length - 1);
        out.write(restSig);
        byte[] sig = out.toByteArray();
        for (int i = 0; i < PNG_SIGNATURE.length; i++) {
            if (sig[i] != PNG_SIGNATURE[i]) throw new IOException("invalid PNG signature in ffmpeg image2pipe at byte " + i);
        }
        DataInputStream data = new DataInputStream(in);
        while (true) {
            int len;
            try { len = data.readInt(); } catch (EOFException e) { throw new IOException("truncated PNG chunk length", e); }
            if (len < 0 || len > MAX_PNG_CHUNK) throw new IOException("invalid/oversized PNG chunk length=" + len);
            int type = data.readInt();
            writeInt(out, len);
            writeInt(out, type);
            byte[] payload = readExactly(data, len);
            out.write(payload);
            int crc = data.readInt();
            writeInt(out, crc);
            if (type == PNG_IEND) break;
        }
        return out.toByteArray();
    }

    private static byte[] readExactly(InputStream in, int n) throws IOException {
        byte[] b = new byte[n];
        int off = 0;
        while (off < n) {
            int r = in.read(b, off, n - off);
            if (r < 0) throw new EOFException("unexpected EOF need=" + n + " got=" + off);
            off += r;
        }
        return b;
    }

    private static void writeInt(ByteArrayOutputStream out, int v) {
        out.write((v >>> 24) & 0xff); out.write((v >>> 16) & 0xff); out.write((v >>> 8) & 0xff); out.write(v & 0xff);
    }

    private static Path validateSource(Path source) {
        if (source == null) throw new IllegalArgumentException("video source required");
        Path p = source.toAbsolutePath().normalize();
        if (!Files.isRegularFile(p)) throw new IllegalArgumentException("video source not found: " + p);
        return p;
    }

    private static String availableCommand(String name) {
        return commandWorks(name, "-version") ? name : null;
    }

    private static boolean commandWorks(String command, String arg) {
        if (command == null || command.isBlank()) return false;
        try {
            Process p = new ProcessBuilder(command, arg).redirectErrorStream(true).start();
            try (InputStream in = p.getInputStream()) { in.transferTo(java.io.OutputStream.nullOutputStream()); }
            return p.waitFor(5, TimeUnit.SECONDS) && p.exitValue() == 0;
        } catch (Exception e) { return false; }
    }

    private static String siblingTool(String configured, String siblingBase) {
        try {
            Path p = Paths.get(configured);
            Path parent = p.toAbsolutePath().getParent();
            if (parent == null) return null;
            String name = isWindows() ? siblingBase + ".exe" : siblingBase;
            Path sibling = parent.resolve(name);
            return Files.isRegularFile(sibling) && commandWorks(sibling.toString(), "-version") ? sibling.toString() : null;
        } catch (Exception e) { return null; }
    }

    private static boolean isWindows() {
        return System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("win");
    }

    private static String firstNonBlank(String a, String b) {
        if (a != null && !a.isBlank()) return a.trim();
        if (b != null && !b.isBlank()) return b.trim();
        return null;
    }

    private static String formatSeconds(long timestampUs) {
        return String.format(Locale.ROOT, "%.6f", timestampUs / 1_000_000.0);
    }

    private static int parseInt(String s, int fallback) {
        try { return Integer.parseInt(s); } catch (Exception e) { return fallback; }
    }
    private static long parseLong(String s, long fallback) {
        try { return Long.parseLong(s); } catch (Exception e) { return fallback; }
    }
    private static double parseDouble(String s, double fallback) {
        try { return Double.parseDouble(s); } catch (Exception e) { return fallback; }
    }
    private static double parseFraction(String s) {
        if (s == null || s.isBlank() || "N/A".equalsIgnoreCase(s)) return 0.0;
        int slash = s.indexOf('/');
        if (slash < 0) return parseDouble(s, 0.0);
        double n = parseDouble(s.substring(0, slash), 0.0);
        double d = parseDouble(s.substring(slash + 1), 0.0);
        return d == 0.0 ? 0.0 : n / d;
    }
    private static String tail(ArrayDeque<String> q) {
        StringBuilder sb = new StringBuilder();
        synchronized (q) { for (String s : q) sb.append(s).append('\n'); }
        return trim(sb.toString(), 6000);
    }
    private static String trim(String s, int n) {
        if (s == null) return "";
        return s.length() <= n ? s : s.substring(s.length() - n);
    }
}
