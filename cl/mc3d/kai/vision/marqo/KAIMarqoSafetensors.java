package cl.mc3d.kai.vision.marqo;

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Read-only, lazy, direct Safetensors reader. Does not import Python or rematerialize
 * all tensors in heap; tensors are kept as byte ranges in the unmodified checkpoint.
 * Only requested FP data windows are copied to Java memory. All offset and shape
 * arithmetic is checked. Owner must close the reader before ResourceGrid eviction.
 */
public final class KAIMarqoSafetensors implements AutoCloseable {
    private static final long MAX_HEADER = 16L * 1024L * 1024L;
    private final FileChannel channel;
    private final Path path;
    private final long size;
    private final FileTime modified;
    private final long dataStart;
    private final Map<String, Tensor> tensors;
    private boolean closed;

    public record Tensor(String name, String dtype, long[] shape, long begin, long end, long elements) {
        public Tensor {
            shape = shape.clone();
        }
        @Override public long[] shape() { return shape.clone(); }
        public long bytes() { return end - begin; }
    }

    public static KAIMarqoSafetensors open(Path source) throws IOException {
        if (source == null || !Files.isRegularFile(source)) throw new IOException("MARQO_CHECKPOINT_NOT_FOUND: " + source);
        Path path = source.toAbsolutePath().normalize();
        FileChannel channel = FileChannel.open(path, StandardOpenOption.READ);
        try { return new KAIMarqoSafetensors(channel, path); }
        catch (IOException | RuntimeException e) { channel.close(); throw e; }
    }

    private KAIMarqoSafetensors(FileChannel channel, Path path) throws IOException {
        this.channel = channel;
        this.path = path;
        this.size = channel.size();
        this.modified = Files.getLastModifiedTime(path);
        if (size < 10) throw new IOException("MARQO_SAFETENSORS_TRUNCATED_HEADER");
        ByteBuffer len = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
        readFully(channel, len, 0);
        len.flip();
        long headerBytes = len.getLong();
        if (headerBytes < 2 || headerBytes > MAX_HEADER || headerBytes > size - 8)
            throw new IOException("MARQO_SAFETENSORS_HEADER_SIZE");
        this.dataStart = Math.addExact(8L, headerBytes);
        ByteBuffer hdr = ByteBuffer.allocate((int) headerBytes);
        readFully(channel, hdr, 8);
        hdr.flip();
        String json;
        try { json = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT).decode(hdr).toString(); }
        catch (java.nio.charset.CharacterCodingException x) { throw new IOException("MARQO_SAFETENSORS_UTF8", x); }
        Map<String, Object> tree = KAIMarqoJson.object(KAIMarqoJson.parse(json), "safetensors header");
        if (tree.size() > 50_000) throw new IOException("MARQO_SAFETENSORS_TENSOR_LIMIT");
        LinkedHashMap<String, Tensor> found = new LinkedHashMap<>();
        for (Map.Entry<String, Object> entry : tree.entrySet()) {
            String name = entry.getKey();
            if (name.equals("__metadata__")) {
                KAIMarqoJson.object(entry.getValue(), "__metadata__");
                continue;
            }
            if (name.isBlank() || name.length() > 1024 || name.chars().anyMatch(c -> c < 32))
                throw new IOException("MARQO_SAFETENSORS_BAD_TENSOR_NAME");
            Map<String, Object> props = KAIMarqoJson.object(entry.getValue(), name);
            String dtype = KAIMarqoJson.string(props, "dtype");
            int bytes = bytesPerElement(dtype);
            Object values = props.get("shape");
            if (!(values instanceof List<?> dims) || dims.size() > 16)
                throw new IOException("MARQO_SAFETENSORS_SHAPE: " + name);
            long[] shape = new long[dims.size()];
            long elements = 1;
            for (int i=0; i<dims.size(); i++) {
                if (!(dims.get(i) instanceof Long dim) || dim < 0)
                    throw new IOException("MARQO_SAFETENSORS_SHAPE: " + name);
                shape[i] = dim;
                try { elements = Math.multiplyExact(elements, dim); }
                catch (ArithmeticException x) { throw new IOException("MARQO_SAFETENSORS_SHAPE_OVERFLOW: " + name, x); }
            }
            Object offs = props.get("data_offsets");
            if (!(offs instanceof List<?> offsets) || offsets.size() != 2
                || !(offsets.get(0) instanceof Long a) || !(offsets.get(1) instanceof Long b)
                || a < 0 || b < a) throw new IOException("MARQO_SAFETENSORS_OFFSETS: " + name);
            long expected;
            try { expected = Math.multiplyExact(elements, bytes); }
            catch (ArithmeticException x) { throw new IOException("MARQO_SAFETENSORS_BYTE_OVERFLOW: " + name, x); }
            if (b - a != expected || b > size - dataStart)
                throw new IOException("MARQO_SAFETENSORS_SHAPE_OFFSET_MISMATCH: " + name);
            found.put(name, new Tensor(name, dtype, shape, a, b, elements));
        }
        if (found.isEmpty()) throw new IOException("MARQO_SAFETENSORS_NO_TENSORS");
        List<Tensor> byStart = new ArrayList<>(found.values());
        byStart.sort(Comparator.comparingLong(Tensor::begin).thenComparingLong(Tensor::end));
        long cursor = 0;
        for (Tensor t : byStart) {
            if (t.begin() != cursor) throw new IOException("MARQO_SAFETENSORS_NONCONTIGUOUS_DATA: " + t.name());
            cursor = t.end();
        }
        if (cursor != size - dataStart) throw new IOException("MARQO_SAFETENSORS_TRAILING_DATA");
        this.tensors = Map.copyOf(found);
    }

    public Path path() { return path; }
    public long fileBytes() { return size; }
    public Map<String, Tensor> tensors() { return tensors; }
    public Tensor require(String name) throws IOException {
        Tensor t = tensors.get(name);
        if (t == null) throw new IOException("MARQO_MISSING_TENSOR: " + name);
        return t;
    }

    /** Read a small, bounded FP tensor window without loading the whole model into heap. */
    public synchronized float[] readFloats(String name, long first, int count) throws IOException {
        if (closed) throw new IOException("MARQO_CHECKPOINT_CLOSED");
        Tensor t = require(name);
        if (!(t.dtype().equals("F32") || t.dtype().equals("F16") || t.dtype().equals("BF16") || t.dtype().equals("F64")))
            throw new IOException("MARQO_FLOAT_READ_UNSUPPORTED_DTYPE: " + t.dtype());
        if (first < 0 || count < 0 || count > 1_000_000 || first > t.elements() || count > t.elements() - first)
            throw new IOException("MARQO_FLOAT_WINDOW_RANGE: " + name);
        if (size != channel.size() || !modified.equals(Files.getLastModifiedTime(path)))
            throw new IOException("MARQO_CHECKPOINT_CHANGED_WHILE_OPEN");
        int width = bytesPerElement(t.dtype());
        ByteBuffer b = ByteBuffer.allocate(Math.multiplyExact(count, width)).order(ByteOrder.LITTLE_ENDIAN);
        readFully(channel, b, Math.addExact(dataStart, Math.addExact(t.begin(), Math.multiplyExact(first, width))));
        b.flip();
        float[] result = new float[count];
        for (int i=0; i<count; i++) {
            result[i] = switch (t.dtype()) {
                case "F32" -> b.getFloat();
                case "F16" -> halfToFloat(b.getShort());
                case "BF16" -> Float.intBitsToFloat((b.getShort() & 0xffff) << 16);
                case "F64" -> (float) b.getDouble();
                default -> throw new IOException("MARQO_DTYPE_INTERNAL");
            };
        }
        return result;
    }

    static int bytesPerElement(String dtype) throws IOException {
        return switch(dtype) {
            case "F64", "I64" -> 8;
            case "F32", "I32", "U32" -> 4;
            case "F16", "BF16", "I16", "U16" -> 2;
            case "F8_E4M3", "F8_E5M2", "I8", "U8", "BOOL" -> 1;
            default -> throw new IOException("MARQO_SAFETENSORS_UNSUPPORTED_DTYPE: " + dtype);
        };
    }

    private static float halfToFloat(short h) {
        int v = h & 65535;
        int s = (v & 0x8000) << 16;
        int e = (v >>> 10) & 31;
        int m = v & 1023;
        if (e == 0) {
            if (m == 0) return Float.intBitsToFloat(s);
            while ((m & 1024) == 0) { m <<= 1; e--; }
            m &= 1023; e++;
        } else if (e == 31) return Float.intBitsToFloat(s | 0x7f800000 | (m << 13));
        return Float.intBitsToFloat(s | ((e + 112) << 23) | (m << 13));
    }

    private static void readFully(FileChannel ch, ByteBuffer destination, long offset) throws IOException {
        while (destination.hasRemaining()) {
            int n = ch.read(destination, offset);
            if (n < 0) throw new EOFException("MARQO_SAFETENSORS_TRUNCATED_DATA");
            if (n == 0) throw new IOException("MARQO_SAFETENSORS_STALLED_READ");
            offset += n;
        }
    }

    @Override public synchronized void close() throws IOException {
        if (!closed) { closed = true; channel.close(); }
    }
}
