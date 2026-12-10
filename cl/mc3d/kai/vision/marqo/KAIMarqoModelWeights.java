package cl.mc3d.kai.vision.marqo;

import cl.mc3d.kai.torch.KAITorchCheckpoint;
import cl.mc3d.kai.torch.KAITorchTensor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Model-file reader for original Marqo Ecommerce B checkpoints; **not** an encoder.
 * No python, ONNX conversion, camera path or CSF decision logic.
 * A separate server-side encoder is required before enabling the capability.
 */
public final class KAIMarqoModelWeights implements AutoCloseable {
    public static final String MODEL_ID = "Marqo/marqo-ecommerce-embeddings-B";
    public static final String SAFETENSORS_NAME = "open_clip_model.safetensors";
    public static final String CONFIG_NAME = "open_clip_config.json";

    public record TensorInfo(String name, String dtype, long[] shape, long elements, long bytes) {
        public TensorInfo { shape = shape.clone(); }
        @Override public long[] shape() { return shape.clone(); }
    }

    public record Profile(String modelId, int embeddingDimensions, int imageSize, String visualArchitecture,
                          int textContextLength, int textWidth, int textLayers, int textHeads,
                          int vocabularySize, String resizeMode, String interpolation,
                          float[] mean, float[] std) {
        public Profile { mean = mean.clone(); std = std.clone(); }
        @Override public float[] mean() { return mean.clone(); }
        @Override public float[] std() { return std.clone(); }
    }

    private final Profile profile;
    private final Path weights;
    private final KAIMarqoSafetensors sf;
    private final Map<String, KAITorchTensor> pt;
    private final Map<String, TensorInfo> infos;
    private final String format;
    private boolean closed;

    private KAIMarqoModelWeights(Profile p, Path path, KAIMarqoSafetensors sf,
                                  Map<String, KAITorchTensor> pt, String format,
                                  Map<String, TensorInfo> infos) {
        this.profile = p;
        this.weights = path;
        this.sf = sf;
        this.pt = pt;
        this.format = format;
        this.infos = Map.copyOf(infos);
    }

    /**
     * Prefers native OpenCLIP Safetensors from the official repository.
     * A .pt/.pth/OpenCLIP-PyTorch-ZIP file may also be explicitly selected.
     * Never evaluates serialized Python objects or downloads files on the worker.
     */
    public static KAIMarqoModelWeights open(Path directory) throws IOException {
        Objects.requireNonNull(directory, "directory");
        Path root = directory.toAbsolutePath().normalize();
        Path weights = root.resolve(SAFETENSORS_NAME);
        if (!Files.isRegularFile(weights)) weights = root.resolve("model.safetensors");
        if (!Files.isRegularFile(weights)) weights = root.resolve("open_clip_pytorch_model.bin");
        if (!Files.isRegularFile(weights))
            throw new IOException("MARQO_ORIGINAL_WEIGHTS_MISSING: expected " + SAFETENSORS_NAME
                    + ", model.safetensors or open_clip_pytorch_model.bin");
        return open(root.resolve(CONFIG_NAME), weights);
    }

    public static KAIMarqoModelWeights open(Path config, Path weights) throws IOException {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(weights, "weights");
        Profile profile = readProfile(config);
        if (!Files.isRegularFile(weights)) throw new IOException("MARQO_WEIGHTS_MISSING: " + weights);
        String filename = weights.getFileName().toString().toLowerCase(java.util.Locale.ROOT);
        if (filename.endsWith(".safetensors")) {
            KAIMarqoSafetensors sf = KAIMarqoSafetensors.open(weights);
            try {
                Map<String, TensorInfo> data = new LinkedHashMap<>();
                for (var e : sf.tensors().entrySet()) {
                    var t=e.getValue();
                    data.put(e.getKey(), new TensorInfo(t.name(), t.dtype(), t.shape(), t.elements(), t.bytes()));
                }
                validateTensorFamilies(data);
                return new KAIMarqoModelWeights(profile, weights, sf, null, "SAFETENSORS_DIRECT_LAZY", data);
            } catch (IOException | RuntimeException x) { sf.close(); throw x; }
        }
        if (filename.endsWith(".pt") || filename.endsWith(".pth") || filename.endsWith(".bin")) {
            // KAITorchCheckpoint only accepts restricted PyTorch ZIP/state-dict pickles.
            // It materializes tensors as FP32: require explicit admission/headroom check
            // before calling it on an 813 MB production checkpoint.
            long max = Long.getLong("kai.vision.marqo.torch.maxCheckpointBytes", 0L);
            if (max <= 0 || Files.size(weights) > max) throw new IOException(
                    "MARQO_TORCH_EAGER_MEMORY_GUARD: explicit maxCheckpointBytes admission required; "
                    + "prefer lazy official .safetensors");
            KAITorchCheckpoint.Loaded loaded = KAITorchCheckpoint.loadModelState(weights);
            Map<String, KAITorchTensor> pt = loaded.tensors();
            Map<String, TensorInfo> infos = new LinkedHashMap<>();
            for (var e: pt.entrySet()) {
                KAITorchTensor t = e.getValue();
                int[] shape = t.shape();
                long[] dims = new long[shape.length];
                for (int i=0; i<shape.length; i++) dims[i] = shape[i];
                infos.put(e.getKey(),new TensorInfo(e.getKey(),"F32",dims,t.size(),Math.multiplyExact((long)t.size(),4)));
            }
            validateTensorFamilies(infos);
            return new KAIMarqoModelWeights(profile,weights,null,Map.copyOf(pt),"PYTORCH_ZIP_DIRECT_EAGER",infos);
        }
        throw new IOException("MARQO_UNSUPPORTED_ORIGINAL_FORMAT: " + filename);
    }

    private static Profile readProfile(Path path) throws IOException {
        if (!Files.isRegularFile(path) || Files.size(path)>64*1024)
            throw new IOException("MARQO_CONFIG_NOT_FOUND_OR_TOO_LARGE: " + path);
        Map<String,Object> root=KAIMarqoJson.object(
                KAIMarqoJson.parse(Files.readString(path, java.nio.charset.StandardCharsets.UTF_8)),"config");
        Map<String,Object> model=KAIMarqoJson.memberObject(root,"model_cfg");
        Map<String,Object> vision=KAIMarqoJson.memberObject(model,"vision_cfg");
        Map<String,Object> text=KAIMarqoJson.memberObject(model,"text_cfg");
        Map<String,Object> pre=KAIMarqoJson.memberObject(root,"preprocess_cfg");
        int dim=KAIMarqoJson.integer(model,"embed_dim");
        int imageSize=KAIMarqoJson.integer(vision,"image_size");
        String arch=KAIMarqoJson.string(vision,"timm_model_name");
        int context=KAIMarqoJson.integer(text,"context_length");
        int width=KAIMarqoJson.integer(text,"width");
        int layers=KAIMarqoJson.integer(text,"layers");
        int heads=KAIMarqoJson.integer(text,"heads");
        int vocab=KAIMarqoJson.integer(text,"vocab_size");
        String resize=KAIMarqoJson.string(pre,"resize_mode");
        String interpolation=KAIMarqoJson.string(pre,"interpolation");
        if (dim != 768 || imageSize != 224 || !arch.equals("vit_base_patch16_siglip_224")
                || context != 64 || width != 768 || layers != 12 || heads != 12 || vocab != 32000
                || !resize.equals("squash") || !interpolation.equals("bicubic"))
            throw new IOException("MARQO_PROFILE_MISMATCH: checkpoint is not the validated Ecommerce B OpenCLIP profile");
        float[] mean=vector(pre,"mean"), std=vector(pre,"std");
        for (int i=0; i<3; i++) {
            if (!Float.isFinite(mean[i]) || !Float.isFinite(std[i]) || std[i] <= 0
                || Math.abs(mean[i]-0.5f)>0.0001f || Math.abs(std[i]-0.5f)>0.0001f)
                throw new IOException("MARQO_PREPROCESS_PROFILE_MISMATCH");
        }
        return new Profile(MODEL_ID,dim,imageSize,arch,context,width,layers,heads,vocab,
                resize,interpolation,mean,std);
    }

    private static float[] vector(Map<String,Object> obj, String field) throws IOException {
        Object v=obj.get(field);
        if (!(v instanceof List<?> list) || list.size()!=3)
            throw new IOException("MARQO_VECTOR_CONFIG_INVALID: " + field);
        float[] out=new float[3];
        for (int i=0; i<3; i++) {
            if (!(list.get(i) instanceof Number n)) throw new IOException("MARQO_VECTOR_CONFIG_INVALID: " + field);
            out[i]=n.floatValue();
        }
        return out;
    }

    private static void validateTensorFamilies(Map<String, TensorInfo> tensors) throws IOException {
        if (tensors.isEmpty()) throw new IOException("MARQO_NO_MODEL_TENSORS");
        boolean visual=false, text=false;
        for (TensorInfo t : tensors.values()) {
            String n=t.name();
            if (n.startsWith("visual.") || n.startsWith("vision_model.")) visual=true;
            if (n.startsWith("text.") || n.startsWith("text_model.") || n.startsWith("transformer.")
                    || n.startsWith("token_embedding.")) text=true;
            if (t.elements() < 0 || t.bytes() < 0) throw new IOException("MARQO_INVALID_TENSOR_METADATA");
        }
        if (!visual || !text) throw new IOException("MARQO_CHECKPOINT_TENSOR_FAMILIES_MISSING: visual="
                + visual + " text=" + text + "; check which original weight format is selected");
    }

    public Profile profile() { return profile; }
    public Path source() { return weights; }
    public String sourceFormat() { return format; }
    public Map<String, TensorInfo> tensors() { return infos; }
    public int tensorCount() { return infos.size(); }
    public long tensorBytes() { long n=0; for (TensorInfo t:infos.values()) n=Math.addExact(n,t.bytes());return n; }
    public synchronized float[] readFloats(String name, long first, int count) throws IOException {
        if (closed) throw new IOException("MARQO_MODEL_WEIGHTS_CLOSED");
        if (sf!=null) return sf.readFloats(name,first,count);
        KAITorchTensor t=pt.get(name);
        if (t==null) throw new IOException("MARQO_MISSING_TENSOR: "+name);
        if (first<0 || count<0 || count>1_000_000 || first>t.size() || count>t.size()-first)
            throw new IOException("MARQO_FLOAT_WINDOW_RANGE: " + name);
        float[] out=new float[count];
        System.arraycopy(t.data(), Math.toIntExact(first), out, 0, count);
        return out;
    }
    @Override public synchronized void close() throws IOException {
        if (!closed) { closed=true; if (sf!=null) sf.close(); }
    }
}
