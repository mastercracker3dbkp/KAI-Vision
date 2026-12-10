package cl.mc3d.kai.vision.marqo;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** Tiny prebuilt torch.save fixture for the existing restricted KAI-Engine loader. */
public final class KAIMarqoTorchSelfTest {
    private KAIMarqoTorchSelfTest() {}
    public static void main(String[] args) throws Exception {
        if (args.length != 1) throw new AssertionError("fixture path required");
        Path fixture = Path.of(args[0]);
        Path dir = Files.createTempDirectory("kai-marqo-torch-");
        String previous = System.getProperty("kai.vision.marqo.torch.maxCheckpointBytes");
        try {
            String config="""
                    {"model_cfg":{"embed_dim":768,"vision_cfg":{"image_size":224,
                    "timm_model_name":"vit_base_patch16_siglip_224"},
                    "text_cfg":{"context_length":64,"width":768,"layers":12,"heads":12,
                    "vocab_size":32000}},"preprocess_cfg":{"mean":[0.5,0.5,0.5],
                    "std":[0.5,0.5,0.5],"interpolation":"bicubic","resize_mode":"squash"}}
                    """;
            Path cfg = Files.writeString(dir.resolve("open_clip_config.json"), config);
            Path weights = Files.copy(fixture,dir.resolve("open_clip_pytorch_model.bin"));
            try { KAIMarqoModelWeights.open(cfg,weights); throw new AssertionError("no memory guard"); }
            catch (IOException ok) { if (!ok.getMessage().contains("MARQO_TORCH_EAGER_MEMORY_GUARD")) throw ok; }
            System.setProperty("kai.vision.marqo.torch.maxCheckpointBytes",Long.toString(Files.size(weights)+100));
            try (KAIMarqoModelWeights reader=KAIMarqoModelWeights.open(cfg,weights)) {
                if (!reader.sourceFormat().equals("PYTORCH_ZIP_DIRECT_EAGER")) throw new AssertionError("Torch format");
                float[] x=reader.readFloats("visual.trunk.patch_embed.proj.weight",0,2);
                float[] y=reader.readFloats("text.token_embedding.weight",0,2);
                if(x[0]!=1.5f || x[1]!=-2.25f || y[0]!=1f || y[1]!=-2f)
                    throw new AssertionError("torch bytes or fp conversion");
                if (reader.tensors().containsKey("optimizer.bad"))
                    throw new AssertionError("nonfloating tensor not skipped");
            }
            System.out.println("[KAI-MARQO-TORCH-ITERATION-2] PASS originalPTH=true loader=KAI-Engine"
                    + " eagerMemoryGuard=true noPythonRuntime=true");
        } finally {
            if (previous == null) System.clearProperty("kai.vision.marqo.torch.maxCheckpointBytes");
            else System.setProperty("kai.vision.marqo.torch.maxCheckpointBytes",previous);
            try (var stream=Files.walk(dir)) {
                stream.sorted(java.util.Comparator.reverseOrder()).forEach(p->{
                    try { Files.deleteIfExists(p); } catch (IOException e) { throw new java.io.UncheckedIOException(e); }
                });
            }
        }
    }
}
