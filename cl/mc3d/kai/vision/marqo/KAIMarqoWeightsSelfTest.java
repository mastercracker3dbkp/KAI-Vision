package cl.mc3d.kai.vision.marqo;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.zip.ZipFile;

/** Reproducible original-format tensor/config tests; intentionally no inference. */
public final class KAIMarqoWeightsSelfTest {
    private KAIMarqoWeightsSelfTest() { }

    private static String config(String architecture) {
        return """
                {"model_cfg":{"embed_dim":768,"vision_cfg":{"image_size":224,
                "timm_model_name":"%s"},"text_cfg":{"context_length":64,
                "vocab_size":32000,"width":768,"heads":12,"layers":12}},
                "preprocess_cfg":{"mean":[0.5,0.5,0.5],"std":[0.5,0.5,0.5],
                "interpolation":"bicubic","resize_mode":"squash"}}
                """.formatted(architecture);
    }

    private static Path createSafetensors(Path file, String header, byte[] data) throws IOException {
        byte[] h=header.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        ByteBuffer b=ByteBuffer.allocate(8+h.length+data.length).order(ByteOrder.LITTLE_ENDIAN);
        b.putLong(h.length).put(h).put(data);
        return Files.write(file,b.array());
    }

    private static String header(long end1, long end2) {
        return """
                {"__metadata__":{"format":"pt"},
                "visual.trunk.patch_embed.proj.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,%d]},
                "text.token_embedding.weight":{"dtype":"F16","shape":[2],"data_offsets":[%d,%d]}}
                """.formatted(end1,end1,end2);
    }

    private static void expectReject(String expectedCode, ThrowingRunnable fn) throws Exception {
        try { fn.run(); }
        catch (IOException e) {
            if (e.getMessage()!=null && e.getMessage().contains(expectedCode)) return;
            throw new AssertionError("wrong error expected="+expectedCode+" actual="+e,e);
        }
        throw new AssertionError("accepted invalid fixture: "+expectedCode);
    }
    private interface ThrowingRunnable { void run() throws Exception; }
    private static void check(boolean v,String problem) { if (!v) throw new AssertionError(problem); }

    public static void main(String[] args) throws Exception {
        Path dir=Files.createTempDirectory("kai-marqo-iter2-");
        try {
            Path cfg=dir.resolve("open_clip_config.json");
            Files.writeString(cfg,config("vit_base_patch16_siglip_224"));
            byte[] numbers=ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
                    .putFloat(1.5f).putFloat(-2.25f).putShort((short)0x3c00).putShort((short)0xc000).array();
            Path model=createSafetensors(dir.resolve("open_clip_model.safetensors"),header(8,12),numbers);
            try (KAIMarqoModelWeights m=KAIMarqoModelWeights.open(dir)) {
                check(m.tensorCount()==2,"tensor count");
                check(m.tensorBytes()==12,"data size");
                check(m.profile().embeddingDimensions()==768,"embedding dimension");
                check(m.profile().imageSize()==224,"visual size");
                check(m.sourceFormat().equals("SAFETENSORS_DIRECT_LAZY"),"format");
                float[] visual=m.readFloats("visual.trunk.patch_embed.proj.weight",0,2);
                float[] text=m.readFloats("text.token_embedding.weight",0,2);
                check(visual[0]==1.5f && visual[1]==-2.25f,"f32 values");
                check(text[0]==1f && text[1]==-2f,"f16 values");
                expectReject("MARQO_FLOAT_WINDOW_RANGE",()->m.readFloats("text.token_embedding.weight",1,2));
            }
            expectReject("MARQO_MODEL_WEIGHTS_CLOSED",()->{
                KAIMarqoModelWeights w=KAIMarqoModelWeights.open(dir);
                w.close(); w.readFloats("visual.trunk.patch_embed.proj.weight",0,1);
            });
            Files.writeString(cfg,config("vit_large_patch16_siglip_256"));
            expectReject("MARQO_PROFILE_MISMATCH",()->KAIMarqoModelWeights.open(dir));
            Files.writeString(cfg,config("vit_base_patch16_siglip_224"));
            createSafetensors(model,header(9,12),numbers);
            expectReject("MARQO_SAFETENSORS_SHAPE_OFFSET_MISMATCH",()->KAIMarqoModelWeights.open(dir));
            createSafetensors(model,header(8,12),numbers);
            createSafetensors(model,header(8,12).replace("\"F32\"","\"Q4_UNKNOWN\""),numbers);
            expectReject("MARQO_SAFETENSORS_UNSUPPORTED_DTYPE",()->KAIMarqoModelWeights.open(dir));
            createSafetensors(model,header(8,12),numbers);
            Path torch=dir.resolve("open_clip_pytorch_model.bin");
            Files.delete(model);
            Files.writeString(torch,"invalid PyTorch ZIP");
            expectReject("MARQO_TORCH_EAGER_MEMORY_GUARD",()->KAIMarqoModelWeights.open(dir));
            check(!KAIMarqoAvailability.available(),"weight reader must not claim encoder readiness");
            System.out.println("[KAI-MARQO-ITERATION-2] PASS config=B768-224 safetensors=lazy"
                    + " f32=true f16=true corruptReject=true torchAdmission=true encoderUnavailable=true");
        } finally {
            try (var paths=Files.walk(dir)) {
                paths.sorted(java.util.Comparator.reverseOrder()).forEach(p->{
                    try { Files.deleteIfExists(p); } catch (IOException x) { throw new RuntimeException(x); }
                });
            }
        }
    }
}
