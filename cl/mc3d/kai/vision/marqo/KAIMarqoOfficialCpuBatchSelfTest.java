package cl.mc3d.kai.vision.marqo;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** Tests the certification harness, not original Marqo weights or GPU. */
public final class KAIMarqoOfficialCpuBatchSelfTest {
    private static int checks;
    private static void ok(boolean b,String reason){if(!b)throw new AssertionError(reason);checks++;}
    @FunctionalInterface interface Trial{void execute()throws Exception;}
    private static void rejects(Trial t,String expected)throws Exception{
        try{t.execute();}catch(Exception e){
            if(!e.toString().contains(expected))throw new AssertionError("wrong rejection: "+e,e);
            checks++;return;
        }
        throw new AssertionError("must reject "+expected);
    }
    public static void main(String[] args)throws Exception {
        Path dir=Files.createTempDirectory("kai-marqo-i10-");
        Path imageA=dir.resolve("image-a.png"),imageB=dir.resolve("image-b.png");
        Files.write(imageA,new byte[]{1,2,3});Files.write(imageB,new byte[]{4,5,6});
        Path golden=dir.resolve("raw.txt");
        StringBuilder vec=new StringBuilder("1.0");for(int i=1;i<768;i++)vec.append(' ').append('0');
        Files.writeString(golden,vec.toString(),StandardCharsets.UTF_8);
        String imageASha=KAIMarqoFieldCertification.sha256(imageA);
        String imageBSha=KAIMarqoFieldCertification.sha256(imageB);
        String goldenSha=KAIMarqoFieldCertification.sha256(golden);
        String first="image-a.png\t"+imageASha+"\traw.txt\t"+goldenSha+"\t"+KAIMarqoOfficialCpuBatch.REFERENCE;
        String second="image-b.png\t"+imageBSha+"\traw.txt\t"+goldenSha+"\t"+KAIMarqoOfficialCpuBatch.REFERENCE;
        Path manifest=dir.resolve("ref.tsv");
        Files.writeString(manifest,KAIMarqoOfficialCpuBatch.HEADER+"\n"+first+"\n"+second+"\n");
        ok(KAIMarqoOfficialCpuBatch.readManifest(manifest).size()==2,"two valid independent inputs");
        Files.writeString(imageB,"tampered");
        rejects(()->KAIMarqoOfficialCpuBatch.readManifest(manifest),"SHA256_MISMATCH");
        Files.write(imageB,new byte[]{4,5,6});
        Files.writeString(manifest,KAIMarqoOfficialCpuBatch.HEADER+"\n"+first+"\n"+first+"\n");
        rejects(()->KAIMarqoOfficialCpuBatch.readManifest(manifest),"DUPLICATE_TEST_IMAGE");
        Files.writeString(manifest,KAIMarqoOfficialCpuBatch.HEADER+"\n"+first.replace(KAIMarqoOfficialCpuBatch.REFERENCE,"pytorch")+"\n"+second+"\n");
        rejects(()->KAIMarqoOfficialCpuBatch.readManifest(manifest),"PROVENANCE_OR_COLUMNS_INVALID");
        Files.writeString(manifest,KAIMarqoOfficialCpuBatch.HEADER+"\n"+first+"\n"+second+"\n");
        Path report=dir.resolve("result.tsv");
        KAIMarqoOfficialCpuBatch.writeAtomic(report,List.of("HEADER","PASS"));
        ok(Files.readString(report).equals("HEADER\nPASS\n"),"atomic evidence output");
        KAIMarqoOfficialCpuBatch.writeAtomic(report,List.of("REPLACE"));
        ok(Files.readString(report).equals("REPLACE\n"),"atomic replacement");
        float[] a=new float[768],b=new float[768];a[0]=1;b[0]=1;
        ok(KAIMarqoOfficialCpuBatch.deterministicMaxAbs(a,b)==0,"deterministic equal embeddings");
        b[0]=.8f;
        ok(KAIMarqoOfficialCpuBatch.deterministicMaxAbs(a,b)>.1,"nondeterminism detected");
        rejects(()->KAIMarqoOfficialCpuBatch.requireOfficialOriginal(dir),"ORIGINAL_OPENCLIP_SAFETENSORS_REQUIRED");
        rejects(()->KAIMarqoOfficialCpuBatch.main(new String[0]),"Usage:");
        ok(!KAIMarqoAvailability.available(),"production disabled");
        System.out.println("[KAI-MARQO-ITER10] PASS checks="+checks+
            " independentGolden=REQUIRED officialWeightExecuted=false cameraDecision=false owner=KAI");
    }
}
