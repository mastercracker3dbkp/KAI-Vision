package cl.mc3d.kai.vision.marqo;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Offline tests for certification harness itself. No checkpoint or CUDA claims. */
public final class KAIMarqoFieldCertificationSelfTest {
    private static int n;
    private static void ok(boolean success,String msg){if(!success)throw new AssertionError(msg);n++;}
    @FunctionalInterface interface Step {void run()throws Exception;}
    private static void rejects(Step op,String message)throws Exception{
        try{op.run();}catch(Exception expected){n++;return;}throw new AssertionError(message);
    }
    private static float[] basis(int axis) {float[] x=new float[768];x[axis]=1;return x;}
    public static void main(String[] args)throws Exception{
        var x=basis(0);var y=basis(0);
        var p=KAIMarqoFieldCertification.parity(x,y);
        ok(p.cosine()>0.99999&&p.maxAbs()==0&&p.rms()==0,"identical");
        y[0]=0.9f;
        p=KAIMarqoFieldCertification.parity(x,y);
        ok(p.cosine()>0.99999&&p.maxAbs()>.02,"magnitude mismatch detectable");
        final var bad=p;
        rejects(()->KAIMarqoFieldCertification.assertParity(bad),"golden mismatch rejected");
        ok(KAIMarqoFieldCertification.percentile(List.of(1L,3L,5L,8L),50)==3,"p50");
        ok(KAIMarqoFieldCertification.percentile(List.of(1L,3L,5L,8L),95)==8,"p95");
        ok(KAIMarqoFieldCertification.percentile(List.of(),95)==0,"empty percentiles");
        Path dir=Files.createTempDirectory("marqo-field-qa-");
        Path ref=dir.resolve("golden.txt");
        List<String> values=new ArrayList<>();for(float f:basis(2))values.add(Float.toString(f));
        Files.writeString(ref,String.join(" ",values));
        ok(KAIMarqoFieldCertification.vector(ref).length==768,"golden length");
        Files.writeString(ref,"1 2");
        rejects(()->KAIMarqoFieldCertification.vector(ref),"bad golden rejected");
        rejects(()->KAIMarqoFieldCertification.inside(dir,"../illegal.png"),"traversal rejected");
        rejects(()->KAIMarqoFieldCertification.inside(dir,"abs:C:\\file"),"windows path rejected");
        Path input=dir.resolve("dataset.tsv");Files.writeString(input,"split\tsku\timage\tgolden\n",StandardCharsets.UTF_8);
        rejects(()->KAIMarqoFieldCertification.manifest(input),"small test data rejected");
        rejects(()->KAIMarqoFieldCertification.main(new String[0]),"explicit cli required");
        ok(!KAIMarqoAvailability.available(),"production remains disabled");
        System.out.println("[KAI-MARQO-ITER9] PASS assertions="+n+" productionCertified=false owner=KAI");
    }
}
