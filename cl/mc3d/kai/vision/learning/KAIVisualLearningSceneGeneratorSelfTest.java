package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Box;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Review;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Split;
import cl.mc3d.kai.vision.learning.KAIVisualLearningSceneGenerator.ObjectRequest;
import cl.mc3d.kai.vision.learning.KAIVisualLearningSceneGenerator.Options;
import cl.mc3d.kai.vision.learning.KAIVisualLearningSceneGenerator.OpaquePolicy;
import java.awt.Color;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;

/** Pure Java 21, headless scene generation, provenance and fail-closed tests. */
public final class KAIVisualLearningSceneGeneratorSelfTest {
    private static int checks;
    public static void main(String[] args) throws Exception {
        Path dir = Files.createTempDirectory("kai-scene-generator-");
        Path apple = create(dir,"apple.png",new Color(230,15,25),false);
        Path tree = create(dir,"tree.png",new Color(10,160,25),false);
        Path opaque = create(dir,"opaque.png",new Color(70,80,90),true);
        Path holdout = create(dir,"holdout.png",new Color(30,30,210),false);
        KAIVisualLearningRepository repo = new KAIVisualLearningRepository(dir.resolve("corpus"));
        var init = repo.edit();
        init.putCategory("apple","Manzana").putCategory("tree","Arbol")
                .putCategory("product","Producto");
        init.importImage(apple,"source.apple","garden-group");
        init.importImage(tree,"source.tree","garden-group");
        init.importImage(opaque,"source.opaque","store-group");
        init.importImage(holdout,"source.holdout","holdout-group");
        init.putBox("source.apple",new Box("apple.1","apple",12,10,32,34));
        init.putBox("source.tree",new Box("tree.1","tree",12,10,32,34));
        init.putBox("source.opaque",new Box("prod.1","product",12,10,32,34));
        init.putBox("source.holdout",new Box("holdout.1","apple",12,10,32,34));
        for (String id:List.of("source.apple","source.tree","source.opaque","source.holdout"))
            init.setReview(id,Review.APPROVED);
        for (String id:List.of("source.apple","source.tree","source.opaque"))
            init.setSplit(id,Split.TRAIN);
        init.setSplit("source.holdout",Split.VALIDATION);
        eq(init.commit().revision(),1L,"First revision");
        var compositor = new KAIVisualLearningSceneGenerator(repo);
        var reqs = List.of(new ObjectRequest("source.apple","apple.1",33,37),
                new ObjectRequest("source.tree","tree.1",30,35));
        var options = Options.safeDefaults(280,140,424242L);
        var scene = compositor.generate("scene.01",options,reqs);
        eq(scene.revision(),2L,"First generated revision");
        eq(scene.boxes().size(),2,"Two objects in scene");
        var latest = repo.current();
        eq(latest.sceneLinks().size(),1,"One scene link");
        eq(latest.sceneLinks().get(0).sourceRevision(),1L,"Pinned source revision");
        eq(latest.sceneLinks().get(0).seed(),424242L,"Pinned random seed");
        eq(latest.sceneLinks().get(0).backgroundRgb(),0xf2f2f2,"Background settings in manifest");
        eq(latest.sceneLinks().get(0).opaquePolicy(),"ALPHA_REQUIRED","Alpha policy in manifest");
        eq(latest.sceneLinks().get(0).objects().get(0).sourceRegion(),
                new Box("apple.1","apple",12,10,32,34),"Source crop geometry retained");
        var picture = latest.samples().stream().filter(s->s.id().equals("scene.01")).findFirst().orElseThrow();
        eq(picture.review(),Review.DRAFT,"Synthetic scene requires review");
        eq(picture.split(),Split.TRAIN,"Synthetic scene is TRAIN only");
        eq(picture.format(),"png","Synthetic scene is png");
        eq(picture.width(),280,"Scene canvas width");
        eq(picture.height(),140,"Scene canvas height");
        eq(picture.boxes(),scene.boxes(),"Scene geometry persisted");
        eq(latest.sceneLinks().get(0).objects().get(0).sourceSha256(),
                latest.samples().stream().filter(s->s.id().equals("source.apple")).findFirst().orElseThrow().sha256(),
                "Source hash recorded");
        eq(latest.sceneLinks().get(0).objects().get(0).rectangularPaste(),false,"Transparent source recorded");
        BufferedImage output = ImageIO.read(repo.assetPath(picture).toFile());
        eq(output.getWidth(),280,"Encoded picture width");
        eq(output.getRGB(0,0)&0xffffff,0xf2f2f2,"Background preserved");
        repo.verifyAssets(latest);
        checks++;
        var another = compositor.generate("scene.02",options,reqs);
        eq(scene.imageSha256(),another.imageSha256(),"Same seed and sources are pixel-stable");
        eq(repo.current().sceneLinks().size(),2,"Two synthetic links");
        eq(another.revision(),3L,"Second generated revision");
        expect(IllegalArgumentException.class,()->compositor.generate("x",options,List.of()),"Empty request forbidden");
        expect(IllegalStateException.class,()->compositor.generate("holdout.scn",options,List.of(
                new ObjectRequest("source.holdout","holdout.1",20,20))),"VAL data cannot enter TRAIN");
        expect(IllegalArgumentException.class,()->compositor.generate("unknown.scn",options,List.of(
                new ObjectRequest("source.tree","missing",20,20))),"Unannotated region rejected");
        expect(IllegalArgumentException.class,()->compositor.generate("opaque.scn",options,List.of(
                new ObjectRequest("source.opaque","prod.1",30,35))),"Opaque crop opt-in required");
        var rectangleOptIn = new Options(100,90,0xffffff,5L,0,OpaquePolicy.ALLOW_RECTANGLES);
        var rectScene = compositor.generate("opaque.explicit",rectangleOptIn,List.of(
                new ObjectRequest("source.opaque","prod.1",30,35)));
        eq(rectScene.sources().get(0).rectangularPaste(),true,"Opaque paste visibly identified in provenance");
        var tooSmall = Options.safeDefaults(40,40,8L);
        expect(IllegalArgumentException.class,()->compositor.generate("bad.placement",tooSmall,List.of(
                new ObjectRequest("source.apple","apple.1",38,38),
                new ObjectRequest("source.tree","tree.1",38,38))),"Overcrowded scene rejected");
        eq(repo.current().revision(),4L,"Failed generations never commit a new HEAD");
        var moveScene=repo.edit();
        moveScene.setSplit("scene.01",Split.TEST);
        expect(IllegalStateException.class,moveScene::commit,"Synthetic scene cannot enter TEST");
        var editScene=repo.edit();
        editScene.removeBox("scene.01","synth-001");
        expect(IllegalStateException.class,editScene::commit,"Cannot lose generated annotation provenance");
        var redrawSource=repo.edit();
        redrawSource.putBox("source.apple",new Box("apple.1","apple",11,10,33,34));
        redrawSource.setReview("source.apple",Review.APPROVED);
        expect(IllegalStateException.class,redrawSource::commit,
                "Source bounding box cannot silently change after generation");
        var alterSource=repo.edit();
        alterSource.setSplit("source.apple",Split.VALIDATION);
        expect(IllegalStateException.class,alterSource::commit,"Source used by scene cannot change split");
        var removeSource=repo.edit();
        removeSource.removeImage("source.apple");
        expect(IllegalStateException.class,removeSource::commit,"Scene retains original source links");
        var close = repo.edit();
        close.removeImage("scene.01");
        eq(close.commit().sceneLinks().size(),2,"Removing a scene removes its provenance link");
        eq(repo.current().sourceLinks().size(),0,"No invented Marqo links");
        var back = repo.restore(3);
        eq(back.sceneLinks().size(),2,"Restore preserves synthetic provenance");
        eq(back.sceneLinks().get(0).objects().size(),2,"Restore source objects");
        var reopened=new KAIVisualLearningRepository(repo.root());
        eq(reopened.current().sceneLinks().size(),2,"Reopen preserved scene provenance");
        reopened.verifyAssets(reopened.current());
        checks++;
        System.out.println("[KAI-VISION-SYNTHETIC-SCENES] PASS checks="+checks+
                " mixedClasses=2 deterministic=true reviewRequired=true trainOnly=true noCSF=true");
    }
    private static Path create(Path folder,String name,Color color,boolean opaque) throws IOException {
        BufferedImage image=new BufferedImage(64,60,BufferedImage.TYPE_INT_ARGB);
        for (int y=0;y<image.getHeight();y++) for (int x=0;x<image.getWidth();x++)
            image.setRGB(x,y,opaque ? 0xffe5e5e5 : 0);
        for (int y=15;y<42;y++)for(int x=17;x<40;x++)image.setRGB(x,y,color.getRGB());
        Path output=folder.resolve(name);
        if (!ImageIO.write(image,"png",output.toFile())) throw new IOException("Missing PNG encoder");
        return output;
    }
    private static void eq(Object actual,Object expected,String label) {
        if(!actual.equals(expected))throw new AssertionError(label+": "+actual+" vs "+expected);
        checks++;
    }
    private static void expect(Class<? extends Throwable> kind,Action op,String label)throws Exception {
        try {op.run();}catch(Throwable thrown) {
            if(!kind.isInstance(thrown))throw new AssertionError(label+": wrong exception",thrown);
            checks++;return;
        }
        throw new AssertionError(label+": expected "+kind.getSimpleName());
    }
    @FunctionalInterface interface Action { void run() throws Exception; }
}
