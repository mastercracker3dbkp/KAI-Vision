package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.*;
import static cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.*;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;

/** Real Java 21 export test, independent of weights, GPU, Python, CSF and KAI GUI. */
public final class KAIVisualLearningMulticlassDatasetSelfTest {
    private static int checks;
    public static void main(String[] args) throws Exception {
        Path temp=Files.createTempDirectory("kai-multiclass-training-export-");
        KAIVisualLearningRepository repo=new KAIVisualLearningRepository(temp.resolve("learning"));
        var ed=repo.edit();
        ed.putCategory("person","Persona");
        ed.putCategory("apple","Manzana");
        ed.putCategory("banana","Plátano");
        ed.putCategory("plant","Planta");
        ed.putCategory("vegetable","Verdura");
        ed.putCategory("flower","Flor");
        ed.putCategory("vehicle","Vehículo");
        ed.putCategory("package","Envase");
        importBox(ed,temp,"train01","group.train","person","person-box",8,8,30,40,Split.TRAIN,Review.APPROVED,Color.GREEN);
        ed.putBox("train01",new Box("apple-box","apple",45,25,12,12));
        ed.setReview("train01",Review.APPROVED);
        importBox(ed,temp,"train02","group.train","plant","plant-box",0,0,20,25,Split.TRAIN,Review.APPROVED,Color.BLUE);
        ed.putBox("train02",new Box("veg-box","vegetable",22,12,15,19));
        ed.setReview("train02",Review.APPROVED);
        importBox(ed,temp,"validate01","group.validate","banana","banana-box",4,4,30,30,Split.VALIDATION,Review.APPROVED,Color.YELLOW);
        importBox(ed,temp,"test01","group.test","person","test-person",30,10,25,45,Split.TEST,Review.APPROVED,Color.RED);
        importBox(ed,temp,"draft01","group.draft","apple","draft-box",0,0,15,20,Split.TRAIN,Review.DRAFT,Color.CYAN);
        importBox(ed,temp,"unassigned01","group.unassigned","package","unassigned-box",8,8,20,20,Split.UNASSIGNED,Review.APPROVED,Color.MAGENTA);
        var source=ed.commit();
        eq(source.revision(),1L,"source revision committed");
        eq(source.samples().size(),6,"mixed training samples");

        ClassMap grouped=new ClassMap(List.of(
                new TrainingClass(0,"persona",List.of("person")),
                new TrainingClass(1,"fruta",List.of("apple","banana")),
                new TrainingClass(2,"planta",List.of("plant")),
                new TrainingClass(3,"verdura",List.of("vegetable")),
                new TrainingClass(4,"flor",List.of("flower")),
                new TrainingClass(5,"vehículo",List.of("vehicle")),
                new TrainingClass(6,"envase",List.of("package"))));
        eq(grouped.classes().size(),7,"seven YOLOX output classes");
        eq(grouped.sourceToIndex().get("banana"),1,"banana collapsed into fruit");
        eq(grouped.sourceToIndex().get("apple"),1,"apple collapsed into fruit");
        eq(grouped.sourceToIndex().get("person"),0,"person class unrelated to detector COCO ID");
        var initial=initialMap(source);
        eq(initial.classes().size(),8,"initial map includes categories");
        eq(initial.sourceToIndex().get("apple"),0,"deterministic initial map sorted by ID");
        var result=export(repo,source.revision(),grouped,Policy.safeDefaults(),temp.resolve("export-1"));
        eq(result.train(),2,"TRAIN count");
        eq(result.validation(),1,"VALIDATION count");
        eq(result.test(),1,"TEST count");
        eq(result.excludedUnreviewed(),1,"draft not exported");
        eq(result.excludedUnassigned(),1,"unassigned excluded");
        eq(result.objects(),6,"approved supervised boxes only");
        eq(result.perClass().get(0),2,"person targets");
        eq(result.perClass().get(1),2,"fruit targets");
        eq(result.perClass().get(2),1,"plant targets");
        eq(result.perClass().get(3),1,"vegetable targets");
        eq(result.perClass().get(4),0,"unused class retained for stable index");
        String labels=Files.readString(result.location().resolve("labels/train/train01.txt"));
        eq(labels.lines().count(),2L,"two labels in multi-object image");
        eq(labels.contains("0 0.2875 0.35 0.375 0.5"),true,"normalized person box correct");
        eq(labels.contains("1 0.6375 0.3875 0.15 0.15"),true,"normalized fruit box correct");
        eq(Files.isRegularFile(result.location().resolve("images/test/test01.png")),true,"test image isolated");
        eq(Files.isRegularFile(result.location().resolve("images/validation/validate01.png")),true,"validation image isolated");
        eq(Files.exists(result.location().resolve("labels/train/draft01.txt")),false,"no training on drafts");
        eq(Files.exists(result.location().resolve("labels/train/unassigned01.txt")),false,"no training on unassigned");
        eq(result.location().resolve("manifest.tsv").toFile().isFile(),true,"export manifest emitted");
        eq(result.location().resolve("classes.sha256").toFile().isFile(),true,"class digest emitted");
        eq(readClassMap(result.location().resolve("classes.tsv")),grouped,"mapping survives disk roundtrip");
        eq(Files.readString(result.location().resolve("manifest.tsv")).contains("SYNTHETIC"),false,
                "no synthetic source in initial bundle");
        KAIVisualLearningMulticlassDataset.main(new String[]{repo.root().toString(),"1",
                temp.resolve("cli-export").toString()});
        eq(Files.isRegularFile(temp.resolve("cli-export/classes.tsv")),true,
                "standalone CLI export created frozen class map");
        var again=export(repo,1,grouped,Policy.safeDefaults(),temp.resolve("export-repeat"));
        eq(result.exportManifestSha256(),again.exportManifestSha256(),"stable deterministic manifest");
        eq(result.classMapSha256(),again.classMapSha256(),"stable class mapping checksum");
        eq(Files.readString(result.location().resolve("manifest.tsv")),
                Files.readString(again.location().resolve("manifest.tsv")),"byte-for-byte deterministic manifest");
        expect(IOException.class,()->export(repo,1,grouped,Policy.safeDefaults(),result.location()),
                "cannot overwrite an exported bundle");
        expect(IllegalArgumentException.class,()->export(repo,1,grouped,Policy.safeDefaults(),repo.root().resolve("out")),
                "cannot write export within repository");
        expect(IllegalArgumentException.class,()->new ClassMap(List.of(new TrainingClass(1,"invalid",List.of("person")))),
                "dense zero-based mapping mandatory");
        expect(IllegalArgumentException.class,()->new ClassMap(List.of(
                new TrainingClass(0,"one",List.of("person")),new TrainingClass(1,"two",List.of("person")))),
                "source category cannot be mapped twice");
        expect(IllegalArgumentException.class,()->new ClassMap(List.of(
                new TrainingClass(0,"same",List.of("person")),new TrainingClass(1,"same",List.of("banana")))),
                "duplicate model label blocked");
        ClassMap missing=new ClassMap(List.of(new TrainingClass(0,"person",List.of("person"))));
        expect(IllegalArgumentException.class,()->export(repo,1,missing,Policy.safeDefaults(),temp.resolve("bad-coverage")),
                "reject unmapped approved annotations");
        eq(Files.exists(temp.resolve("bad-coverage")),false,"failed coverage creates no bundle");

        // A prior export is the authority for IDs: adding a category appends it.
        var extendedEditor=repo.edit();
        extendedEditor.putCategory("tree","Árbol");
        Snapshot revision2=extendedEditor.commit();
        ClassMap extended=grouped.appendNewCategories(revision2);
        eq(extended.sourceToIndex().get("person"),0,"person ID preserved after new category");
        eq(extended.sourceToIndex().get("apple"),1,"fruit ID preserved after new category");
        eq(extended.sourceToIndex().get("tree"),7,"new tree class appended, no reordering");
        eq(extended.classes().get(7).label(),"Árbol","category name can be Unicode");
        eq(extended.appendNewCategories(revision2),extended,"idempotent category extension");
        requireAppendOnly(grouped,extended); checks++;
        expect(IllegalArgumentException.class,()->requireAppendOnly(extended,grouped),
                "refuse dropping old output classes");
        expect(IllegalArgumentException.class,()->requireAppendOnly(grouped,initial),
                "refuse reordering old output channels");
        expect(IllegalArgumentException.class,()->export(repo,1,extended,Policy.safeDefaults(),temp.resolve("wrong-revision")),
                "cannot use future category map with old dataset revision");

        // Synthetic scenes only from approved TRAIN origins, initially DRAFT and excluded.
        var compositor=new KAIVisualLearningSceneGenerator(repo);
        compositor.generate("synthetic01",
                new KAIVisualLearningSceneGenerator.Options(96,64,0xffffff,51L,0.0,
                        KAIVisualLearningSceneGenerator.OpaquePolicy.ALLOW_RECTANGLES),
                List.of(new KAIVisualLearningSceneGenerator.ObjectRequest("train01","apple-box",18,18)));
        var draftScene=repo.current();
        eq(draftScene.sceneLinks().size(),1,"synthetic provenance recorded");
        eq(draftScene.samples().stream().filter(s->s.id().equals("synthetic01")).findFirst().orElseThrow().review(),
                Review.DRAFT,"generated scene requires operator approval");
        var beforeApproval=export(repo,draftScene.revision(),extended,Policy.safeDefaults(),temp.resolve("no-synthetic"));
        eq(beforeApproval.train(),2,"synthetic draft excluded even with includeSynthetic=true");
        var approve=repo.edit();
        approve.setReview("synthetic01",Review.APPROVED);
        var approvedScene=approve.commit();
        var withSynthetic=export(repo,approvedScene.revision(),extended,Policy.safeDefaults(),temp.resolve("with-synthetic"));
        eq(withSynthetic.train(),3,"approved synthetic TRAIN can be exported");
        eq(withSynthetic.objects(),7,"synthetic box included in training labels");
        eq(Files.readString(withSynthetic.location().resolve("manifest.tsv")).contains("SYNTHETIC"),true,
                "synthetic provenance explicit in manifest");
        var disabled=new Policy(false,true,false,true);
        var noSynthetic=export(repo,approvedScene.revision(),extended,disabled,temp.resolve("exclude-synthetic"));
        eq(noSynthetic.train(),2,"policy can exclude synthetics");
        eq(noSynthetic.excludedSynthetic(),1,"synthetic skip explained");
        eq(noSynthetic.objects(),6,"synthetic labels excluded by policy");
        eq(repo.revision(1).samples().size(),6,"original dataset immutable");

        // Positive validation is mandatory by default. Training-only release is rejected.
        var noValidation=repo.edit();
        noValidation.setReview("validate01",Review.DRAFT);
        Snapshot withoutHoldout=noValidation.commit();
        expect(IllegalStateException.class,()->export(repo,withoutHoldout.revision(),extended,
                Policy.safeDefaults(),temp.resolve("bad-no-validation")),
                "training cannot proceed without approved holdout");
        eq(Files.exists(temp.resolve("bad-no-validation")),false,"no validation failure is atomic");

        // The copied images are checked against immutable SHA, not trusted blindly.
        Path sourceImage=repo.assetPath(repo.current().samples().stream()
                .filter(s->s.id().equals("train01")).findFirst().orElseThrow());
        byte[] original=Files.readAllBytes(sourceImage);
        Files.write(sourceImage,"damaged".getBytes(StandardCharsets.UTF_8));
        expect(IOException.class,()->export(repo,approvedScene.revision(),extended,
                Policy.safeDefaults(),temp.resolve("tampered-asset")),"source corruption fails closed");
        eq(Files.exists(temp.resolve("tampered-asset")),false,"tampered image cannot produce bundle");
        Files.write(sourceImage,original);
        Files.writeString(result.location().resolve("classes.tsv"),"CORRUPTED\n");
        expect(IOException.class,()->readClassMap(result.location().resolve("classes.tsv")),
                "tampered class mapping rejected");
        Path classesFile=withSynthetic.location().resolve("classes.tsv");
        String preserved=Files.readString(classesFile);
        Files.writeString(classesFile,preserved.replace("cGVyc29uYQ", "cGVyc29u"));
        expect(IOException.class,()->readClassMap(classesFile),
                "class mapping checksum catches valid-format tampering");
        Files.writeString(classesFile,preserved);

        System.out.println("[KAI-VISION-MULTICLASS-DATASET] PASS checks="+checks+
                " frozenClasses=7 splitIntegrity=true syntheticReview=true normalizedYOLOX=true noCSF=true noTraining=true");
    }

    private static void importBox(KAIVisualLearningRepository.Editor ed,Path base,String imageId,
                                  String group,String categoryId,String boxId,int x,int y,int w,int h,
                                  Split split,Review review,Color color) throws Exception {
        Path input=base.resolve(imageId+".png");
        BufferedImage img=new BufferedImage(80,80,BufferedImage.TYPE_INT_ARGB);
        Graphics2D g=img.createGraphics();
        g.setColor(color);g.fillRect(0,0,80,80);g.setColor(Color.BLACK);
        g.drawLine(0,0,79,79);g.dispose();
        ImageIO.write(img,"png",input.toFile());
        ed.importImage(input,imageId,group);
        ed.setSplit(imageId,split);
        ed.putBox(imageId,new Box(boxId,categoryId,x,y,w,h));
        ed.setReview(imageId,review);
    }
    private static void eq(Object got,Object wanted,String reason) {
        if(!got.equals(wanted)) throw new AssertionError(reason+" | got "+got+", expected "+wanted);
        checks++;
    }
    private static void expect(Class<? extends Throwable> type, Action action,String reason) throws Exception {
        try {action.run();}catch(Throwable t) {
            if(type.isInstance(t)) {checks++;return;}
            throw new AssertionError(reason+" wrong exception: "+t,t);
        }
        throw new AssertionError(reason+" expected "+type.getSimpleName());
    }
    @FunctionalInterface private interface Action {void run()throws Exception;}
}
