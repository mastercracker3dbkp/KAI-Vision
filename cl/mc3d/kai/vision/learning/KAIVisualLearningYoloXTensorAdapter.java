package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIYoloXFrozenDatasetReader.*;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;
import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;

/**
 * Iteration 12/18: audited, read-only bridge from the iteration-11 approved
 * YOLOX/Marqo supervision bundle to real image tensors and detection targets.
 * Pixel layout agrees with KAIYoloXVehicleDetector's YOLOX preprocessing:
 * top-left letterbox, BGR planar NCHW, float values in [0,255], no /255.
 *
 * This is a DATA/TENSOR adapter, NOT a CSPDarknet/PAN/YOLOX backpropagation
 * implementation and NOT a producer of ONNX weights. In particular it never
 * trains the existing production model or modifies CUDA/CPU inference.
 */
public final class KAIVisualLearningYoloXTensorAdapter {
    public static final String FORMAT = "KAI-YOLOX-APPROVED-TENSOR-1";
    public enum Partition { TRAIN, VALIDATION, TEST }
    public record Options(int width, int height, int maxDecodedPixels) {
        public Options {
            if(width < 32 || height < 32 || width > 1280 || height > 1280 ||
               width % 32 != 0 || height % 32 != 0 ||
               maxDecodedPixels < 1 || maxDecodedPixels > 16_000_000)
                throw new IllegalArgumentException("Unsafe YOLOX tensor geometry");
        }
        public static Options standard() { return new Options(640,640,16_000_000); }
    }
    public record Target(int classChannel,float centerX,float centerY,float width,float height) {
        public Target {
            if(classChannel < 0 || !Float.isFinite(centerX) || !Float.isFinite(centerY) ||
                    !Float.isFinite(width) || !Float.isFinite(height) || width <= 0 || height <= 0)
                throw new IllegalArgumentException("Invalid YOLOX target");
        }
    }
    public record Tensor(String sampleId, Partition partition, int channels, int width, int height,
                         float[] bgrNchw, float resizeScale, List<Target> targets,
                         double advisoryWeight, String sourceSha256) {
        public Tensor {
            bgrNchw=bgrNchw.clone(); targets=List.copyOf(targets);
            if(channels!=3 || bgrNchw.length!=(long)channels*width*height)
                throw new IllegalArgumentException("Invalid tensor layout");
        }
        @Override public float[] bgrNchw() {return bgrNchw.clone();}
    }
    public record Batch(List<Tensor> samples, Partition partition) {
        public Batch {
            samples=List.copyOf(samples);
            if(samples.isEmpty() || samples.stream().anyMatch(t->t.partition()!=partition))
                throw new IllegalArgumentException("Mixed or empty tensor batch");
        }
    }
    private record Advisory(int classChannel,double weight,String expectedImageSha) {}
    private final Bundle frozen;
    private final Options options;
    private final Map<String,Sample> samples;
    private final Map<String,String> imageHashes;
    private final Map<String,Map<Integer,Advisory>> training;
    private final String bundleSha256;

    private KAIVisualLearningYoloXTensorAdapter(Bundle frozen,Options options,
        Map<String,Sample> samples,Map<String,String> imageHashes,
        Map<String,Map<Integer,Advisory>> training,String bundleSha256) {
        this.frozen=frozen;this.options=options;this.samples=Map.copyOf(samples);
        this.imageHashes=Map.copyOf(imageHashes);
        Map<String,Map<Integer,Advisory>> copy=new HashMap<>();
        training.forEach((k,v)->copy.put(k,Map.copyOf(v)));
        this.training=Map.copyOf(copy);this.bundleSha256=bundleSha256;
    }
    public String bundleSha256(){return bundleSha256;}
    public int classCount(){return frozen.classes().classes().size();}
    public String classMapSha256(){return frozen.classMapSha256();}
    public long sourceRevision(){return frozen.sourceRevision();}
    public int sampleCount(Partition part){return (int)samples.values().stream().filter(s->part(s.split())==part).count();}

    /** Only accepts a strict, human-approved READY publication from iteration 11. */
    public static KAIVisualLearningYoloXTensorAdapter open(Path published, Options options) throws IOException {
        Objects.requireNonNull(published);Objects.requireNonNull(options);
        Path root=published.toAbsolutePath().normalize();
        if(!Files.isDirectory(root,LinkOption.NOFOLLOW_LINKS) || Files.isSymbolicLink(root))
            throw new IOException("Missing or symlinked approved dataset");
        String manifest=readSmall(root,"bundle-manifest.tsv",2_000_000);
        String manifestSha=sha(manifest.getBytes(StandardCharsets.UTF_8));
        if(!manifestSha.equals(readSmall(root,"bundle.sha256",128).trim()))
            throw new IOException("Approved bundle manifest has changed");
        String scheduleSha=singleManifestSha(manifest,"SUPERVISION");
        String qualitySha=singleManifestSha(manifest,"SUPERVISION_QUALITY");
        String schedule=readSmall(root,"supervision/schedule.tsv",20_000_000);
        String quality=readSmall(root,"supervision/quality.tsv",2_000_000);
        if(!scheduleSha.equals(sha(schedule.getBytes(StandardCharsets.UTF_8))) ||
           !qualitySha.equals(sha(quality.getBytes(StandardCharsets.UTF_8))) ||
           !quality.contains("\nVERDICT\tREADY\n") || quality.contains("\nISSUE\t"))
            throw new IOException("Supervision audit is not intact and READY");
        Bundle frozen=KAIYoloXFrozenDatasetReader.open(root.resolve("yolox"));
        if(!quality.contains("\nCLASSES\t"+frozen.classMapSha256()+"\n") ||
           !schedule.contains("\nCLASSES\t"+frozen.classMapSha256()+"\n") ||
           !schedule.contains("\nSOURCE\t"+frozen.sourceRevision()+"\t"))
            throw new IOException("Supervision and YOLOX revision/class map disagree");
        Map<String,Sample> samples=new HashMap<>();Map<String,String> hashes=new HashMap<>();
        for(Sample s:frozen.samples()) {
            if(samples.putIfAbsent(s.id(),s)!=null)throw new IOException("Duplicate dataset sample");
            hashes.put(s.id(),shaFile(s.image()));
        }
        Map<String,Map<Integer,Advisory>> train=new HashMap<>();
        String[] rows=schedule.split("\n");
        if(rows.length<4 || !rows[0].equals("KAI-YOLOX-MARQO-SUPERVISION-1"))
            throw new IOException("Unrecognized supervision schedule");
        int entries=0;
        for(String row:rows) {
            if(!row.startsWith("SAMPLE\t"))continue;
            String[] fields=row.split("\t",-1);
            if(fields.length!=9)throw new IOException("Invalid supervision sample");
            String id=decode(fields[1]);
            Sample s=samples.get(id);
            if(s==null || s.split()!=Split.TRAIN)throw new IOException("Supervision contains non-training image");
            String digest=fields[2];
            if(!digest.equals(hashes.get(id)))throw new IOException("Supervision image SHA mismatch");
            int cls;double weight;
            try {cls=Integer.parseInt(fields[3]);weight=Double.parseDouble(fields[8]);}
            catch(NumberFormatException e){throw new IOException("Invalid supervision class or weight",e);}
            if(cls<0 || cls>=frozen.classes().classes().size() || !Double.isFinite(weight) ||
                    weight < 1 || weight > 10 || s.labels().stream().noneMatch(l->l.classId()==cls))
                throw new IOException("Unapproved or invalid supervision class");
            for(int k=4;k<=7;k++)decode(fields[k]);
            var byClass=train.computeIfAbsent(id,k->new HashMap<>());
            if(byClass.putIfAbsent(cls,new Advisory(cls,weight,digest))!=null)
                throw new IOException("Duplicate schedule row");
            entries++;
        }
        if(entries==0)throw new IOException("Empty supervision schedule");
        for(Sample s:frozen.forSplit(Split.TRAIN))
            for(Label l:s.labels())if(!train.containsKey(s.id()) || !train.get(s.id()).containsKey(l.classId()))
                throw new IOException("TRAIN box lacks approved supervision: "+s.id());
        return new KAIVisualLearningYoloXTensorAdapter(frozen,options,samples,hashes,train,manifestSha);
    }

    /** No implicit holdout training; callers must explicitly request a validation/test tensor. */
    public Tensor validationTensor(String id){return tensorUnchecked(id,Partition.VALIDATION);}
    public Tensor testTensor(String id){return tensorUnchecked(id,Partition.TEST);}
    public Tensor trainTensor(String id){return tensorUnchecked(id,Partition.TRAIN);}
    private Tensor tensorUnchecked(String id,Partition requested) {
        try{return tensor(id,requested);}catch(IOException e){throw new IllegalStateException("Dataset image changed/invalid: "+id,e);}
    }
    public Batch trainBatch(List<String> ids) {
        if(ids==null || ids.isEmpty() || ids.size()>32)throw new IllegalArgumentException("Bad batch size");
        List<Tensor> out=new ArrayList<>(ids.size());
        for(String id:ids)out.add(trainTensor(id));
        return new Batch(out,Partition.TRAIN);
    }
    public List<String> ids(Partition part) {
        return samples.values().stream().filter(s->part(s.split())==part).map(Sample::id).sorted().toList();
    }
    public List<String> trainOrder(long seed) {
        List<String> ids=new ArrayList<>(ids(Partition.TRAIN));
        Collections.shuffle(ids,new Random(seed));
        return List.copyOf(ids);
    }
    private Tensor tensor(String id,Partition requested) throws IOException {
        Sample s=samples.get(id);
        if(s==null || part(s.split())!=requested)
            throw new IllegalArgumentException("Sample not in requested partition: "+id);
        if(Files.isSymbolicLink(s.image()) || !Files.isRegularFile(s.image(),LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Dataset image is not a regular file");
        long size=Files.size(s.image());
        if(size<1 || size>40_000_000)throw new IOException("Image bytes limit exceeded");
        byte[] bytes=Files.readAllBytes(s.image());
        if(!sha(bytes).equals(imageHashes.get(id)))throw new IOException("Dataset changed after freeze");
        BufferedImage decoded;
        try(ImageInputStream stream=ImageIO.createImageInputStream(new ByteArrayInputStream(bytes))) {
            if(stream==null)throw new IOException("Unreadable image");
            Iterator<ImageReader> readers=ImageIO.getImageReaders(stream);
            if(!readers.hasNext())throw new IOException("No decoder for image");
            ImageReader reader=readers.next();
            try {
                reader.setInput(stream,true,true);
                int w=reader.getWidth(0),h=reader.getHeight(0);
                if(w!=s.imageWidth() || h!=s.imageHeight() || (long)w*h>options.maxDecodedPixels())
                    throw new IOException("Image geometry differs from verified manifest");
                decoded=reader.read(0);
            } finally {reader.dispose();}
        }
        int width=options.width(),height=options.height();
        float scale=Math.min(width/(float)decoded.getWidth(),height/(float)decoded.getHeight());
        int rw=Math.max(1,(int)(decoded.getWidth()*scale));
        int rh=Math.max(1,(int)(decoded.getHeight()*scale));
        BufferedImage canvas=new BufferedImage(width,height,BufferedImage.TYPE_INT_RGB);
        Graphics2D g=canvas.createGraphics();
        try {
            g.setColor(new Color(114,114,114));g.fillRect(0,0,width,height);
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(decoded,0,0,rw,rh,null);
        } finally {g.dispose();}
        int plane=width*height;
        float[] data=new float[3*plane];
        int[] rgb=canvas.getRGB(0,0,width,height,null,0,width);
        for(int i=0;i<plane;i++) {
            data[i]=rgb[i]&255;data[plane+i]=(rgb[i]>>>8)&255;data[2*plane+i]=(rgb[i]>>>16)&255;
        }
        List<Target> boxes=new ArrayList<>();
        for(Label b:s.labels()) {
            float x=(float)(b.cx()*s.imageWidth()*scale),y=(float)(b.cy()*s.imageHeight()*scale);
            float w=(float)(b.width()*s.imageWidth()*scale),h=(float)(b.height()*s.imageHeight()*scale);
            boxes.add(new Target(b.classId(),x,y,w,h));
        }
        double advisory=1;
        if(requested==Partition.TRAIN) {
            Map<Integer,Advisory> byClass=training.get(id);
            if(byClass==null)throw new IOException("Missing TRAIN schedule");
            advisory=byClass.values().stream().mapToDouble(Advisory::weight).max().orElseThrow();
        }
        return new Tensor(id,requested,3,width,height,data,scale,boxes,advisory,imageHashes.get(id));
    }
    private static Partition part(Split split) {
        return switch(split){case TRAIN->Partition.TRAIN;case VALIDATION->Partition.VALIDATION;case TEST->Partition.TEST;};
    }
    private static String singleManifestSha(String manifest,String key) throws IOException {
        String match=null;
        for(String row:manifest.split("\n"))if(row.startsWith(key+"\t")) {
            if(match!=null)throw new IOException("Duplicate approved bundle record: "+key);
            match=row.substring(key.length()+1);
        }
        if(match==null || !match.matches("[a-f0-9]{64}"))throw new IOException("Missing SHA: "+key);
        return match;
    }
    private static String readSmall(Path root,String path,int max) throws IOException {
        Path file=root;
        for(Path part:Path.of(path)) {
            file=file.resolve(part);
            if(Files.isSymbolicLink(file))throw new IOException("Symlink in signed bundle");
        }
        if(!file.normalize().startsWith(root) || !Files.isRegularFile(file,LinkOption.NOFOLLOW_LINKS) ||
                Files.size(file)>max)throw new IOException("Invalid bundle entry: "+path);
        return Files.readString(file,StandardCharsets.UTF_8);
    }
    private static String decode(String token) throws IOException {
        try {
            byte[] decoded=Base64.getUrlDecoder().decode(token);
            String text=new String(decoded,StandardCharsets.UTF_8);
            if(!Base64.getUrlEncoder().withoutPadding().encodeToString(text.getBytes(StandardCharsets.UTF_8)).equals(token))
                throw new IOException("Non-canonical catalog metadata");
            return text;
        }catch(IllegalArgumentException e){throw new IOException("Bad catalog metadata",e);}
    }
    private static String shaFile(Path f) throws IOException{return sha(Files.readAllBytes(f));}
    private static String sha(byte[] data){
        try{return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(data));}
        catch(NoSuchAlgorithmException e){throw new IllegalStateException(e);}
    }
}
