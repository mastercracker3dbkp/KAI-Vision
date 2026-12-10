package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningMulticlassDataset.ClassMap;
import cl.mc3d.kai.vision.learning.KAIYoloXHeadTrainingCore.Example;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Fail-closed parser for the immutable V6.32.21 multiclasse training export.
 * Checks both manifest/class checksums and every image/label checksum before
 * providing examples to a trainer. Does NOT extract features from the image:
 * no backbone feature extraction exists in the iteration-8 reference core.
 */
public final class KAIYoloXFrozenDatasetReader {
    private KAIYoloXFrozenDatasetReader() {}
    public enum Split {TRAIN, VALIDATION, TEST}
    public record Label(int classId,double cx,double cy,double width,double height) {
        public Label {
            if(classId<0) throw new IllegalArgumentException("Negative class");
            for(double v:new double[]{cx,cy,width,height}) if(!Double.isFinite(v))
                throw new IllegalArgumentException("Nonfinite label");
            if(cx<0 || cx>1 || cy<0 || cy>1 || width<=0 || height<=0 || width>1 || height>1 ||
               cx-width/2 < -1e-9 || cy-height/2 < -1e-9 || cx+width/2>1+1e-9 || cy+height/2>1+1e-9)
                throw new IllegalArgumentException("Label outside image");
        }
    }
    public record Sample(String id,Split split,Path image,int imageWidth,int imageHeight,
                         List<Label> labels,boolean synthetic,String groupId) {
        public Sample {labels=List.copyOf(labels);}
    }
    public record Bundle(Path root,ClassMap classes,String classMapSha256,long sourceRevision,
                         List<Sample> samples) {
        public Bundle {samples=List.copyOf(samples);}
        public List<Sample> forSplit(Split split) {
            return samples.stream().filter(s->s.split==split).toList();
        }
    }
    /** Feature vectors are supplied externally; no hidden synthetic image-to-feature conversion. */
    public record GridFeature(int x,int y,int stride,double[] data) {
        public GridFeature {
            if(x<0 || y<0 || stride<1 || data==null || data.length==0)
                throw new IllegalArgumentException("Invalid grid feature");
            data=data.clone();
            for(double v:data)if(!Double.isFinite(v))throw new IllegalArgumentException("Bad feature");
        }
        @Override public double[] data() {return data.clone();}
    }
    /**
     * Deterministic center-cell matching for reference math tests only.
     * Does NOT implement YOLOX SimOTA; collision is rejected, not silently lost.
     * TRAIN and VALIDATION are explicit: the caller must not feed VALIDATION to optimizer.
     */
    public static List<Example> centerCellAssignments(Sample sample,List<GridFeature> grid) {
        Objects.requireNonNull(sample);Objects.requireNonNull(grid);
        if(grid.isEmpty())throw new IllegalArgumentException("Empty grid");
        Map<String,Label> positions=new HashMap<>();
        for(GridFeature g:grid) {
            String key=g.stride+":"+g.x+":"+g.y;
            if(positions.containsKey(key))throw new IllegalArgumentException("Duplicate feature cell");
            positions.put(key,null);
        }
        List<Example> out=new ArrayList<>();
        Set<Integer> assigned=new HashSet<>();
        for(GridFeature cell:grid) {
            Label chosen=null;
            for(int i=0;i<sample.labels.size();i++) {
                Label label=sample.labels.get(i);
                double px=label.cx*sample.imageWidth,py=label.cy*sample.imageHeight;
                // Clamp cx==1 to last grid cell; no naive out-of-bounds assignments.
                int gx=Math.min((sample.imageWidth-1)/cell.stride,(int)(px/cell.stride));
                int gy=Math.min((sample.imageHeight-1)/cell.stride,(int)(py/cell.stride));
                if(cell.x==gx && cell.y==gy) {
                    if(chosen!=null) throw new IllegalArgumentException("Two boxes in same cell; use SimOTA");
                    chosen=label;
                    assigned.add(i);
                }
            }
            if(chosen==null)out.add(Example.negative(cell.data,cell.x,cell.y,cell.stride));
            else out.add(Example.positive(cell.data,cell.x,cell.y,cell.stride,chosen.classId,
                   chosen.cx*sample.imageWidth,chosen.cy*sample.imageHeight,
                   chosen.width*sample.imageWidth,chosen.height*sample.imageHeight));
        }
        if(assigned.size()!=sample.labels.size())
            throw new IllegalArgumentException("Ground truth not covered by supplied feature cells");
        return List.copyOf(out);
    }

    public static Bundle open(Path dir) throws IOException {
        Objects.requireNonNull(dir);
        Path root=dir.toAbsolutePath().normalize();
        if(Files.isSymbolicLink(root) || !Files.isDirectory(root,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Dataset directory missing or symlinked");
        Path classFile=file(root,"classes.tsv"), classChecksum=file(root,"classes.sha256");
        Path manifestFile=file(root,"manifest.tsv"),manifestChecksum=file(root,"manifest.sha256");
        String classDigest=sha256(classFile),manifestDigest=sha256(manifestFile);
        if(!classDigest.equals(Files.readString(classChecksum,StandardCharsets.UTF_8).trim()) ||
           !manifestDigest.equals(Files.readString(manifestChecksum,StandardCharsets.UTF_8).trim()))
            throw new IOException("Dataset manifest/classes integrity failure");
        ClassMap classes=KAIVisualLearningMulticlassDataset.readClassMap(classFile);
        List<String> lines=Files.readAllLines(manifestFile,StandardCharsets.UTF_8);
        if(lines.size()<4 || !"KAI-YOLOX-DATASET-1".equals(lines.get(0)))
            throw new IOException("Wrong training export format");
        String[] rev=lines.get(1).split("\t",-1),cl=lines.get(2).split("\t",-1);
        if(rev.length!=3 || !"REV".equals(rev[0]) || !rev[2].matches("[0-9a-f]{64}") ||
           cl.length!=2 || !"CLASSES".equals(cl[0]) || !cl[1].equals(classDigest))
            throw new IOException("Invalid training manifest metadata");
        long revision;
        try{revision=Long.parseLong(rev[1]);}catch(NumberFormatException e){throw new IOException("Bad revision",e);}
        if(revision<=0)throw new IOException("Bad revision");
        List<Sample> samples=new ArrayList<>();Set<String> names=new HashSet<>();
        Map<String,Split> imageSplits=new HashMap<>(),groupSplits=new HashMap<>();
        boolean seenCount=false;int[] counts=new int[3];int boxes=0;
        for(int i=3;i<lines.size();i++) {
            String[] v=lines.get(i).split("\t",-1);
            if(v.length>0 && "COUNT".equals(v[0])) {
                if(i!=lines.size()-1 || v.length!=5)throw new IOException("COUNT must be last");
                try {
                    for(int k=0;k<3;k++)if(Integer.parseInt(v[k+1])!=counts[k])throw new IOException("Split count mismatch");
                    if(Integer.parseInt(v[4])!=boxes)throw new IOException("Box count mismatch");
                }catch(NumberFormatException ex){throw new IOException("Invalid count",ex);}
                seenCount=true;break;
            }
            if(v.length!=12 || !"SAMPLE".equals(v[0]))throw new IOException("Invalid SAMPLE record");
            String id=decode(v[1]), group=decode(v[11]);
            if(!id.matches("[A-Za-z0-9][A-Za-z0-9._-]{0,95}") || !names.add(id))throw new IOException("Duplicate/bad sample ID");
            Split split=switch(v[2]) {case "train"->Split.TRAIN;case "validation"->Split.VALIDATION;
                       case "test"->Split.TEST;default->throw new IOException("Invalid split");};
            String img="images/"+v[2]+"/",lab="labels/"+v[2]+"/";
            if(!v[3].startsWith(img+id+".") || !v[5].equals(lab+id+".txt") ||
               !v[3].matches("images/(train|validation|test)/[A-Za-z0-9._-]+\\.(png|jpg|jpeg|bmp)"))
                throw new IOException("Unsafe image or label path");
            Path image=file(root,v[3]), labels=file(root,v[5]);
            if(!sha256(image).equals(v[4]) || !sha256(labels).equals(v[6]))
                throw new IOException("Image/label checksum mismatch: "+id);
            int width,height,n;
            try{width=Integer.parseInt(v[7]);height=Integer.parseInt(v[8]);n=Integer.parseInt(v[9]);}
            catch(NumberFormatException ex){throw new IOException("Invalid image geometry",ex);}
            if(width<1 || height<1 || n<1 || n>1_000_000)throw new IOException("Invalid image/label count");
            boolean synthetic=switch(v[10]) {case "SYNTHETIC"->true;case "REAL"->false;
                 default->throw new IOException("Bad provenance");};
            if(synthetic && split!=Split.TRAIN)throw new IOException("Synthetic data in holdout");
            List<String> rows=Files.readAllLines(labels,StandardCharsets.UTF_8);
            if(rows.size()!=n)throw new IOException("Label count inconsistent");
            List<Label> annotations=new ArrayList<>();
            for(String row:rows) {
                String[] f=row.split(" ",-1);
                if(f.length!=5)throw new IOException("Bad YOLOX label");
                try {
                    Label a=new Label(Integer.parseInt(f[0]),Double.parseDouble(f[1]),Double.parseDouble(f[2]),
                                      Double.parseDouble(f[3]),Double.parseDouble(f[4]));
                    if(a.classId>=classes.classes().size())throw new IOException("Label class outside frozen map");
                    annotations.add(a);
                }catch(IllegalArgumentException ex){throw new IOException("Bad label geometry",ex);}
            }
            if(imageSplits.putIfAbsent(v[4],split)!=null && imageSplits.get(v[4])!=split)
                throw new IOException("Duplicate image leaked across splits");
            if(!group.isEmpty() && groupSplits.putIfAbsent(group,split)!=null && groupSplits.get(group)!=split)
                throw new IOException("Group leaked across splits");
            counts[split.ordinal()]++;boxes+=n;
            samples.add(new Sample(id,split,image,width,height,annotations,synthetic,group));
        }
        if(!seenCount || counts[0]==0 || samples.isEmpty())throw new IOException("Invalid or empty training export");
        return new Bundle(root,classes,classDigest,revision,samples);
    }
    private static Path file(Path root,String relative) throws IOException {
        Path child=Path.of(relative);
        if(child.isAbsolute() || relative.contains("\\") || relative.startsWith("/") || relative.contains(".."))
            throw new IOException("Bad dataset-relative path");
        Path current=root;
        for(Path part:child) {
            current=current.resolve(part);
            if(Files.isSymbolicLink(current))throw new IOException("Symlink in dataset");
        }
        if(!current.normalize().startsWith(root) || !Files.isRegularFile(current,LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Missing dataset entry");
        return current;
    }
    private static String decode(String text) throws IOException {
        try {
            byte[] raw=Base64.getUrlDecoder().decode(text);
            String decoded=new String(raw,StandardCharsets.UTF_8);
            if(!Base64.getUrlEncoder().withoutPadding().encodeToString(decoded.getBytes(StandardCharsets.UTF_8)).equals(text))
                throw new IOException("Noncanonical base64");
            return decoded;
        } catch(IllegalArgumentException ex) {throw new IOException("Invalid base64",ex);}
    }
    private static String sha256(Path input) throws IOException {
        try {
            MessageDigest digest=MessageDigest.getInstance("SHA-256");
            try(InputStream s=Files.newInputStream(input)) {
                byte[] buf=new byte[16384];int n;
                while((n=s.read(buf))!=-1)digest.update(buf,0,n);
            }
            return java.util.HexFormat.of().formatHex(digest.digest());
        }catch(NoSuchAlgorithmException ex){throw new IllegalStateException(ex);}
    }
}
