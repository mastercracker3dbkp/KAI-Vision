package cl.mc3d.kai.face;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import javax.xml.parsers.*;
import org.w3c.dom.*;

/** Dependency-free loader for the OpenCV HAAR cascade XML format used by haarcascade_frontalface_default.xml. */
public final class KAIHaarCascade {
    private record CacheEntry(long size, long modifiedMillis, KAIHaarCascade cascade) {}
    private static final java.util.concurrent.ConcurrentHashMap<Path, CacheEntry> CACHE = new java.util.concurrent.ConcurrentHashMap<>();
    public record Rect(int x,int y,int w,int h,float weight) {}
    public record Feature(Rect[] rects) {}
    public record Weak(int featureIndex,float threshold,float leftValue,float rightValue) {}
    public record Stage(float threshold,Weak[] weak) {}

    private final int width,height;
    private final Feature[] features;
    private final Stage[] stages;
    private final Path source;

    private KAIHaarCascade(int width,int height,Feature[] features,Stage[] stages,Path source){
        this.width=width;this.height=height;this.features=features;this.stages=stages;this.source=source;
    }
    public int width(){return width;} public int height(){return height;}
    public int featureCount(){return features.length;} public int stageCount(){return stages.length;}
    public Path source(){return source;}
    Feature feature(int i){return features[i];} Stage stage(int i){return stages[i];}

    public static KAIHaarCascade load(Path path) throws Exception {
        Objects.requireNonNull(path,"path");
        Path key = path.toAbsolutePath().normalize();
        long size = Files.size(key);
        long modified = Files.getLastModifiedTime(key).toMillis();
        CacheEntry cached = CACHE.get(key);
        if (cached != null && cached.size() == size && cached.modifiedMillis() == modified) return cached.cascade();
        KAIHaarCascade parsed = parse(key);
        CACHE.put(key, new CacheEntry(size, modified, parsed));
        return parsed;
    }

    private static KAIHaarCascade parse(Path path) throws Exception {
        DocumentBuilderFactory f=DocumentBuilderFactory.newInstance();
        f.setFeature("http://apache.org/xml/features/disallow-doctype-decl",true);
        f.setFeature("http://xml.org/sax/features/external-general-entities",false);
        f.setFeature("http://xml.org/sax/features/external-parameter-entities",false);
        Document d=f.newDocumentBuilder().parse(path.toFile());
        Element root=d.getDocumentElement(); Element c=child(root,"cascade");
        if(c==null && "cascade".equals(root.getTagName())) c=root;
        if(c==null) throw new IllegalArgumentException("OpenCV cascade element not found: "+path);
        String featureType=text(c,"featureType");
        if(featureType!=null && !featureType.isBlank() && !"HAAR".equalsIgnoreCase(featureType.trim()))
            throw new IllegalArgumentException("unsupported cascade featureType="+featureType);
        int width=Integer.parseInt(text(c,"width").trim()),height=Integer.parseInt(text(c,"height").trim());

        List<Feature> feats=new ArrayList<>(); Element fs=child(c,"features");
        for(Element fe:underscoreChildren(fs)){
            List<Rect> rs=new ArrayList<>(); Element re=child(fe,"rects");
            for(Element rr:underscoreChildren(re)){
                String[] p=rr.getTextContent().trim().split("\\s+");
                if(p.length<5) throw new IllegalArgumentException("bad haar rect: "+rr.getTextContent());
                rs.add(new Rect(Integer.parseInt(p[0]),Integer.parseInt(p[1]),Integer.parseInt(p[2]),Integer.parseInt(p[3]),Float.parseFloat(p[4])));
            }
            feats.add(new Feature(rs.toArray(Rect[]::new)));
        }

        List<Stage> sts=new ArrayList<>(); Element se=child(c,"stages");
        for(Element st:underscoreChildren(se)){
            float stageThreshold=Float.parseFloat(text(st,"stageThreshold").trim());
            List<Weak> ws=new ArrayList<>(); Element we=child(st,"weakClassifiers");
            for(Element w:underscoreChildren(we)){
                String[] in=text(w,"internalNodes").trim().split("\\s+");
                String[] lv=text(w,"leafValues").trim().split("\\s+");
                if(in.length<4||lv.length<2) throw new IllegalArgumentException("unsupported non-stump weak classifier");
                int featureIndex=Integer.parseInt(in[in.length-2]);
                float threshold=Float.parseFloat(in[in.length-1]);
                ws.add(new Weak(featureIndex,threshold,Float.parseFloat(lv[0]),Float.parseFloat(lv[1])));
            }
            sts.add(new Stage(stageThreshold,ws.toArray(Weak[]::new)));
        }
        if(feats.isEmpty()||sts.isEmpty()) throw new IllegalArgumentException("empty haar cascade: "+path);
        return new KAIHaarCascade(width,height,feats.toArray(Feature[]::new),sts.toArray(Stage[]::new),path.toAbsolutePath());
    }

    private static Element child(Element e,String name){
        if(e==null)return null; NodeList n=e.getChildNodes();
        for(int i=0;i<n.getLength();i++) if(n.item(i) instanceof Element x && name.equals(x.getTagName())) return x;
        return null;
    }
    private static String text(Element e,String name){Element x=child(e,name);return x==null?null:x.getTextContent();}
    private static List<Element> underscoreChildren(Element e){
        List<Element> out=new ArrayList<>(); if(e==null)return out; NodeList n=e.getChildNodes();
        for(int i=0;i<n.getLength();i++) if(n.item(i) instanceof Element x && "_".equals(x.getTagName())) out.add(x);
        return out;
    }
}
