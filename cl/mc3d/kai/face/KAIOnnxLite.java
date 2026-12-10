package cl.mc3d.kai.face;

import java.io.IOException;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/** Minimal dependency-free ONNX protobuf reader. ONNX is a container only; KAI executes the graph. */
public final class KAIOnnxLite {
    public static final int FLOAT=1, INT32=6, INT64=7, BOOL=9, FLOAT16=10, DOUBLE=11;
    private KAIOnnxLite() {}

    public static Model load(Path p) throws IOException {
        if (p==null || !Files.isRegularFile(p)) throw new IllegalArgumentException("ONNX file not found: "+p);
        return parse(Files.readAllBytes(p));
    }
    public static Model parse(byte[] b) {
        if (b==null || b.length==0) throw new IllegalArgumentException("ONNX bytes required");
        Model m=parseModel(new P(b));
        if (m.graph==null) throw new IllegalArgumentException("ONNX model has no graph");
        return m;
    }

    public static final class Model {
        public long irVersion; public Graph graph; public final Map<String,Long> opsets=new LinkedHashMap<>();
        public String summary(){return "ir="+irVersion+" nodes="+(graph==null?0:graph.nodes.size())+" init="+(graph==null?0:graph.initializers.size())+" inputs="+(graph==null?List.of():graph.inputs)+" outputs="+(graph==null?List.of():graph.outputs)+" opsets="+opsets;}
    }
    public static final class Graph {
        public String name=""; public final List<Node> nodes=new ArrayList<>(); public final Map<String,Tensor> initializers=new LinkedHashMap<>(); public final List<String> inputs=new ArrayList<>(), outputs=new ArrayList<>();
    }
    public static final class Node {
        public String name="", opType="", domain=""; public final List<String> inputs=new ArrayList<>(), outputs=new ArrayList<>(); public final Map<String,Attr> attrs=new LinkedHashMap<>();
        public long i(String n,long d){Attr a=attrs.get(n);return a==null||a.i==null?d:a.i;}
        public float f(String n,float d){Attr a=attrs.get(n);return a==null||a.f==null?d:a.f;}
        public long[] ints(String n,long... d){Attr a=attrs.get(n);return a==null||a.ints==null||a.ints.length==0?d:a.ints;}
        public String s(String n,String d){Attr a=attrs.get(n);return a==null||a.s==null?d:new String(a.s,StandardCharsets.UTF_8);}
    }
    public static final class Attr { public String name=""; public Float f; public Long i; public byte[] s; public Tensor t; public float[] floats; public long[] ints; }
    public static final class Tensor {
        public String name=""; public int dataType; public long[] dims=new long[0]; public byte[] raw; public float[] fdata; public long[] i64; public int[] i32;
        private float[] cf; private long[] ci;
        public int count(){long n=1;for(long d:dims){if(d<0||d>Integer.MAX_VALUE)throw new IllegalStateException("bad dim "+d);n=Math.multiplyExact(n,d);}if(n>Integer.MAX_VALUE)throw new IllegalStateException("tensor too large");return(int)n;}
        public float[] floats(){if(cf!=null)return cf;int n=count();float[] o=new float[n];if(dataType==FLOAT){if(raw!=null&&raw.length>0){if(raw.length!=4*n)throw new IllegalStateException("FLOAT raw size "+name);ByteBuffer q=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);for(int j=0;j<n;j++)o[j]=q.getFloat();}else if(fdata!=null&&fdata.length==n)System.arraycopy(fdata,0,o,0,n);else if(n!=0)throw new IllegalStateException("FLOAT no data "+name);}else if(dataType==FLOAT16){if(raw==null||raw.length!=2*n)throw new IllegalStateException("F16 raw size "+name);ByteBuffer q=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);for(int j=0;j<n;j++)o[j]=half(q.getShort());}else if(dataType==DOUBLE){if(raw==null||raw.length!=8*n)throw new IllegalStateException("DOUBLE raw size "+name);ByteBuffer q=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);for(int j=0;j<n;j++)o[j]=(float)q.getDouble();}else throw new IllegalStateException("not float type="+dataType+" "+name);return cf=o;}
        public long[] longs(){if(ci!=null)return ci;int n=count();long[] o=new long[n];if(dataType==INT64){if(raw!=null&&raw.length>0){if(raw.length!=8*n)throw new IllegalStateException("I64 raw size "+name);ByteBuffer q=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);for(int j=0;j<n;j++)o[j]=q.getLong();}else if(i64!=null&&i64.length==n)System.arraycopy(i64,0,o,0,n);else if(n!=0)throw new IllegalStateException("I64 no data "+name);}else if(dataType==INT32){if(raw!=null&&raw.length>0){if(raw.length!=4*n)throw new IllegalStateException("I32 raw size "+name);ByteBuffer q=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);for(int j=0;j<n;j++)o[j]=q.getInt();}else if(i32!=null&&i32.length==n)for(int j=0;j<n;j++)o[j]=i32[j];else if(n!=0)throw new IllegalStateException("I32 no data "+name);}else if(dataType==BOOL){if(raw!=null&&raw.length==n){for(int j=0;j<n;j++)o[j]=raw[j]==0?0:1;}else if(i32!=null&&i32.length==n)for(int j=0;j<n;j++)o[j]=i32[j]==0?0:1;else throw new IllegalStateException("BOOL no data "+name);}else throw new IllegalStateException("not integer type="+dataType+" "+name);return ci=o;}
        private static float half(short h){int x=h&0xffff,s=(x>>>15)&1,e=(x>>>10)&31,m=x&1023,b;if(e==0){if(m==0)b=s<<31;else{int ee=-14;while((m&1024)==0){m<<=1;ee--;}m&=1023;b=(s<<31)|((ee+127)<<23)|(m<<13);}}else if(e==31)b=(s<<31)|0x7f800000|(m<<13);else b=(s<<31)|((e-15+127)<<23)|(m<<13);return Float.intBitsToFloat(b);}
    }

    private static Model parseModel(P p){Model m=new Model();while(!p.eof()){long t=p.v();int f=(int)(t>>>3),w=(int)(t&7);switch(f){case 1->m.irVersion=p.vi(w);case 7->m.graph=parseGraph(p.msg(w));case 8->{P q=p.msg(w);String d="";long ver=0;while(!q.eof()){long z=q.v();int ff=(int)(z>>>3),ww=(int)(z&7);if(ff==1)d=q.str(ww);else if(ff==2)ver=q.vi(ww);else q.skip(ww);}m.opsets.put(d,ver);}default->p.skip(w);}}return m;}
    private static Graph parseGraph(P p){Graph g=new Graph();while(!p.eof()){long t=p.v();int f=(int)(t>>>3),w=(int)(t&7);switch(f){case 1->g.nodes.add(parseNode(p.msg(w)));case 2->g.name=p.str(w);case 5->{Tensor x=parseTensor(p.msg(w));if(x.name.isBlank())throw new IllegalArgumentException("initializer without name");g.initializers.put(x.name,x);}case 11->g.inputs.add(valueName(p.msg(w)));case 12->g.outputs.add(valueName(p.msg(w)));default->p.skip(w);}}g.inputs.removeIf(String::isBlank);g.outputs.removeIf(String::isBlank);return g;}
    private static String valueName(P p){String n="";while(!p.eof()){long t=p.v();int f=(int)(t>>>3),w=(int)(t&7);if(f==1)n=p.str(w);else p.skip(w);}return n;}
    private static Node parseNode(P p){Node n=new Node();while(!p.eof()){long t=p.v();int f=(int)(t>>>3),w=(int)(t&7);switch(f){case 1->n.inputs.add(p.str(w));case 2->n.outputs.add(p.str(w));case 3->n.name=p.str(w);case 4->n.opType=p.str(w);case 5->{Attr a=parseAttr(p.msg(w));n.attrs.put(a.name,a);}case 7->n.domain=p.str(w);default->p.skip(w);}}return n;}
    private static Attr parseAttr(P p){Attr a=new Attr();List<Float> fs=null;List<Long> is=null;while(!p.eof()){long t=p.v();int f=(int)(t>>>3),w=(int)(t&7);switch(f){case 1->a.name=p.str(w);case 2->a.f=p.f32(w);case 3->a.i=p.vi(w);case 4->a.s=p.bytes(w);case 5->a.t=parseTensor(p.msg(w));case 7->{if(fs==null)fs=new ArrayList<>();if(w==2){P q=p.msg(w);while(!q.eof())fs.add(q.f32(5));}else fs.add(p.f32(w));}case 8->{if(is==null)is=new ArrayList<>();if(w==2){P q=p.msg(w);while(!q.eof())is.add(q.v());}else is.add(p.vi(w));}default->p.skip(w);}}if(fs!=null){a.floats=new float[fs.size()];for(int j=0;j<a.floats.length;j++)a.floats[j]=fs.get(j);}if(is!=null){a.ints=new long[is.size()];for(int j=0;j<a.ints.length;j++)a.ints[j]=is.get(j);}return a;}
    private static Tensor parseTensor(P p){Tensor x=new Tensor();List<Long> ds=new ArrayList<>(),ls=new ArrayList<>();List<Float> fs=new ArrayList<>();List<Integer> is=new ArrayList<>();while(!p.eof()){long t=p.v();int f=(int)(t>>>3),w=(int)(t&7);switch(f){case 1->{if(w==2){P q=p.msg(w);while(!q.eof())ds.add(q.v());}else ds.add(p.vi(w));}case 2->x.dataType=(int)p.vi(w);case 4->{if(w==2){P q=p.msg(w);while(!q.eof())fs.add(q.f32(5));}else fs.add(p.f32(w));}case 5->{if(w==2){P q=p.msg(w);while(!q.eof())is.add((int)q.v());}else is.add((int)p.vi(w));}case 7->{if(w==2){P q=p.msg(w);while(!q.eof())ls.add(q.v());}else ls.add(p.vi(w));}case 8->x.name=p.str(w);case 9->x.raw=p.bytes(w);default->p.skip(w);}}x.dims=ds.stream().mapToLong(Long::longValue).toArray();if(!fs.isEmpty()){x.fdata=new float[fs.size()];for(int j=0;j<x.fdata.length;j++)x.fdata[j]=fs.get(j);}if(!ls.isEmpty())x.i64=ls.stream().mapToLong(Long::longValue).toArray();if(!is.isEmpty()){x.i32=new int[is.size()];for(int j=0;j<x.i32.length;j++)x.i32[j]=is.get(j);}return x;}

    private static final class P {final byte[] a;int p;final int e;P(byte[]a){this(a,0,a.length);}P(byte[]a,int p,int e){this.a=a;this.p=p;this.e=e;}boolean eof(){return p>=e;}long v(){long x=0;int s=0;while(p<e&&s<64){int b=a[p++]&255;x|=(long)(b&127)<<s;if((b&128)==0)return x;s+=7;}throw new IllegalArgumentException("bad varint");}long vi(int w){if(w!=0)throw new IllegalArgumentException("wire varint "+w);return v();}float f32(int w){if(w!=5||p+4>e)throw new IllegalArgumentException("wire f32 "+w);int b=(a[p]&255)|((a[p+1]&255)<<8)|((a[p+2]&255)<<16)|((a[p+3]&255)<<24);p+=4;return Float.intBitsToFloat(b);}byte[] bytes(int w){if(w!=2)throw new IllegalArgumentException("wire bytes "+w);int n=(int)v();if(n<0||p+n>e)throw new IllegalArgumentException("truncated bytes");byte[]b=Arrays.copyOfRange(a,p,p+n);p+=n;return b;}String str(int w){return new String(bytes(w),StandardCharsets.UTF_8);}P msg(int w){if(w!=2)throw new IllegalArgumentException("wire msg "+w);int n=(int)v();if(n<0||p+n>e)throw new IllegalArgumentException("truncated msg");P q=new P(a,p,p+n);p+=n;return q;}void skip(int w){switch(w){case 0->v();case 1->{if(p+8>e)throw new IllegalArgumentException("trunc64");p+=8;}case 2->{int n=(int)v();if(n<0||p+n>e)throw new IllegalArgumentException("truncbytes");p+=n;}case 5->{if(p+4>e)throw new IllegalArgumentException("trunc32");p+=4;}default->throw new IllegalArgumentException("wire "+w);}}}
}
