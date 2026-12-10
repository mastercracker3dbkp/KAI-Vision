package cl.mc3d.kai.vision.marqo;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Optional Phoenix CUDA GEMM1 binding; no new native libraries, no third-party
 * CUDA execution path, and no Phoenix dependency on CPU-only nodes.
 *
 * PhoenixCudaFaceOps.gemm1 provides matrix-vector multiplication (not batched
 * GEMM). Thus this is explicitly a HYBRID accelerator, not a GPU-resident ViT.
 * It keeps weights resident per inference and may return null to use CPU for
 * multi-row operations (default), avoiding hundreds of tiny kernel launches.
 *
 * Loaded by reflection so KAI-Vision's CPU deployment is Java-only and does
 * not need Phoenix CUDA classes on the classpath.
 */
final class KAIMarqoPhoenixCudaDense implements KAIMarqoDenseBackend {
    private final Object cuda, ops;
    private final Method upload, allocate, copyFrom, download, gemm, closeCuda, closeOps;
    private final Method closeBuffer;
    private final Map<String,Object> resident=new HashMap<>();
    private final List<Object> buffers=new ArrayList<>();
    private final long budgetBytes;
    private long residentBytes;
    private final int maxRows;
    private boolean used, closed;

    private KAIMarqoPhoenixCudaDense() throws Exception {
        budgetBytes=Long.getLong("kai.vision.marqo.cuda.maxResidentBytes",512L*1024*1024);
        maxRows=Integer.getInteger("kai.vision.marqo.cuda.maxVectorRows",1);
        if(budgetBytes<=0 || maxRows<1 || maxRows>256) throw new IllegalArgumentException("MARQO_CUDA_BUDGET_INVALID");
        Class<?> gpu=Class.forName("cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec");
        Class<?> face=Class.forName("cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFaceOps");
        Class<?> buf=Class.forName("cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer");
        Object c=null, o=null;
        try {
            c=gpu.getMethod("open").invoke(null);
            o=face.getMethod("open",gpu).invoke(null,c);
            upload=gpu.getMethod("upload",float[].class);
            allocate=gpu.getMethod("allocateFloats",int.class);
            copyFrom=gpu.getMethod("copyFrom",float[].class,buf);
            download=gpu.getMethod("downloadInto",buf,float[].class);
            gemm=face.getMethod("gemm1",buf,buf,buf,buf,int.class,int.class,int.class,
                    boolean.class,float.class,float.class,int.class);
            closeBuffer=buf.getMethod("close");
            closeCuda=gpu.getMethod("close");
            closeOps=face.getMethod("close");
        } catch (Exception e) {
            if(o instanceof AutoCloseable ac) try {ac.close();}catch(Exception ignored){}
            if(c instanceof AutoCloseable ac) try {ac.close();}catch(Exception ignored){}
            throw e;
        }
        cuda=c; ops=o;
    }

    static KAIMarqoPhoenixCudaDense open() throws Exception {return new KAIMarqoPhoenixCudaDense();}

    private static Object invoke(Method m,Object target,Object...args) throws Exception {
        try{return m.invoke(target,args);}catch(InvocationTargetException e){
            Throwable root=e.getCause();if(root instanceof Exception x)throw x;
            if(root instanceof Error x)throw x;
            throw new IllegalStateException(root);
        }
    }

    private Object cache(String key,float[] f) throws Exception {
        Object value=resident.get(key);
        if(value!=null)return value;
        long size=Math.multiplyExact((long)f.length,Float.BYTES);
        if(size>budgetBytes-residentBytes) throw new IllegalStateException("MARQO_CUDA_VRAM_ADMISSION_DENIED");
        Object b=invoke(upload,cuda,(Object)f);
        buffers.add(b);resident.put(key,b);residentBytes+=size;
        return b;
    }

    @Override public float[][] linear(String layer,float[][] rows,float[] w,float[] bias,int in,int out) throws Exception {
        if(closed)throw new IllegalStateException("MARQO_CUDA_BACKEND_CLOSED");
        if(rows.length==0||rows.length>maxRows)return null; // CPU graph for large batches
        if(w.length!=Math.multiplyExact(in,out)||(bias!=null&&bias.length!=out))
            throw new IllegalArgumentException("MARQO_CUDA_LINEAR_SHAPE");
        Object wb=cache(layer+"W",w);
        Object bb=bias==null?null:cache(layer+"B",bias);
        float[][] result=new float[rows.length][out];
        for(int r=0;r<rows.length;r++) {
            if(rows[r].length!=in)throw new IllegalArgumentException("MARQO_CUDA_LINEAR_INPUT");
            Object input=invoke(allocate,cuda,in),output=invoke(allocate,cuda,out);
            try {
                invoke(copyFrom,cuda,rows[r],input);
                // W is [out,in], transB=true, leading dimension = in.
                invoke(gemm,ops,input,wb,bb,output,in,out,in,true,1.0f,1.0f,bias==null?0:out);
                invoke(download,cuda,output,result[r]);
                used=true;
            } finally {
                try {invoke(closeBuffer,output);} finally {invoke(closeBuffer,input);}
            }
        }
        return result;
    }

    @Override public boolean usedAccelerator(){return used;}
    @Override public void close() throws Exception {
        if(closed)return;closed=true;
        Exception first=null;
        for(int i=buffers.size()-1;i>=0;i--)try{invoke(closeBuffer,buffers.get(i));}
        catch(Exception e){if(first==null)first=e;}
        resident.clear();buffers.clear();
        try{invoke(closeOps,ops);}catch(Exception e){if(first==null)first=e;}
        try{invoke(closeCuda,cuda);}catch(Exception e){if(first==null)first=e;}
        if(first!=null)throw first;
    }
}
