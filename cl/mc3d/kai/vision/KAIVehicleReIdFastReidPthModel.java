package cl.mc3d.kai.vision;

import cl.mc3d.kai.torch.KAITorchCheckpoint;
import cl.mc3d.kai.torch.KAITorchTensor;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.IntStream;

/**
 * Direct Java/Phoenix execution of FastReID SBS(R50-IBN) PyTorch checkpoints.
 *
 * V6.32.0 promotes a CUDA-resident FastReID N=1 graph: the preprocessed
 * tensor is uploaded once, Conv/BN/IBN/ReLU/MaxPool/residual/NonLocal/GeM/BNNeck/L2
 * remain on the CUDA device, and only the final 2048-D embedding is downloaded.
 * CPU is an inference fallback only when CUDA is unavailable or the numerical gate rejects the resident route.
 */
public final class KAIVehicleReIdFastReidPthModel implements KAIVehicleReIdModel {
    private static final String PROFILE="FASTREID_SBS_R50_IBN_VERI";
    private static final String VERSION=cl.mc3d.kai.KAIVersion.VERSION;
    private static final int[] BLOCKS={3,4,6,3};
    private static final int[][] NL_INDEX={{},{2,3},{3,4,5},{}};

    private final Path path;
    private final Map<String,KAITorchTensor> t;
    private final int width,height;
    private final float[] mean,std;
    private final float gemP;
    private final KAIVisionCudaConvExecutor cuda;
    private final int skippedNonFloating;
    private final long floatCount;
    private volatile boolean closed;
    private volatile boolean cudaDisabled;
    private volatile boolean batchCudaDisabled;
    private volatile BatchGate batchGate=BatchGate.UNKNOWN;
    private final String batchGateProfileKey;
    private enum BatchGate { UNKNOWN, PROMOTED, REJECTED }
    private final boolean residentGraphEnabled = Boolean.parseBoolean(System.getProperty("kai.vehicle.reid.pth.resident", "true"));
    private volatile ResidentGate residentGate=ResidentGate.UNKNOWN;
    private final String residentGateProfileKey;
    private enum ResidentGate { UNKNOWN, PROMOTED, REJECTED }
    private final boolean traceStages = Boolean.parseBoolean(System.getProperty("kai.vehicle.reid.pth.trace", "true"));
    private final boolean traceConvs = Boolean.parseBoolean(System.getProperty("kai.vehicle.reid.pth.traceConvs", "false"));

    // V6.32.0 real execution counters.  Numerical-control CPU passes are
    // tracked separately from production fallback so policy auditing does not
    // misclassify the one-time CUDA certification control as normal CPU inference.
    private final AtomicLong residentExecutions = new AtomicLong();
    private final AtomicLong cpuFallbackExecutions = new AtomicLong();
    private final AtomicLong numericalControlExecutions = new AtomicLong();
    private final AtomicLong residentH2d = new AtomicLong();
    private final AtomicLong residentD2h = new AtomicLong();
    private final AtomicLong residentNanos = new AtomicLong();
    private final AtomicLong cpuFallbackNanos = new AtomicLong();
    private final AtomicLong numericalControlNanos = new AtomicLong();

    private KAIVehicleReIdFastReidPthModel(Path path, Map<String,KAITorchTensor> tensors,
                                           int width,int height,float[] mean,float[] std,float gemP,
                                           KAIVisionCudaConvExecutor cuda,int skipped,long floatCount){
        this.path=path;this.t=Map.copyOf(tensors);this.width=width;this.height=height;
        this.mean=mean.clone();this.std=std.clone();this.gemP=gemP;this.cuda=cuda;
        this.skippedNonFloating=skipped;this.floatCount=floatCount;
        if(cuda!=null && residentGraphEnabled){
            this.batchGateProfileKey=null;
            this.batchGate=BatchGate.REJECTED;
            this.batchCudaDisabled=true;
            String cfg="input="+width+"x"+height
                    +"|minCos="+propDouble("kai.vehicle.reid.pth.resident.minCosine",0.999)
                    +"|maxAbs="+propDouble("kai.vehicle.reid.pth.resident.maxAbs",0.05)
                    +"|gem="+gemP;
            this.residentGateProfileKey=KAIVisionGateProfile.buildKey("vehicle-reid-resident",path,cuda.deviceName(),cuda.driverVersion(),VERSION,cfg);
            String persisted=KAIVisionGateProfile.load(residentGateProfileKey);
            if("PROMOTED".equals(persisted)) residentGate=ResidentGate.PROMOTED;
            else if("REJECTED".equals(persisted)){residentGate=ResidentGate.REJECTED;cudaDisabled=true;}
            if(residentGate!=ResidentGate.UNKNOWN) System.out.printf(Locale.ROOT,
                    "[KAI-VEHICLE-REID-PTH-RESIDENT-GATE-CACHE] hit=true key=%s decision=%s refresh=%s version=%s%n",
                    KAIVisionGateProfile.shortId(residentGateProfileKey),residentGate,KAIVisionGateProfile.refreshRequested(),VERSION);
        }else if(cuda!=null){
            this.residentGateProfileKey=null;
            int configured=clampBatch(Integer.getInteger("kai.vehicle.reid.pth.batch",4));
            String gateConfig="input="+width+"x"+height+"|batch="+configured
                    +"|minCos="+propDouble("kai.vehicle.reid.pth.batch.minCosine",0.999)
                    +"|maxAbs="+propDouble("kai.vehicle.reid.pth.batch.maxAbs",0.05)
                    +"|minSpeedup="+propDouble("kai.vehicle.reid.pth.batch.minSpeedup",1.05);
            this.batchGateProfileKey=KAIVisionGateProfile.buildKey("vehicle-reid-batch",path,cuda.deviceName(),cuda.driverVersion(),VERSION,gateConfig);
            String persisted=KAIVisionGateProfile.load(batchGateProfileKey);
            if("PROMOTED".equals(persisted)) batchGate=BatchGate.PROMOTED;
            else if("REJECTED".equals(persisted)){batchGate=BatchGate.REJECTED;batchCudaDisabled=true;}
            if(batchGate!=BatchGate.UNKNOWN) System.out.printf(Locale.ROOT,
                    "[KAI-VEHICLE-REID-PTH-BATCH-GATE-CACHE] hit=true key=%s decision=%s configuredBatch=%d refresh=%s version=%s%n",
                    KAIVisionGateProfile.shortId(batchGateProfileKey),batchGate,configured,KAIVisionGateProfile.refreshRequested(),VERSION);
        }else{this.batchGateProfileKey=null;this.residentGateProfileKey=null;}
    }

    public static KAIVehicleReIdFastReidPthModel load(Path path) throws IOException {
        Objects.requireNonNull(path,"path");
        if(!Files.isRegularFile(path)) throw new IOException("FastReID PyTorch checkpoint not found: "+path);
        long t0=System.nanoTime();
        KAITorchCheckpoint.Loaded loaded=KAITorchCheckpoint.loadModelState(path);
        LinkedHashMap<String,KAITorchTensor> state=canonicalize(loaded.tensors());
        validateProfile(state,path);
        int w=Math.max(32,Integer.getInteger("kai.vehicle.reid.inputWidth",256));
        int h=Math.max(32,Integer.getInteger("kai.vehicle.reid.inputHeight",256));
        float[] mean=checkpointVector(state,"pixel_mean",new float[]{123.675f,116.28f,103.53f});
        float[] std=checkpointVector(state,"pixel_std",new float[]{58.395f,57.12f,57.375f});
        for(float x:std) if(x==0f) throw new IOException("FastReID pixel_std contains zero");
        float p=scalar(state,"heads.pool_layer.p",3f);
        if(!(p>0f)||!Float.isFinite(p)) throw new IOException("FastReID GeM p is invalid: "+p);
        KAIVisionCudaConvExecutor cuda=KAIVisionCudaConvExecutor.tryOpen("kai.vehicle.reid.pth.cuda","VEHICLE_REID_PTH");
        KAIVehicleReIdFastReidPthModel out=new KAIVehicleReIdFastReidPthModel(path.toAbsolutePath().normalize(),state,w,h,mean,std,p,cuda,
                loaded.skippedNonFloatingTensors(),loaded.floatCount());
        double ms=(System.nanoTime()-t0)/1e6;
        String backend=cuda==null?"CPU_FALLBACK":(out.residentGraphEnabled?"PHOENIX_CUDA_RESIDENT_GRAPH":"PHOENIX_CUDA_CONV_BATCH");
        System.out.printf(Locale.ROOT,
                "[KAI-VEHICLE-REID-PTH] READY path=%s profile=%s input=%dx%d tensors=%d skippedNonFloating=%d floats=%d gemP=%.6f backend=%s preferredBatch=%d load.ms=%.3f%n",
                path.toAbsolutePath(),PROFILE,w,h,state.size(),loaded.skippedNonFloatingTensors(),loaded.floatCount(),p,backend,
                out.preferredBatchSize(),ms);
        return out;
    }

    @Override public Path path(){return path;}
    @Override public String summary(){
        String route=residentGraphEnabled?(cudaUsable()?"PHOENIX_CUDA_RESIDENT_GRAPH":"CPU_FALLBACK"):(cudaUsable()?"PHOENIX_CUDA_BATCH":"CPU_FALLBACK");
        return "VehicleReID backend=PTH_DIRECT profile="+PROFILE+" input="+width+"x"+height+
                " embedding=2048 route="+route+" cpuPolicy=FALLBACK_ONLY tensors="+t.size()+
                " skippedNonFloating="+skippedNonFloating+" floats="+floatCount+" preferredBatch="+preferredBatchSize();
    }

    @Override public int preferredBatchSize(){
        if(residentGraphEnabled) return 1;
        return batchCudaUsable() && batchGate!=BatchGate.REJECTED ? clampBatch(Integer.getInteger("kai.vehicle.reid.pth.batch",4)) : 1;
    }

    @Override public KAIVehicleReIdModel.RuntimeDiagnostics runtimeDiagnostics(){
        String route = residentGraphEnabled
                ? (cudaUsable()?"CUDA_RESIDENT_FASTREID_GRAPH":"CPU_FALLBACK")
                : (cudaUsable()?"CUDA_CONV":"CPU_FALLBACK");
        String gate = residentGraphEnabled ? residentGate.name() : batchGate.name();
        return new KAIVehicleReIdModel.RuntimeDiagnostics(route, cuda!=null, cudaUsable(), residentGraphEnabled, gate,
                residentExecutions.get(), cpuFallbackExecutions.get(), numericalControlExecutions.get(),
                residentH2d.get(), residentD2h.get(), residentNanos.get()/1e6,
                cpuFallbackNanos.get()/1e6, numericalControlNanos.get()/1e6);
    }

    @Override public synchronized KAIVehicleReIdModel.Embedding embed(BufferedImage image){
        Objects.requireNonNull(image,"image");
        if(residentGraphEnabled) return embedResidentOrCpu(image);
        return forwardBatch(List.of(image),false).get(0);
    }

    @Override public synchronized List<KAIVehicleReIdModel.Embedding> embedBatch(List<BufferedImage> images){
        ensureOpen();
        if(images==null||images.isEmpty()) return List.of();
        if(images.size()==1) return List.of(embed(images.get(0)));
        for(BufferedImage image:images) Objects.requireNonNull(image,"image");
        if(residentGraphEnabled) return sequential(images);
        int configured=clampBatch(Integer.getInteger("kai.vehicle.reid.pth.batch",4));
        if(images.size()>configured) throw new IllegalArgumentException("FastReID batch exceeds configured maximum: "+images.size()+" > "+configured);
        if(!batchCudaUsable() || batchGate==BatchGate.REJECTED) return sequential(images);
        if(batchGate==BatchGate.PROMOTED) return forwardBatch(images,true);

        // First real batch: compare against the already-proven N=1 CUDA path.
        long b0=System.nanoTime();
        List<KAIVehicleReIdModel.Embedding> batched=forwardBatch(images,true);
        double batchMs=(System.nanoTime()-b0)/1e6;
        long s0=System.nanoTime();
        List<KAIVehicleReIdModel.Embedding> control=sequential(images);
        double sequentialMs=(System.nanoTime()-s0)/1e6;
        double minCos=1.0,maxAbs=0.0;
        for(int i=0;i<images.size();i++){
            float[]a=batched.get(i).vector(),b=control.get(i).vector();
            minCos=Math.min(minCos,KAIVehicleReIdModel.cosine(a,b));
            for(int j=0;j<a.length;j++)maxAbs=Math.max(maxAbs,Math.abs((double)a[j]-b[j]));
        }
        double minCosReq=propDouble("kai.vehicle.reid.pth.batch.minCosine",0.999);
        double maxAbsReq=propDouble("kai.vehicle.reid.pth.batch.maxAbs",0.05);
        double minSpeedup=propDouble("kai.vehicle.reid.pth.batch.minSpeedup",1.05);
        double speedup=batchMs<=0?0:sequentialMs/batchMs;
        boolean numerical=minCos>=minCosReq&&maxAbs<=maxAbsReq&&!batchCudaDisabled;
        boolean performance=speedup>=minSpeedup;
        batchGate=numerical&&performance?BatchGate.PROMOTED:BatchGate.REJECTED;
        if(batchGate==BatchGate.REJECTED) batchCudaDisabled=true;
        if(batchGateProfileKey!=null) KAIVisionGateProfile.store(batchGateProfileKey,batchGate.name());
        System.out.printf(Locale.ROOT,"[KAI-VEHICLE-REID-PTH-BATCH-GATE] batch=%d batch.ms=%.3f sequential.ms=%.3f speedup=%.3fx minCos=%.9f maxAbs=%.9g numerical=%s performance=%s minSpeedup=%.3f decision=%s persisted=%s key=%s version=%s%n",images.size(),batchMs,sequentialMs,speedup,minCos,maxAbs,numerical,performance,minSpeedup,batchGate,batchGateProfileKey!=null,KAIVisionGateProfile.shortId(batchGateProfileKey),VERSION);
        System.out.flush();
        return batchGate==BatchGate.PROMOTED?batched:control;
    }


    private KAIVehicleReIdModel.Embedding embedResidentOrCpu(BufferedImage image){
        if(!cudaUsable()||residentGate==ResidentGate.REJECTED) return cpuFallbackEmbed(image,"CUDA_UNAVAILABLE_OR_REJECTED");
        if(residentGate==ResidentGate.PROMOTED || !Boolean.parseBoolean(System.getProperty("kai.vehicle.reid.pth.resident.validate","true"))){
            try{return forwardResident(image);}catch(Throwable ex){return residentFailureFallback(image,ex);}
        }
        KAIVehicleReIdModel.Embedding gpu;
        try{gpu=forwardResident(image);}catch(Throwable ex){return residentFailureFallback(image,ex);}
        KAIVehicleReIdModel.Embedding cpu=cpuFallbackEmbed(image,"RESIDENT_NUMERICAL_CONTROL");
        float[] a=gpu.vector(),b=cpu.vector();
        double cos=KAIVehicleReIdModel.cosine(a,b),maxAbs=0.0;
        for(int i=0;i<a.length;i++)maxAbs=Math.max(maxAbs,Math.abs((double)a[i]-b[i]));
        double minCos=propDouble("kai.vehicle.reid.pth.resident.minCosine",0.999);
        double maxAbsReq=propDouble("kai.vehicle.reid.pth.resident.maxAbs",0.05);
        boolean numerical=cos>=minCos&&maxAbs<=maxAbsReq;
        residentGate=numerical?ResidentGate.PROMOTED:ResidentGate.REJECTED;
        if(residentGate==ResidentGate.REJECTED)cudaDisabled=true;
        if(residentGateProfileKey!=null)KAIVisionGateProfile.store(residentGateProfileKey,residentGate.name());
        System.out.printf(Locale.ROOT,
                "[KAI-VEHICLE-REID-PTH-RESIDENT-GATE] cosine=%.9f maxAbs=%.9g minCos=%.6f maxAbsLimit=%.6f numerical=%s decision=%s cpuPolicy=FALLBACK_ONLY persisted=%s key=%s version=%s%n",
                cos,maxAbs,minCos,maxAbsReq,numerical,residentGate,residentGateProfileKey!=null,KAIVisionGateProfile.shortId(residentGateProfileKey),VERSION);
        System.out.flush();
        return numerical?gpu:cpu;
    }

    private KAIVehicleReIdModel.Embedding residentFailureFallback(BufferedImage image,Throwable ex){
        // Runtime failures disable CUDA for the current model instance only. Do not persist an
        // arbitrary transient failure (for example temporary VRAM pressure) as a numerical rejection.
        residentGate=ResidentGate.REJECTED;cudaDisabled=true;batchCudaDisabled=true;
        System.out.printf(Locale.ROOT,"[KAI-VEHICLE-REID-PTH-RESIDENT] FALLBACK=CPU type=%s reason=%s cpuPolicy=FAILURE_ONLY persisted=false version=%s%n",
                ex.getClass().getSimpleName(),oneLine(ex),VERSION);System.out.flush();
        return cpuFallbackEmbed(image,"CUDA_RESIDENT_FAILURE");
    }

    private KAIVehicleReIdModel.Embedding cpuFallbackEmbed(BufferedImage image,String reason){
        boolean oldCuda=cudaDisabled,oldBatch=batchCudaDisabled;
        cudaDisabled=true;batchCudaDisabled=true;
        long t0=System.nanoTime();
        boolean control="RESIDENT_NUMERICAL_CONTROL".equals(reason);
        try{
            KAIVehicleReIdModel.Embedding e=forwardBatch(List.of(image),false).get(0);
            long ns=System.nanoTime()-t0;
            if(control){numericalControlExecutions.incrementAndGet();numericalControlNanos.addAndGet(ns);}
            else {cpuFallbackExecutions.incrementAndGet();cpuFallbackNanos.addAndGet(ns);}
            System.out.printf(Locale.ROOT,"[KAI-VEHICLE-REID-PTH-CPU-FALLBACK] reason=%s productionFallback=%s backend=%s version=%s%n",reason,!control,e.backend(),VERSION);
            return e;
        }finally{cudaDisabled=oldCuda;batchCudaDisabled=oldBatch;}
    }

    private KAIVehicleReIdModel.Embedding forwardResident(BufferedImage image){
        ensureOpen();
        long all0=System.nanoTime();
        long p0=System.nanoTime();TN host=preprocess(image,width,height,mean,std);double preMs=(System.nanoTime()-p0)/1e6;
        String tag="[KAI-VEHICLE-REID-PTH-RESIDENT]";
        trace("%s BEGIN image=%dx%d input=%dx%d device=%s cpuPolicy=FALLBACK_ONLY",tag,image.getWidth(),image.getHeight(),width,height,cuda.deviceName());
        long i0=System.nanoTime();
        try(DeviceScope scope=new DeviceScope()){
            KAIVisionCudaConvExecutor.DeviceTensor x=scope.own(cuda.uploadTensor(1,3,height,width,host.d));
            long s0=System.nanoTime();
            x=scope.own(convResident("backbone.conv1",x,2,3));bnResident("backbone.bn1",x);cuda.reluResident(x);x=scope.own(cuda.maxPool3x3CeilResident(x));
            trace("%s stage=stem SUBMITTED shape=%s enqueue.ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);
            s0=System.nanoTime();x=stageResident(scope,1,x,1,true);trace("%s stage=layer1 SUBMITTED shape=%s enqueue.ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);
            s0=System.nanoTime();x=stageResident(scope,2,x,2,true);trace("%s stage=layer2 SUBMITTED shape=%s enqueue.ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);
            s0=System.nanoTime();x=stageResident(scope,3,x,2,true);trace("%s stage=layer3 SUBMITTED shape=%s enqueue.ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);
            s0=System.nanoTime();x=stageResident(scope,4,x,1,false);trace("%s stage=layer4 SUBMITTED shape=%s enqueue.ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);
            s0=System.nanoTime();x=scope.own(cuda.gemResident(x,gemP));headBnResident(x);cuda.l2NormalizeResident(x);
            float[] vec=cuda.downloadTensor(x); // one and only graph D2H; also synchronizes all prior kernels
            double headMs=(System.nanoTime()-s0)/1e6;
            double inferMs=(System.nanoTime()-i0)/1e6,totalMs=(System.nanoTime()-all0)/1e6;
            String backend="KAI_NATIVE_FASTREID_PTH_PHOENIX_CUDA_RESIDENT_"+VERSION;
            trace("%s stage=head END dimensions=%d ms=%.3f",tag,vec.length,headMs);
            trace("%s END h2d.count=1 d2h.count=1 dimensions=%d preprocess.ms=%.3f inference.ms=%.3f total.ms=%.3f backend=%s",tag,vec.length,preMs,inferMs,totalMs,backend);
            residentExecutions.incrementAndGet();
            residentH2d.incrementAndGet();
            residentD2h.incrementAndGet();
            residentNanos.addAndGet(System.nanoTime()-all0);
            return new KAIVehicleReIdModel.Embedding(vec,preMs,inferMs,backend);
        }
    }

    private KAIVisionCudaConvExecutor.DeviceTensor stageResident(DeviceScope scope,int stage,
            KAIVisionCudaConvExecutor.DeviceTensor x,int firstStride,boolean ibn){
        for(int block=0;block<BLOCKS[stage-1];block++){
            int stride=block==0?firstStride:1;String p="backbone.layer"+stage+"."+block;
            x=bottleneckResident(scope,p,x,stride,ibn);
            if(contains(NL_INDEX[stage-1],block)){
                int ordinal=nlOrdinal(NL_INDEX[stage-1],block);String np="backbone.NL_"+stage+"."+ordinal;
                if(has(np+".g.weight"))x=nonLocalResident(scope,np,x);else throw new IllegalArgumentException("FastReID checkpoint missing expected NonLocal tensor: "+np+".g.weight");
            }
        }
        return x;
    }

    private KAIVisionCudaConvExecutor.DeviceTensor bottleneckResident(DeviceScope scope,String p,
            KAIVisionCudaConvExecutor.DeviceTensor input,int stride,boolean useIbn){
        KAIVisionCudaConvExecutor.DeviceTensor y=scope.own(convResident(p+".conv1",input,1,0));
        if(useIbn)ibnResident(p+".bn1",y);else bnResident(p+".bn1",y);cuda.reluResident(y);
        y=scope.own(convResident(p+".conv2",y,stride,1));bnResident(p+".bn2",y);cuda.reluResident(y);
        y=scope.own(convResident(p+".conv3",y,1,0));bnResident(p+".bn3",y);
        KAIVisionCudaConvExecutor.DeviceTensor residual=input;
        if(has(p+".downsample.0.weight")){residual=scope.own(convResident(p+".downsample.0",input,stride,0));bnResident(p+".downsample.1",residual);}
        if(!y.sameShape(residual))throw new IllegalStateException("FastReID resident residual shape mismatch at "+p+": "+y+" vs "+residual);
        cuda.addResident(y,residual);cuda.reluResident(y);return y;
    }

    private KAIVisionCudaConvExecutor.DeviceTensor nonLocalResident(DeviceScope scope,String p,
            KAIVisionCudaConvExecutor.DeviceTensor x){
        KAIVisionCudaConvExecutor.DeviceTensor g=scope.own(convResident(p+".g",x,1,0));
        KAIVisionCudaConvExecutor.DeviceTensor theta=scope.own(convResident(p+".theta",x,1,0));
        KAIVisionCudaConvExecutor.DeviceTensor phi=scope.own(convResident(p+".phi",x,1,0));
        if(g.c!=1||theta.c!=1||phi.c!=1||g.h!=x.h||g.w!=x.w)throw new UnsupportedOperationException("FastReID resident NonLocal requires inter_channels=1 at "+p+"; got "+g);
        KAIVisionCudaConvExecutor.DeviceTensor y=scope.own(cuda.nonLocalInter1Resident(g,theta,phi));
        KAIVisionCudaConvExecutor.DeviceTensor z=scope.own(convResident(p+".W.0",y,1,0));bnResident(p+".W.1",z);
        if(!z.sameShape(x))throw new IllegalStateException("FastReID resident NonLocal W shape mismatch at "+p);
        cuda.addResident(z,x);return z;
    }

    private KAIVisionCudaConvExecutor.DeviceTensor convResident(String base,KAIVisionCudaConvExecutor.DeviceTensor x,int stride,int pad){
        KAITorchTensor wt=req(base+".weight");float[] bias=optData(base+".bias");int[] ws=wt.shape();
        if(ws.length!=4||ws[1]!=x.c)throw new IllegalArgumentException("FastReID resident Conv shape mismatch "+base+" weight="+Arrays.toString(ws)+" input="+x);
        return cuda.convResident(base+".weight",base+".bias",x,ws,wt.data(),bias,stride,stride,pad,pad,1,1,1);
    }

    private void bnResident(String p,KAIVisionCudaConvExecutor.DeviceTensor x){
        cuda.batchNormResident(p,x,req(p+".weight").data(),req(p+".bias").data(),req(p+".running_mean").data(),req(p+".running_var").data());
    }

    private void ibnResident(String p,KAIVisionCudaConvExecutor.DeviceTensor x){
        cuda.ibnResident(p,x,req(p+".IN.weight").data(),req(p+".IN.bias").data(),req(p+".BN.weight").data(),req(p+".BN.bias").data(),req(p+".BN.running_mean").data(),req(p+".BN.running_var").data());
    }

    private void headBnResident(KAIVisionCudaConvExecutor.DeviceTensor x){
        String p=has("heads.bottleneck.0.weight")?"heads.bottleneck.0":has("heads.bnneck.weight")?"heads.bnneck":null;
        if(p!=null)bnResident(p,x);
    }

    private static final class DeviceScope implements AutoCloseable{
        private final ArrayList<KAIVisionCudaConvExecutor.DeviceTensor> tensors=new ArrayList<>();
        KAIVisionCudaConvExecutor.DeviceTensor own(KAIVisionCudaConvExecutor.DeviceTensor t){tensors.add(t);return t;}
        @Override public void close(){for(int i=tensors.size()-1;i>=0;i--)try{tensors.get(i).close();}catch(Throwable ignored){}}
    }

    private List<KAIVehicleReIdModel.Embedding> sequential(List<BufferedImage> images){
        ArrayList<KAIVehicleReIdModel.Embedding> out=new ArrayList<>(images.size());
        for(BufferedImage image:images) out.add(embed(image));
        return List.copyOf(out);
    }

    private List<KAIVehicleReIdModel.Embedding> forwardBatch(List<BufferedImage> images,boolean batchCall){
        ensureOpen();
        final int n=images.size();
        long all0=System.nanoTime();
        String currentStage="preprocess";
        String tag=batchCall?"[KAI-VEHICLE-REID-PTH-BATCH]":"[KAI-VEHICLE-REID-PTH-FORWARD]";
        if(batchCall) trace("%s BEGIN batch=%d input=%dx%d backend=%s",tag,n,width,height,cudaUsable()?"PHOENIX_CUDA_BATCH":"CPU");
        else trace("%s BEGIN image=%dx%d input=%dx%d backend=%s",tag,images.get(0).getWidth(),images.get(0).getHeight(),width,height,cudaUsable()?"PHOENIX_CUDA_CONV":"CPU");
        try{
            long p0=System.nanoTime();
            TN x=preprocessBatch(images,width,height,mean,std);
            double preMs=(System.nanoTime()-p0)/1e6;
            trace("%s stage=preprocess END shape=%s ms=%.3f",tag,x,preMs);

            long i0=System.nanoTime();
            currentStage="stem"; long s0=System.nanoTime(); trace("%s stage=stem BEGIN shape=%s",tag,x);
            x=conv("backbone.conv1",x,2,3);x=bn("backbone.bn1",x);reluInPlace(x.d);x=maxPool3x3Ceil(x);
            trace("%s stage=stem END shape=%s ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);

            currentStage="layer1"; s0=System.nanoTime();trace("%s stage=layer1 BEGIN shape=%s",tag,x);
            x=stage(1,x,1,true);trace("%s stage=layer1 END shape=%s ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);
            currentStage="layer2";s0=System.nanoTime();trace("%s stage=layer2 BEGIN shape=%s",tag,x);
            x=stage(2,x,2,true);trace("%s stage=layer2 END shape=%s ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);
            currentStage="layer3";s0=System.nanoTime();trace("%s stage=layer3 BEGIN shape=%s",tag,x);
            x=stage(3,x,2,true);trace("%s stage=layer3 END shape=%s ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);
            currentStage="layer4";s0=System.nanoTime();trace("%s stage=layer4 BEGIN shape=%s",tag,x);
            x=stage(4,x,1,false);trace("%s stage=layer4 END shape=%s ms=%.3f",tag,x,(System.nanoTime()-s0)/1e6);

            currentStage="gem";s0=System.nanoTime();trace("%s stage=gem BEGIN shape=%s p=%.6f",tag,x,gemP);
            float[][] vv=gem(x,gemP);trace("%s stage=gem END batch=%d dimensions=%d ms=%.3f",tag,n,vv[0].length,(System.nanoTime()-s0)/1e6);
            currentStage="bnneck";s0=System.nanoTime();trace("%s stage=bnneck BEGIN batch=%d dimensions=%d",tag,n,vv[0].length);
            for(int b=0;b<n;b++){vv[b]=headBn(vv[b]);KAIVehicleReIdModel.l2Normalize(vv[b]);}
            trace("%s stage=bnneck END batch=%d dimensions=%d ms=%.3f",tag,n,vv[0].length,(System.nanoTime()-s0)/1e6);
            double inferMs=(System.nanoTime()-i0)/1e6;
            double totalMs=(System.nanoTime()-all0)/1e6;
            String backend=n>1?(batchCudaUsable()?"KAI_NATIVE_FASTREID_PTH_PHOENIX_CUDA_BATCH_"+VERSION:"KAI_NATIVE_FASTREID_PTH_CPU_BATCH_"+VERSION):(cudaUsable()?"KAI_NATIVE_FASTREID_PTH_PHOENIX_CUDA_CONV_"+VERSION:"KAI_NATIVE_FASTREID_PTH_CPU_"+VERSION);
            trace("%s END batch=%d dimensions=%d preprocess.ms=%.3f inference.ms=%.3f total.ms=%.3f perItem.ms=%.3f backend=%s",tag,n,vv[0].length,preMs,inferMs,totalMs,totalMs/n,backend);
            ArrayList<KAIVehicleReIdModel.Embedding> out=new ArrayList<>(n);
            double perPre=preMs/n,perInfer=inferMs/n;
            for(int b=0;b<n;b++) out.add(new KAIVehicleReIdModel.Embedding(vv[b],perPre,perInfer,backend));
            return List.copyOf(out);
        }catch(Throwable ex){
            System.out.printf(Locale.ROOT,"%s ERROR batch=%d stage=%s type=%s message=%s total.ms=%.3f%n",tag,n,currentStage,ex.getClass().getName(),oneLine(ex),(System.nanoTime()-all0)/1e6);
            System.out.flush();
            if(ex instanceof RuntimeException r)throw r;if(ex instanceof Error e)throw e;throw new IllegalStateException(ex);
        }
    }

    private TN stage(int stage,TN x,int firstStride,boolean ibn){
        for(int block=0;block<BLOCKS[stage-1];block++){
            int stride=block==0?firstStride:1;String p="backbone.layer"+stage+"."+block;
            x=bottleneck(p,x,stride,ibn);
            if(contains(NL_INDEX[stage-1],block)){
                int ordinal=nlOrdinal(NL_INDEX[stage-1],block);String np="backbone.NL_"+stage+"."+ordinal;
                if(has(np+".g.weight"))x=nonLocal(np,x);else throw new IllegalArgumentException("FastReID checkpoint missing expected NonLocal tensor: "+np+".g.weight");
            }
        }
        return x;
    }

    private TN bottleneck(String p,TN input,int stride,boolean ibn){
        TN y=conv(p+".conv1",input,1,0);y=ibn?ibn(p+".bn1",y):bn(p+".bn1",y);reluInPlace(y.d);
        y=conv(p+".conv2",y,stride,1);y=bn(p+".bn2",y);reluInPlace(y.d);
        y=conv(p+".conv3",y,1,0);y=bn(p+".bn3",y);
        TN residual=input;
        if(has(p+".downsample.0.weight")){residual=convNamed(p+".downsample.0",input,stride,0);residual=bn(p+".downsample.1",residual);}
        if(!y.sameShape(residual))throw new IllegalStateException("FastReID residual shape mismatch at "+p+": "+y+" vs "+residual);
        for(int i=0;i<y.d.length;i++)y.d[i]+=residual.d[i];reluInPlace(y.d);return y;
    }

    private TN nonLocal(String p,TN x){
        TN g=convNamed(p+".g",x,1,0),theta=convNamed(p+".theta",x,1,0),phi=convNamed(p+".phi",x,1,0);
        if(g.c!=theta.c||g.c!=phi.c||g.n!=x.n)throw new IllegalArgumentException("FastReID NonLocal shape mismatch at "+p);
        int inter=g.c,sp=x.h*x.w;if(inter>16)throw new UnsupportedOperationException("FastReID NonLocal inter_channels="+inter+" is outside the direct KAI profile (expected 1)");
        float[] y=new float[x.n*inter*sp];
        for(int b=0;b<x.n;b++){
            int base=b*inter*sp;
            if(inter==1){double dot=0;for(int j=0;j<sp;j++)dot+=(double)phi.d[base+j]*g.d[base+j];float scale=(float)(dot/sp);for(int i=0;i<sp;i++)y[base+i]=theta.d[base+i]*scale;}
            else{
                for(int i=0;i<sp;i++)for(int k=0;k<inter;k++){double sum=0;for(int j=0;j<sp;j++){double f=0;for(int q=0;q<inter;q++)f+=(double)theta.d[base+q*sp+i]*phi.d[base+q*sp+j];sum+=(f/sp)*g.d[base+k*sp+j];}y[base+k*sp+i]=(float)sum;}
            }
        }
        TN z=convNamed(p+".W.0",new TN(x.n,inter,x.h,x.w,y),1,0);z=bn(p+".W.1",z);
        if(!z.sameShape(x))throw new IllegalStateException("FastReID NonLocal W shape mismatch at "+p);
        for(int i=0;i<z.d.length;i++)z.d[i]+=x.d[i];return z;
    }

    private TN conv(String base,TN x,int stride,int pad){return convNamed(base,x,stride,pad);}
    private TN convNamed(String base,TN x,int stride,int pad){
        KAITorchTensor wt=req(base+".weight");float[]bias=optData(base+".bias");int[]ws=wt.shape();
        if(ws.length!=4||ws[1]!=x.c)throw new IllegalArgumentException("FastReID Conv shape mismatch "+base+" weight="+Arrays.toString(ws)+" input="+x);
        boolean cudaHere=x.n>1?batchCudaUsable():cudaUsable();
        if(cudaHere){
            long t0=System.nanoTime();if(traceConvs)trace("[KAI-VEHICLE-REID-PTH-CONV] BEGIN name=%s input=%s weight=%s stride=%d pad=%d backend=%s",base,x,Arrays.toString(ws),stride,pad,x.n>1?"PHOENIX_CUDA_BATCH":"PHOENIX_CUDA");
            try{
                KAIVisionCudaConvExecutor.ConvResult r=x.n>1?
                        cuda.convBatch(base+".weight",base+".bias",new int[]{x.n,x.c,x.h,x.w},x.d,ws,wt.data(),bias,stride,stride,pad,pad,1,1,1):
                        cuda.conv(base+".weight",base+".bias",new int[]{1,x.c,x.h,x.w},x.d,ws,wt.data(),bias,stride,stride,pad,pad,1,1,1);
                TN out=new TN(r.shape()[0],r.shape()[1],r.shape()[2],r.shape()[3],r.data());
                if(traceConvs)trace("[KAI-VEHICLE-REID-PTH-CONV] END name=%s output=%s cuda.ms=%.3f wall.ms=%.3f",base,out,r.ms(),(System.nanoTime()-t0)/1e6);return out;
            }catch(Throwable ex){
                String action;
                if(x.n>1){batchCudaDisabled=true;action="CPU_BATCH_REMAINDER_SINGLE_CUDA_RETAINED";}
                else{cudaDisabled=true;batchCudaDisabled=true;action="CPU_FOR_REMAINDER_OF_MODEL";}
                System.out.printf(Locale.ROOT,"[KAI-VEHICLE-REID-PTH-CUDA] FALLBACK name=%s batch=%d type=%s reason=%s action=%s%n",base,x.n,ex.getClass().getSimpleName(),oneLine(ex),action);System.out.flush();
            }
        }
        long t0=System.nanoTime();TN out=cpuConv(base,x,wt,bias,stride,pad);if(traceConvs)trace("[KAI-VEHICLE-REID-PTH-CONV] END name=%s output=%s backend=CPU wall.ms=%.3f",base,out,(System.nanoTime()-t0)/1e6);return out;
    }

    private static TN cpuConv(String name,TN x,KAITorchTensor wt,float[]bias,int stride,int pad){
        int[]ws=wt.shape();int oc=ws[0],ic=ws[1],kh=ws[2],kw=ws[3];int oh=(x.h+2*pad-kh)/stride+1,ow=(x.w+2*pad-kw)/stride+1;
        float[]out=new float[x.n*oc*oh*ow],w=wt.data();int inPlane=x.h*x.w,outPlane=oh*ow,kPlane=kh*kw,sampleIn=x.c*inPlane,sampleOut=oc*outPlane;
        AtomicReference<RuntimeException>failure=new AtomicReference<>();
        IntStream.range(0,x.n*oc).parallel().forEach(bo->{try{int b=bo/oc,o=bo%oc,ob=b*sampleOut+o*outPlane;for(int yy=0;yy<oh;yy++)for(int xx=0;xx<ow;xx++){double sum=bias==null?0:bias[o];int iy0=yy*stride-pad,ix0=xx*stride-pad;for(int c=0;c<ic;c++){int ib=b*sampleIn+c*inPlane,wb=(o*ic+c)*kPlane;for(int ky=0;ky<kh;ky++){int iy=iy0+ky;if(iy<0||iy>=x.h)continue;for(int kx=0;kx<kw;kx++){int ix=ix0+kx;if(ix<0||ix>=x.w)continue;sum+=(double)x.d[ib+iy*x.w+ix]*w[wb+ky*kw+kx];}}}out[ob+yy*ow+xx]=(float)sum;}}catch(RuntimeException ex){failure.compareAndSet(null,ex);}});
        if(failure.get()!=null)throw failure.get();return new TN(x.n,oc,oh,ow,out);
    }

    private TN bn(String p,TN x){
        float[]gamma=req(p+".weight").data(),beta=req(p+".bias").data(),mean=req(p+".running_mean").data(),var=req(p+".running_var").data();
        if(gamma.length!=x.c||beta.length!=x.c||mean.length!=x.c||var.length!=x.c)throw new IllegalArgumentException("FastReID BN channels mismatch at "+p);
        float[]o=x.d.clone();int plane=x.h*x.w,sample=x.c*plane;
        for(int b=0;b<x.n;b++)for(int c=0;c<x.c;c++){float mul=(float)(gamma[c]/Math.sqrt(var[c]+1e-5)),add=beta[c]-mean[c]*mul;int q=b*sample+c*plane;for(int i=0;i<plane;i++)o[q+i]=o[q+i]*mul+add;}
        return new TN(x.n,x.c,x.h,x.w,o);
    }

    private TN ibn(String p,TN x){
        int half=x.c/2,plane=x.h*x.w,sample=x.c*plane;float[]o=new float[x.d.length];KAITorchTensor iw=req(p+".IN.weight"),ib=req(p+".IN.bias");
        if(iw.size()!=half||ib.size()!=half)throw new IllegalArgumentException("FastReID IBN IN channels mismatch at "+p);
        float[]gamma=req(p+".BN.weight").data(),beta=req(p+".BN.bias").data(),mean=req(p+".BN.running_mean").data(),var=req(p+".BN.running_var").data();int rest=x.c-half;if(gamma.length!=rest)throw new IllegalArgumentException("FastReID IBN BN channels mismatch at "+p);
        for(int b=0;b<x.n;b++){
            int sb=b*sample;
            for(int c=0;c<half;c++){int base=sb+c*plane;double m=0;for(int i=0;i<plane;i++)m+=x.d[base+i];m/=plane;double vv=0;for(int i=0;i<plane;i++){double d=x.d[base+i]-m;vv+=d*d;}vv/=plane;float mul=(float)(iw.data()[c]/Math.sqrt(vv+1e-5)),add=(float)(ib.data()[c]-m*mul);for(int i=0;i<plane;i++)o[base+i]=x.d[base+i]*mul+add;}
            for(int q=0;q<rest;q++){int c=half+q,base=sb+c*plane;float mul=(float)(gamma[q]/Math.sqrt(var[q]+1e-5)),add=beta[q]-mean[q]*mul;for(int i=0;i<plane;i++)o[base+i]=x.d[base+i]*mul+add;}
        }
        return new TN(x.n,x.c,x.h,x.w,o);
    }

    private static TN maxPool3x3Ceil(TN x){
        int k=3,s=2,p=0;int oh=(int)Math.floor((x.h+2.0*p-k+s-1)/s+1),ow=(int)Math.floor((x.w+2.0*p-k+s-1)/s+1);if((oh-1)*s>=x.h+p)oh--;if((ow-1)*s>=x.w+p)ow--;
        float[]o=new float[x.n*x.c*oh*ow];int inPlane=x.h*x.w,outPlane=oh*ow,inSample=x.c*inPlane,outSample=x.c*outPlane;
        for(int b=0;b<x.n;b++)for(int c=0;c<x.c;c++)for(int yy=0;yy<oh;yy++)for(int xx=0;xx<ow;xx++){float m=Float.NEGATIVE_INFINITY;int y0=yy*s-p,x0=xx*s-p;for(int ky=0;ky<k;ky++){int iy=y0+ky;if(iy<0||iy>=x.h)continue;for(int kx=0;kx<k;kx++){int ix=x0+kx;if(ix<0||ix>=x.w)continue;m=Math.max(m,x.d[b*inSample+c*inPlane+iy*x.w+ix]);}}o[b*outSample+c*outPlane+yy*ow+xx]=m;}
        return new TN(x.n,x.c,oh,ow,o);
    }

    private static float[][] gem(TN x,float p){
        int plane=x.h*x.w,sample=x.c*plane;float inv=1f/p;float[][]v=new float[x.n][x.c];
        for(int b=0;b<x.n;b++)for(int c=0;c<x.c;c++){double s=0;int q=b*sample+c*plane;for(int i=0;i<plane;i++)s+=Math.pow(Math.max(1e-6f,x.d[q+i]),p);v[b][c]=(float)Math.pow(s/plane,inv);}return v;
    }

    private float[] headBn(float[]v){
        String p=has("heads.bottleneck.0.weight")?"heads.bottleneck.0":has("heads.bnneck.weight")?"heads.bnneck":null;if(p==null)return v;
        float[]g=req(p+".weight").data(),b=req(p+".bias").data(),m=req(p+".running_mean").data(),vv=req(p+".running_var").data();if(g.length!=v.length)throw new IllegalArgumentException("FastReID BNNeck dimensions mismatch");
        float[]o=new float[v.length];for(int i=0;i<v.length;i++)o[i]=(float)((v[i]-m[i])/Math.sqrt(vv[i]+1e-5)*g[i]+b[i]);return o;
    }

    static TN preprocess(BufferedImage src,int w,int h,float[]mean,float[]std){return preprocessBatch(List.of(src),w,h,mean,std);}
    static TN preprocessBatch(List<BufferedImage> images,int w,int h,float[]mean,float[]std){
        int plane=w*h,sample=3*plane;float[]o=new float[images.size()*sample];
        for(int b=0;b<images.size();b++){
            BufferedImage src=images.get(b),resized=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);Graphics2D g=resized.createGraphics();try{g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BICUBIC);g.drawImage(src,0,0,w,h,null);}finally{g.dispose();}
            int[]rgb=resized.getRGB(0,0,w,h,null,0,w);int sb=b*sample;for(int i=0;i<rgb.length;i++){int q=rgb[i];float r=(q>>>16)&255,gg=(q>>>8)&255,bb=q&255;o[sb+i]=(r-mean[0])/std[0];o[sb+plane+i]=(gg-mean[1])/std[1];o[sb+2*plane+i]=(bb-mean[2])/std[2];}
        }
        return new TN(images.size(),3,h,w,o);
    }

    private static LinkedHashMap<String,KAITorchTensor> canonicalize(Map<String,KAITorchTensor> raw){LinkedHashMap<String,KAITorchTensor>out=new LinkedHashMap<>();for(var e:raw.entrySet()){String k=e.getKey();boolean changed=true;while(changed){changed=false;for(String p:new String[]{"model.","state_dict.","module.","_orig_mod."})if(k.startsWith(p)){k=k.substring(p.length());changed=true;}}out.putIfAbsent(k,new KAITorchTensor(k,e.getValue().shape(),e.getValue().data()));}return out;}

    private static void validateProfile(Map<String,KAITorchTensor>s,Path p)throws IOException{
        requireKey(s,p,"backbone.conv1.weight");requireBnKeys(s,p,"backbone.bn1");
        for(int stage=1;stage<=4;stage++){int blocks=BLOCKS[stage-1];for(int block=0;block<blocks;block++){String q="backbone.layer"+stage+"."+block;requireKey(s,p,q+".conv1.weight");if(stage<4)requireIbnKeys(s,p,q+".bn1");else requireBnKeys(s,p,q+".bn1");requireKey(s,p,q+".conv2.weight");requireBnKeys(s,p,q+".bn2");requireKey(s,p,q+".conv3.weight");requireBnKeys(s,p,q+".bn3");if(block==0){requireKey(s,p,q+".downsample.0.weight");requireBnKeys(s,p,q+".downsample.1");}}}
        for(int stage:new int[]{2,3})for(int i=0;i<NL_INDEX[stage-1].length;i++){String q="backbone.NL_"+stage+"."+i;requireKey(s,p,q+".g.weight");requireKey(s,p,q+".theta.weight");requireKey(s,p,q+".phi.weight");requireKey(s,p,q+".W.0.weight");requireBnKeys(s,p,q+".W.1");}
        requireKey(s,p,"heads.pool_layer.p");String head=s.containsKey("heads.bottleneck.0.weight")?"heads.bottleneck.0":s.containsKey("heads.bnneck.weight")?"heads.bnneck":null;if(head==null)throw new IOException("Unsupported Vehicle Re-ID PyTorch checkpoint for "+PROFILE+": missing FastReID BNNeck in "+p);requireBnKeys(s,p,head);
        int[]conv=s.get("backbone.conv1.weight").shape();if(!Arrays.equals(conv,new int[]{64,3,7,7}))throw new IOException("Unsupported FastReID backbone.conv1 shape: "+Arrays.toString(conv));int[]last=s.get("backbone.layer4.2.conv3.weight").shape();if(last.length!=4||last[0]!=2048)throw new IOException("Unsupported FastReID R50 output shape: "+Arrays.toString(last));int[]nl=s.get("backbone.NL_2.0.g.weight").shape();if(nl.length!=4||nl[0]>16)throw new IOException("Unsupported FastReID NonLocal shape: "+Arrays.toString(nl));
    }
    private static void requireKey(Map<String,KAITorchTensor>s,Path p,String k)throws IOException{if(!s.containsKey(k))throw new IOException("Unsupported Vehicle Re-ID PyTorch checkpoint for "+PROFILE+": missing "+k+" in "+p);}
    private static void requireBnKeys(Map<String,KAITorchTensor>s,Path p,String q)throws IOException{requireKey(s,p,q+".weight");requireKey(s,p,q+".bias");requireKey(s,p,q+".running_mean");requireKey(s,p,q+".running_var");}
    private static void requireIbnKeys(Map<String,KAITorchTensor>s,Path p,String q)throws IOException{requireKey(s,p,q+".IN.weight");requireKey(s,p,q+".IN.bias");requireBnKeys(s,p,q+".BN");}

    private static float[]checkpointVector(Map<String,KAITorchTensor>s,String k,float[]def){KAITorchTensor t=s.get(k);if(t==null||t.size()<3)return def.clone();return new float[]{t.data()[0],t.data()[1],t.data()[2]};}
    private static float scalar(Map<String,KAITorchTensor>s,String k,float def){KAITorchTensor t=s.get(k);return t==null||t.size()==0?def:t.data()[0];}
    private KAITorchTensor req(String k){KAITorchTensor v=t.get(k);if(v==null)throw new IllegalArgumentException("Missing FastReID tensor: "+k);return v;}
    private boolean has(String k){return t.containsKey(k);}private float[]optData(String k){KAITorchTensor v=t.get(k);return v==null?null:v.data();}
    private static boolean contains(int[]a,int v){for(int x:a)if(x==v)return true;return false;}private static int nlOrdinal(int[]a,int block){for(int i=0;i<a.length;i++)if(a[i]==block)return i;throw new IllegalArgumentException();}
    private static void reluInPlace(float[]a){for(int i=0;i<a.length;i++)if(a[i]<0)a[i]=0;}
    private static int clampBatch(int b){return Math.max(1,Math.min(8,b));}
    private boolean cudaUsable(){return cuda!=null&&!cudaDisabled;}
    private boolean batchCudaUsable(){return cudaUsable()&&!batchCudaDisabled;}
    private static double propDouble(String key,double def){try{double v=Double.parseDouble(System.getProperty(key,Double.toString(def)));return Double.isFinite(v)?v:def;}catch(Exception e){return def;}}
    private void trace(String format,Object...args){if(!traceStages)return;System.out.printf(Locale.ROOT,format+"%n",args);System.out.flush();}
    private static String oneLine(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return(r.getClass().getSimpleName()+": "+String.valueOf(r.getMessage())).replace('\n',' ').replace('\r',' ');}
    private void ensureOpen(){if(closed)throw new IllegalStateException("Vehicle Re-ID PTH model closed");}
    @Override public synchronized void close(){if(closed)return;closed=true;if(cuda!=null)try{cuda.close();}catch(Throwable ignored){}}

    static final class TN{
        final int n,c,h,w;final float[]d;
        TN(int n,int c,int h,int w,float[]d){this.n=n;this.c=c;this.h=h;this.w=w;this.d=d;if(n<=0||c<=0||h<=0||w<=0||d.length!=n*c*h*w)throw new IllegalArgumentException("TN shape/data mismatch");}
        boolean sameShape(TN q){return q!=null&&n==q.n&&c==q.c&&h==q.h&&w==q.w;}
        @Override public String toString(){return"["+n+","+c+","+h+","+w+"]";}
    }
}
