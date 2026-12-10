package cl.mc3d.kai.face;

import cl.mc3d.kai.*;
import java.nio.file.Path;
import java.util.Map;

/** Node-local shared SFace embedding model. One JVM owns weights; siblings proxy embed(). */
public final class KAISharedFaceEmbeddingModel implements KAIFaceEmbeddingModel, AutoCloseable {
    private final Path path;
    private final KAIModelKey key;
    private final KAIModelLease lease;
    private KAISFaceOnnxModel local;
    private KAILocalResourceServer server;
    private KAIModelRuntimeRegistry.Registration evictionRegistration;
    private volatile KAIModelResidency proxyOwner;

    private KAISharedFaceEmbeddingModel(Path path) throws Exception {
        this.path=path.toAbsolutePath().normalize(); key=KAIModelKey.of("FACE_SFACE_ONNX",this.path);
        KAINodeRuntime runtime=KAINodeRuntime.start(); KAIModelLease acquired=KAIModelResidencyManager.tryAcquire(key,runtime).orElse(null);
        KAIModelResidency observed=KAIModelResidencyManager.find(key).orElse(null); boolean owner=acquired!=null&&(observed==null||observed.ownedBy(runtime));
        if(owner){lease=acquired;KAIModelPlacementDecision placement=KAIResourceManager.decidePlacement(key,0);lease.markPlacement(placement);if(placement.cpu())KAIResourceManager.ensureCpuRam(key,key.size());local=KAISFaceOnnxModel.load(this.path);if(!KAIStandaloneTestScope.active())server=KAILocalResourceServer.start(lease,this::handleLocal);lease.markState(placement.gpu()?KAIModelResidencyState.GPU_RESIDENT:KAIModelResidencyState.CPU_RESIDENT);evictionRegistration=KAIModelRuntimeRegistry.register(lease,this::evictOwnedRuntime);proxyOwner=null;}
        else{if(KAIStandaloneTestScope.active())throw new IllegalStateException("Standalone Task Builder requires local SFace ownership: "+key.id());lease=null;local=null;server=null;proxyOwner=awaitOwner();}
    }

    public static KAISharedFaceEmbeddingModel open(Path path){try{return new KAISharedFaceEmbeddingModel(path);}catch(Exception e){throw e instanceof RuntimeException r?r:new IllegalStateException("Cannot open shared SFace model",e);}}
    public Path path(){return path;}
    public boolean owner(){return local!=null;}
    public String summary(){return local!=null?local.summary():"nodeProxy owner="+proxyOwner.ownerInstanceId()+" state="+proxyOwner.state();}

    @Override public float[] embed(KAIFaceTensor face){
        if(local!=null){try(KAIModelUse use=lease.beginTask()){return local.embed(face);}}
        byte[] payload=KAILocalPayloads.floats(face.data());
        KAILocalResourceResponse r=KAILocalResourceClient.invoke(refreshOwner(),KAILocalResourceRequest.of(key.id(),"face.embed",Map.of("channels",Integer.toString(face.channels()),"height",Integer.toString(face.height()),"width",Integer.toString(face.width())),payload));
        if(!r.success())throw new IllegalStateException("Delegated face embedding failed: "+r.error());return KAILocalPayloads.floats(r.payload());
    }

    @Override public int preferredBatchSize(){return local!=null?local.preferredBatchSize():Math.max(1,Integer.getInteger("kai.face.sface.batch.max",16));}
    @Override public String batchBackend(){return local!=null?local.batchBackend():"NODE_LOCAL_PROXY";}

    private KAILocalResourceResponse handleLocal(KAILocalResourceRequest req){long t0=System.nanoTime();if(!"face.embed".equals(req.operation()))return KAILocalResourceResponse.error(req,"UNSUPPORTED_OPERATION:"+req.operation(),lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);int c=Integer.parseInt(req.meta("channels","3")),h=Integer.parseInt(req.meta("height","112")),w=Integer.parseInt(req.meta("width","112"));float[] embedding=local.embed(new KAIFaceTensor(c,h,w,KAILocalPayloads.floats(req.payload())));return KAILocalResourceResponse.ok(req,Map.of("backend",local.executionBackend()),KAILocalPayloads.floats(embedding),lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);}
    private KAIModelResidency refreshOwner(){KAIModelResidency r=KAIModelResidencyManager.find(key).orElse(null);if(r!=null)proxyOwner=r;if(proxyOwner==null)throw new IllegalStateException("SFace owner unavailable");return proxyOwner;}
    private KAIModelResidency awaitOwner(){long deadline=System.nanoTime()+Math.max(5000L,Long.getLong("kai.resource.owner.wait.ms",180000L))*1_000_000L;do{KAIModelResidency r=KAIModelResidencyManager.find(key).orElse(null);if(r!=null&&(r.state()==KAIModelResidencyState.CPU_RESIDENT||r.state()==KAIModelResidencyState.GPU_RESIDENT)&&r.hasLocalEndpoint()&&"KAI_LOCAL_IPC_V2".equals(r.localEndpointProtocol()))return r;try{Thread.sleep(100);}catch(InterruptedException e){Thread.currentThread().interrupt();break;}}while(System.nanoTime()<deadline);throw new IllegalStateException("SFace owner did not become ready: "+key.id());}
    private void evictOwnedRuntime(){if(server!=null)try{server.close();}catch(Exception ignored){}server=null;local=null;}
    @Override public void close(){if(evictionRegistration!=null)try{evictionRegistration.close();}catch(Exception ignored){}evictionRegistration=null;evictOwnedRuntime();if(lease!=null&&lease.isOpen())lease.close();}
}
