package cl.mc3d.kai.ocr;

import cl.mc3d.kai.*;
import java.awt.Polygon;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.Path;
import java.util.*;

/** Node-local shared OCR backend: one physical model residency per node, sibling JVMs proxy recognize(). */
final class KAISharedOcrBackend implements KAIOcrBackend, AutoCloseable {
    private final KAIOcrConfiguration configuration;
    private final KAIModelKey key;
    private final KAIModelLease lease;
    private KAIPaddleOcrBackend local;
    private KAILocalResourceServer server;
    private KAIModelRuntimeRegistry.Registration evictionRegistration;
    private volatile KAIModelResidency proxyOwner;
    private final Status proxyStatus;

    KAISharedOcrBackend(KAIOcrConfiguration configuration) {
        this.configuration=Objects.requireNonNull(configuration,"configuration");
        Path primary=configuration.recognizerModel();
        if(primary==null) throw new IllegalArgumentException("OCR recognizer model is required for shared residency");
        key=KAIModelKey.of("OCR_PADDLE",primary,Map.of("config",configuration.identity()));
        KAINodeRuntime runtime=KAINodeRuntime.start();
        KAIModelLease acquired=KAIModelResidencyManager.tryAcquire(key,runtime).orElse(null);
        KAIModelResidency observed=KAIModelResidencyManager.find(key).orElse(null);
        boolean owner=acquired!=null&&(observed==null||observed.ownedBy(runtime));
        if(owner){
            lease=acquired;
            KAIModelPlacementDecision placement=KAIResourceManager.decidePlacement(key,0);lease.markPlacement(placement);if(placement.cpu())KAIResourceManager.ensureCpuRam(key,key.size());
            KAIPaddleOcrBackend opened=new KAIPaddleOcrBackend(configuration);Status st=opened.status();
            if(!st.runtimeReady()){lease.markState(KAIModelResidencyState.FAILED);lease.close();throw new IllegalStateException("OCR owner backend not ready: "+st.detail());}
            local=opened;server=KAILocalResourceServer.start(lease,this::handleLocal);
            lease.markState(placement.gpu()?KAIModelResidencyState.GPU_RESIDENT:KAIModelResidencyState.CPU_RESIDENT);
            evictionRegistration=KAIModelRuntimeRegistry.register(lease,this::evictOwnedRuntime);
            proxyOwner=null;proxyStatus=null;
        }else{
            lease=null;local=null;server=null;proxyOwner=awaitOwner();
            proxyStatus=new Status(true,true,"NODE_LOCAL_PROXY owner="+proxyOwner.ownerInstanceId()+" state="+proxyOwner.state());
        }
    }

    @Override public String id(){return local!=null?local.id():KAIOcrConfiguration.DEFAULT_BACKEND+"_NODE_PROXY";}
    @Override public Status status(){return local!=null?local.status():proxyStatus;}

    @Override public KAIOcrResult recognize(BufferedImage image,KAIOcrProfile profile){
        if(local!=null){try(KAIModelUse use=lease.beginTask()){return local.recognize(image,profile);}}
        proxyOwner=KAIModelResidencyManager.find(key).orElse(proxyOwner);
        KAILocalResourceResponse r=KAILocalResourceClient.invoke(proxyOwner,KAILocalResourceRequest.of(key.id(),"ocr.recognize",Map.of("profile",(profile==null?KAIOcrProfile.GENERAL:profile).name()),KAILocalPayloads.imagePng(image)));
        if(!r.success())throw new IllegalStateException("Delegated OCR failed: "+r.error());
        return decode(r.payload());
    }

    private KAILocalResourceResponse handleLocal(KAILocalResourceRequest request){
        long t0=System.nanoTime();
        if(!"ocr.recognize".equals(request.operation()))return KAILocalResourceResponse.error(request,"UNSUPPORTED_OPERATION:"+request.operation(),lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);
        KAIOcrProfile profile;try{profile=KAIOcrProfile.valueOf(request.meta("profile",KAIOcrProfile.GENERAL.name()));}catch(Exception e){profile=KAIOcrProfile.GENERAL;}
        KAIOcrResult result=local.recognize(KAILocalPayloads.image(request.payload()),profile);
        return KAILocalResourceResponse.ok(request,Map.of("backend",result.backend(),"route",result.executionRoute()),encode(result),lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);
    }

    private KAIModelResidency awaitOwner(){
        long deadline=System.nanoTime()+Math.max(5_000L,Long.getLong("kai.resource.owner.wait.ms",180_000L))*1_000_000L;
        do{KAIModelResidency r=KAIModelResidencyManager.find(key).orElse(null);if(r!=null&&(r.state()==KAIModelResidencyState.CPU_RESIDENT||r.state()==KAIModelResidencyState.GPU_RESIDENT)&&r.hasLocalEndpoint()&&"KAI_LOCAL_IPC_V2".equals(r.localEndpointProtocol()))return r;try{Thread.sleep(100);}catch(InterruptedException e){Thread.currentThread().interrupt();break;}}while(System.nanoTime()<deadline);throw new IllegalStateException("OCR owner did not become ready: "+key.id());
    }

    private static byte[] encode(KAIOcrResult r){
        try{ByteArrayOutputStream b=new ByteArrayOutputStream();DataOutputStream o=new DataOutputStream(b);o.writeInt(r.regions().size());for(KAIOcrRegion x:r.regions()){KAILocalPayloads.writePolygon(o,x.polygon());o.writeUTF(x.text());o.writeFloat(x.confidence());o.writeInt(x.orientationDegrees());float[] cc=x.characterConfidence();o.writeInt(cc.length);for(float f:cc)o.writeFloat(f);}o.writeUTF(r.backend());o.writeUTF(r.executionRoute());o.writeDouble(r.detectionMs());o.writeDouble(r.orientationMs());o.writeDouble(r.recognitionMs());o.writeDouble(r.totalMs());o.writeDouble(r.detectorPreprocessMs());o.writeDouble(r.detectorInferenceMs());o.writeDouble(r.detectorPostprocessMs());o.writeDouble(r.recognizerPreprocessMs());o.writeDouble(r.recognizerInferenceMs());o.writeDouble(r.recognizerDecodeMs());o.writeInt(r.modelLoads());o.writeLong(r.runtimeRun());o.flush();return b.toByteArray();}catch(IOException e){throw new IllegalStateException(e);}
    }
    private static KAIOcrResult decode(byte[] payload){
        try{DataInputStream in=new DataInputStream(new ByteArrayInputStream(payload));int n=in.readInt();ArrayList<KAIOcrRegion> regions=new ArrayList<>(n);for(int i=0;i<n;i++){Polygon p=KAILocalPayloads.readPolygon(in);String text=in.readUTF();float confidence=in.readFloat();int orientation=in.readInt();int c=in.readInt();float[] chars=new float[c];for(int j=0;j<c;j++)chars[j]=in.readFloat();regions.add(new KAIOcrRegion(p,text,confidence,orientation,chars));}return new KAIOcrResult(regions,in.readUTF(),in.readUTF(),in.readDouble(),in.readDouble(),in.readDouble(),in.readDouble(),in.readDouble(),in.readDouble(),in.readDouble(),in.readDouble(),in.readDouble(),in.readDouble(),in.readInt(),in.readLong());}catch(IOException e){throw new IllegalStateException("Cannot decode OCR result",e);}
    }

    private void evictOwnedRuntime(){if(server!=null)try{server.close();}catch(Exception ignored){}server=null;if(local!=null)try{local.close();}catch(Exception ignored){}local=null;}
    @Override public void close(){if(evictionRegistration!=null)try{evictionRegistration.close();}catch(Exception ignored){}evictionRegistration=null;evictOwnedRuntime();if(lease!=null&&lease.isOpen())lease.close();}
}
