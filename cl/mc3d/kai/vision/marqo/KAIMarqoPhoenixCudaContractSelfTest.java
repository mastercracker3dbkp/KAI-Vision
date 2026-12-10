package cl.mc3d.kai.vision.marqo;

/** Run only with QA-owned Phoenix stub classes to exercise reflective binding. */
public final class KAIMarqoPhoenixCudaContractSelfTest {
 private KAIMarqoPhoenixCudaContractSelfTest(){}
 private static void eq(float a,float b){if(Math.abs(a-b)>1e-6)throw new AssertionError(a+" != "+b);}
 public static void main(String[]args)throws Exception {
   try(KAIMarqoPhoenixCudaDense cuda=KAIMarqoPhoenixCudaDense.open()) {
     // W[2,3] stored output-major; GEMM1 transB, bias and output stride.
     float[] w={1,2,3,-1,4,-2},bias={0.5f,-2};
     float[][] r=cuda.linear("mini",new float[][]{{2,3,4}},w,bias,3,2);
     if(r==null||r.length!=1||r[0].length!=2)throw new AssertionError("CUDA result shape");
     eq(r[0][0],20.5f); eq(r[0][1],0f);
     if(!cuda.usedAccelerator())throw new AssertionError("real binding not called");
     // Batch dense remains on CPU, deliberately: Phoenix exposes GEMM1 only.
     if(cuda.linear("mini",new float[][]{{1,2,3},{4,5,6}},w,bias,3,2)!=null)
       throw new AssertionError("unavailable batched GEMM must fallback");
   }
   System.out.println("[KAI-MARQO-PHOENIX-CONTRACT] PASS PhoenixCudaFaceOps.gemm1 reflection=true " +
       "matrixVector=true wTranspose=true bias=true batchCpu=true runtimeStubOnly=true");
 }
}
