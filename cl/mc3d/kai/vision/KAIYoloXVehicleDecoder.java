package cl.mc3d.kai.vision;

import java.util.*;

/**
 * Exact YOLOX raw-output grid/stride decode followed by the common KAI vehicle NMS decoder.
 * Standard YOLOX ONNX exports expose [1, anchors, 5+classes] where xy/wh are still in
 * grid space and need demo_postprocess(): (xy+grid)*stride and exp(wh)*stride.
 */
public final class KAIYoloXVehicleDecoder {
    private KAIYoloXVehicleDecoder() { }

    public static List<KAIVehicleDetection> decode(Map<String,KAIYoloOnnxModel.Tensor> outputs,
                                                    KAIYoloVehicleDecoder.Geometry geometry,
                                                    KAIYoloVehicleDecoder.Config config) {
        Objects.requireNonNull(outputs); Objects.requireNonNull(geometry); Objects.requireNonNull(config);
        KAIYoloOnnxModel.Tensor raw = select(outputs);
        int[] shape = raw.shape();
        Matrix m = matrix(shape, raw.data());
        int rows=m.rows(), features=m.features();
        if(features < 6) throw new IllegalArgumentException("YOLOX features < 6: "+Arrays.toString(shape));

        int[] strides = inferStrides(rows, geometry.inputWidth(), geometry.inputHeight());
        float[] decoded = new float[rows*features];
        int row=0;
        for(int stride: strides){
            int gh=geometry.inputHeight()/stride, gw=geometry.inputWidth()/stride;
            for(int gy=0;gy<gh;gy++) for(int gx=0;gx<gw;gx++){
                if(row>=rows) throw new IllegalArgumentException("YOLOX row underflow/shape mismatch rows="+rows);
                int base=row*features;
                decoded[base]=(m.get(row,0)+gx)*stride;
                decoded[base+1]=(m.get(row,1)+gy)*stride;
                decoded[base+2]=(float)Math.exp(clampExp(m.get(row,2)))*stride;
                decoded[base+3]=(float)Math.exp(clampExp(m.get(row,3)))*stride;
                for(int f=4;f<features;f++) decoded[base+f]=m.get(row,f);
                row++;
            }
        }
        if(row!=rows) throw new IllegalArgumentException("YOLOX row count mismatch decoded="+row+" tensorRows="+rows);
        Map<String,KAIYoloOnnxModel.Tensor> transformed=Map.of("yolox.decoded",
                new KAIYoloOnnxModel.Tensor(new int[]{1,rows,features},decoded));
        return KAIYoloVehicleDecoder.decode(transformed, geometry, forceObjectness(config));
    }

    private static KAIYoloVehicleDecoder.Config forceObjectness(KAIYoloVehicleDecoder.Config c){
        return new KAIYoloVehicleDecoder.Config(c.confidenceThreshold(),c.nmsIouThreshold(),c.vehicleClassIds(),Boolean.TRUE);
    }

    private static int[] inferStrides(int rows,int w,int h){
        int[] standard={8,16,32}; if(count(standard,w,h)==rows)return standard;
        int[] p6={8,16,32,64}; if(count(p6,w,h)==rows)return p6;
        throw new IllegalArgumentException("Unsupported YOLOX anchors="+rows+" for input="+w+"x"+h+" expected="+count(standard,w,h)+" (P5) or "+count(p6,w,h)+" (P6)");
    }
    private static int count(int[] strides,int w,int h){int n=0;for(int s:strides)n+=(w/s)*(h/s);return n;}
    private static double clampExp(float v){return Math.max(-20.0,Math.min(20.0,v));}

    private record Matrix(int rows,int features,float[] data,boolean transposed){
        float get(int r,int f){return transposed?data[f*rows+r]:data[r*features+f];}
    }
    private static Matrix matrix(int[] s,float[] d){
        if(s.length==3&&s[0]==1){int a=s[1],b=s[2];if(a<=256&&b>a)return new Matrix(b,a,d,true);return new Matrix(a,b,d,false);}
        if(s.length==2){int a=s[0],b=s[1];if(a<=256&&b>a)return new Matrix(b,a,d,true);return new Matrix(a,b,d,false);}
        throw new IllegalArgumentException("Unsupported YOLOX output shape="+Arrays.toString(s));
    }
    private static KAIYoloOnnxModel.Tensor select(Map<String,KAIYoloOnnxModel.Tensor> outputs){
        KAIYoloOnnxModel.Tensor best=null; long bestRows=-1;
        for(var e:outputs.entrySet()){
            int[]s=e.getValue().shape(); if(s.length!=2&&s.length!=3)continue;
            int a=s[s.length-2],b=s[s.length-1],features=Math.min(a,b),rows=Math.max(a,b);
            if(features<6||features>256||rows<100)continue;
            if(rows>bestRows){best=e.getValue();bestRows=rows;}
        }
        if(best==null)throw new IllegalArgumentException("No YOLOX detection output found: "+outputs.keySet());
        return best;
    }
}
