package cl.mc3d.kai.face;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/** Minimal inference contract used by the SCRFD detector. */
public interface KAIScrfdInferenceModel {
    record Tensor(int[] shape, float[] data) {
        public Tensor {
            if (shape == null || data == null) throw new IllegalArgumentException("shape/data required");
            shape = shape.clone();
            data = data.clone();
            long n = 1;
            for (int d : shape) {
                if (d <= 0) throw new IllegalArgumentException("invalid tensor shape");
                n = Math.multiplyExact(n, d);
            }
            if (n != data.length) throw new IllegalArgumentException("shape/data length mismatch");
        }
        @Override public int[] shape() { return shape.clone(); }
        @Override public float[] data() { return data.clone(); }
        float[] dataInternal() { return data; }
    }

    record Run(Map<String, Tensor> outputs, double inferenceMs, String backend) {
        public Run {
            if (outputs == null || outputs.isEmpty()) throw new IllegalArgumentException("outputs required");
            outputs = Collections.unmodifiableMap(new LinkedHashMap<>(outputs));
            if (inferenceMs < 0.0) throw new IllegalArgumentException("negative inference time");
            backend = backend == null || backend.isBlank() ? "UNKNOWN" : backend;
        }
    }

    Run run(float[] nchwRgbNormalized, int width, int height);
    String backendId();
}
