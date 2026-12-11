package javatinylm.engine.weights;

import javatinylm.engine.safetensors.DType;
import javatinylm.engine.safetensors.Tensor;

import java.util.List;

final class Shapes {
    private Shapes() { }

    static void require(Tensor tensor, DType dtype, List<Long> shape) {
        if (tensor.dtype() != dtype) {
            throw new IllegalArgumentException(
                    tensor.name() + ": expected dtype " + dtype + ", got " + tensor.dtype());
        }
        if (!tensor.shape().equals(shape)) {
            throw new IllegalArgumentException(
                    tensor.name() + ": expected shape " + shape + ", got " + tensor.shape());
        }
    }
}
