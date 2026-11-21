package javatinylm.engine.weights;

import javatinylm.engine.safetensors.DType;
import javatinylm.engine.safetensors.Tensor;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.List;

/** A BF16 weight vector (a normalization gain) viewed in place; elements widen to FP32 on read. */
public final class WeightVector {
    private static final ValueLayout.OfShort BF16 =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private final String name;
    private final int length;
    private final MemorySegment data;

    /** Views a BF16 tensor whose shape must be exactly [length]. */
    public WeightVector(Tensor tensor, int length) {
        Shapes.require(tensor, DType.BF16, List.of((long) length));
        this.name = tensor.name();
        this.length = length;
        this.data = tensor.data();
    }

    public String name() {
        return name;
    }

    public int length() {
        return length;
    }

    /** Returns element {@code i} widened to FP32. */
    public float get(int i) {
        if (i < 0 || i >= length) {
            throw new IndexOutOfBoundsException(name + ": " + i);
        }
        return WeightMatrix.widen(data.get(BF16, (long) i * Short.BYTES));
    }
}
