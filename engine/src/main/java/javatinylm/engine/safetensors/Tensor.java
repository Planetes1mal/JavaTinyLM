package javatinylm.engine.safetensors;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Objects;

/** A read-only row-major tensor view, valid while its owning SafetensorsFile is open. */
public record Tensor(String name, DType dtype, List<Long> shape, MemorySegment data) {
    private static final ValueLayout.OfShort BF16_LAYOUT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfFloat F32_LAYOUT =
            ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfLong I64_LAYOUT =
            ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    /** Copies the shape and validates its byte size against a read-only view of the data. */
    public Tensor {
        Objects.requireNonNull(name);
        Objects.requireNonNull(dtype);
        shape = List.copyOf(shape);
        data = data.asReadOnly();
        long expected = dtype.byteSize(count(shape));
        if (expected != data.byteSize()) {
            throw new IllegalArgumentException("Shape requires " + expected + " bytes, got " + data.byteSize());
        }
    }

    /** Returns the exact element count; a scalar has one element and an empty dimension yields zero. */
    public long elementCount() {
        return count(shape);
    }

    /** Widens one BF16 element exactly to float32, preserving signed zero and special values. */
    public float bf16AsFloat(long i) {
        require(DType.BF16);
        long offset = offset(i, Short.BYTES);
        int bits = data.get(BF16_LAYOUT, offset) & 0xFFFF;
        return Float.intBitsToFloat(bits << 16);
    }

    /** Reads one little-endian F32 element. */
    public float f32(long i) {
        require(DType.F32);
        return data.get(F32_LAYOUT, offset(i, Float.BYTES));
    }

    /** Reads one little-endian I64 element without rounding. */
    public long i64(long i) {
        require(DType.I64);
        return data.get(I64_LAYOUT, offset(i, Long.BYTES));
    }

    /** Expands BF16 or F32 into a float array; intended only for tests and small tensors. */
    public float[] toFloatArray() {
        if (dtype != DType.BF16 && dtype != DType.F32) {
            throw unsupported();
        }
        int length = Math.toIntExact(elementCount());
        float[] result = new float[length];
        for (int i = 0; i < length; i++) {
            result[i] = dtype == DType.BF16 ? bf16AsFloat(i) : f32(i);
        }
        return result;
    }

    private long offset(long index, int bytes) {
        if (index < 0 || index >= data.byteSize() / bytes) {
            throw new IndexOutOfBoundsException("Tensor '" + name + "': index " + index);
        }
        return Math.multiplyExact(index, bytes);
    }

    private void require(DType expected) {
        if (dtype != expected) {
            throw unsupported();
        }
    }

    private UnsupportedOperationException unsupported() {
        return new UnsupportedOperationException("Tensor '" + name + "': unsupported dtype " + dtype + " for this read");
    }

    private static long count(List<Long> shape) {
        boolean empty = false;
        for (long dimension : shape) {
            if (dimension < 0) {
                throw new IllegalArgumentException("Negative shape dimension " + dimension);
            }
            empty |= dimension == 0;
        }
        if (empty) {
            return 0;
        }
        long elements = 1;
        for (long dimension : shape) {
            elements = Math.multiplyExact(elements, dimension);
        }
        return elements;
    }
}
