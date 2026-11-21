package javatinylm.engine.weights;

import javatinylm.engine.safetensors.DType;
import javatinylm.engine.safetensors.Tensor;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.List;

/**
 * A BF16 weight matrix of shape [rows, cols], viewed in place in the mapped checkpoint.
 *
 * <p>The matrix follows the PyTorch Linear convention: row {@code r} holds the weights of output
 * {@code r}, so {@code y = W x} computes each output as the dot product of one contiguous row with
 * the input. Elements are widened from BF16 to FP32 on every read; the widening is exact because
 * BF16 is the top 16 bits of an FP32 value. Nothing is copied out of the mapping.
 */
public final class WeightMatrix {
    private static final ValueLayout.OfShort BF16 =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private final String name;
    private final int rows;
    private final int cols;
    private final MemorySegment data;

    /** Views a BF16 tensor whose shape must be exactly [rows, cols]. */
    public WeightMatrix(Tensor tensor, int rows, int cols) {
        Shapes.require(tensor, DType.BF16, List.of((long) rows, (long) cols));
        this.name = tensor.name();
        this.rows = rows;
        this.cols = cols;
        this.data = tensor.data();
    }

    public String name() {
        return name;
    }

    public int rows() {
        return rows;
    }

    public int cols() {
        return cols;
    }

    /** Returns element (row, col) widened to FP32. */
    public float get(int row, int col) {
        if (row < 0 || row >= rows || col < 0 || col >= cols) {
            throw new IndexOutOfBoundsException(name + ": (" + row + ", " + col + ")");
        }
        return widen(data.get(BF16, ((long) row * cols + col) * Short.BYTES));
    }

    /**
     * Returns the dot product of row {@code row} with {@code x}, accumulated in FP32 strictly in
     * column order 0, 1, ..., cols-1. The fixed order is what makes results independent of how
     * rows are later divided among threads.
     */
    public float dot(int row, float[] x) {
        if (row < 0 || row >= rows) {
            throw new IndexOutOfBoundsException(name + ": row " + row);
        }
        if (x.length != cols) {
            throw new IllegalArgumentException(name + ": expected input of length " + cols + ", got " + x.length);
        }
        long offset = (long) row * cols * Short.BYTES;
        float sum = 0f;
        for (int col = 0; col < cols; col++) {
            sum += widen(data.get(BF16, offset)) * x[col];
            offset += Short.BYTES;
        }
        return sum;
    }

    /** Widens one BF16 bit pattern to FP32 by placing it in the high half of the float. */
    static float widen(short bits) {
        return Float.intBitsToFloat((bits & 0xFFFF) << 16);
    }
}
