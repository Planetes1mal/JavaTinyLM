package javatinylm.engine.weights;

import javatinylm.engine.safetensors.DType;
import javatinylm.engine.safetensors.Tensor;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.List;

public final class WeightMatrix {
    private static final ValueLayout.OfShort BF16 =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private final String name;
    private final int rows;
    private final int cols;
    private final MemorySegment data;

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

    public float get(int row, int col) {
        if (row < 0 || row >= rows || col < 0 || col >= cols) {
            throw new IndexOutOfBoundsException(name + ": (" + row + ", " + col + ")");
        }
        return widen(data.get(BF16, ((long) row * cols + col) * Short.BYTES));
    }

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

    static float widen(short bits) {
        return Float.intBitsToFloat((bits & 0xFFFF) << 16);
    }
}
