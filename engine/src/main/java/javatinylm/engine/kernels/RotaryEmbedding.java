package javatinylm.engine.kernels;

/**
 * Rotary position embedding (Su et al., 2021, RoFormer sections 3.2 and 3.4.2).
 *
 * <p>A head vector of dimension {@code d} is treated as {@code d/2} two-dimensional pairs. Pair
 * {@code i} at position {@code m} is rotated by the angle {@code m · θ_i} with
 * {@code θ_i = base^(−2i/d)}: the low pairs turn fast and the high pairs slowly, so the dot product
 * of a rotated query and a rotated key depends only on their distance. The cos and sin of every
 * angle are tabulated once per position at construction.
 *
 * <p>Coordinate {@code i} pairs with coordinate {@code i + d/2}, and the inverse frequency and the
 * angle are FP32 values; both choices were settled by comparing the alternatives with the
 * reference tensors.
 */
public final class RotaryEmbedding {
    private final int half;
    private final float[][] cos;
    private final float[][] sin;

    public RotaryEmbedding(int headDim, double base, int positions) {
        if (headDim <= 0 || headDim % 2 != 0) {
            throw new IllegalArgumentException("head_dim must be positive and even, got " + headDim);
        }
        if (positions < 0) {
            throw new IllegalArgumentException("positions must not be negative, got " + positions);
        }
        this.half = headDim / 2;
        this.cos = new float[positions][half];
        this.sin = new float[positions][half];
        for (int position = 0; position < positions; position++) {
            for (int i = 0; i < half; i++) {
                float angle = angle(base, headDim, position, i);
                cos[position][i] = (float) Math.cos(angle);
                sin[position][i] = (float) Math.sin(angle);
            }
        }
    }

    /** The angle {@code position · θ_i}: the inverse frequency and the product are FP32 values. */
    private static float angle(double base, int headDim, int position, int i) {
        double exponent = (2.0 * i) / headDim;
        float inverseFrequency = 1f / (float) Math.pow(base, exponent);
        return (float) position * inverseFrequency;
    }

    public int positions() {
        return cos.length;
    }

    /**
     * Rotates the head vector stored at {@code x[offset .. offset + head_dim)} in place for the
     * given position (RoFormer equation 34): for each pair {@code (a, b)} with angle {@code φ},
     * {@code a' = a·cos φ − b·sin φ} and {@code b' = a·sin φ + b·cos φ}.
     */
    public void rotate(float[] x, int offset, int position) {
        float[] c = cos[position];
        float[] s = sin[position];
        for (int i = 0; i < half; i++) {
            int first = offset + i;
            int second = offset + i + half;
            float a = x[first];
            float b = x[second];
            x[first] = a * c[i] - b * s[i];
            x[second] = a * s[i] + b * c[i];
        }
    }
}
