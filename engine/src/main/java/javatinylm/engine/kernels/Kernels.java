package javatinylm.engine.kernels;

import javatinylm.engine.concurrent.WorkerPool;
import javatinylm.engine.weights.WeightMatrix;
import javatinylm.engine.weights.WeightVector;

/**
 * The scalar FP32 kernels of the forward pass, written as plain loops.
 *
 * <p>Every kernel computes and accumulates in FP32 in a fixed element order. Transcendental
 * functions ({@code exp}, {@code sqrt}) are evaluated by {@link Math} in double and rounded to
 * FP32 once, because the JDK offers no single-precision versions.
 */
public final class Kernels {
    private Kernels() { }

    /**
     * Matrix-vector product {@code y = W x} (PyTorch Linear without bias).
     *
     * <p>The output rows are cut into at most {@code pool.threads()} contiguous chunks, one task
     * per chunk. A row is always accumulated by one thread, in column order (see
     * {@link WeightMatrix#dot}), so the thread count changes only the chunk boundaries and never
     * the arithmetic.
     */
    public static void matvec(WeightMatrix w, float[] x, float[] y, WorkerPool pool) {
        int rows = w.rows();
        if (y.length != rows) {
            throw new IllegalArgumentException(w.name() + ": expected output of length " + rows + ", got " + y.length);
        }
        int chunks = Math.min(pool.threads(), rows);
        pool.run(chunks, chunk -> {
            int start = (int) ((long) rows * chunk / chunks);
            int end = (int) ((long) rows * (chunk + 1) / chunks);
            for (int row = start; row < end; row++) {
                y[row] = w.dot(row, x);
            }
        });
    }

    /**
     * RMSNorm (Zhang and Sennrich, 2019, equation 4): {@code y_i = x_i / sqrt(mean(x²) + ε) · g_i}
     * over {@code length} elements starting at {@code offset} in {@code x}, written to the same
     * positions of {@code y}. {@code x} and {@code y} may be the same array.
     */
    public static void rmsNorm(float[] x, int offset, int length, WeightVector gain, float epsilon, float[] y) {
        if (gain.length() != length) {
            throw new IllegalArgumentException(gain.name() + ": expected length " + length + ", got " + gain.length());
        }
        float sumOfSquares = 0f;
        for (int i = 0; i < length; i++) {
            float value = x[offset + i];
            sumOfSquares += value * value;
        }
        float meanOfSquares = sumOfSquares / length;
        float scale = 1f / (float) Math.sqrt(meanOfSquares + epsilon);
        for (int i = 0; i < length; i++) {
            y[offset + i] = x[offset + i] * scale * gain.get(i);
        }
    }

    /** RMSNorm over a whole vector. */
    public static void rmsNorm(float[] x, WeightVector gain, float epsilon, float[] y) {
        rmsNorm(x, 0, x.length, gain, epsilon, y);
    }

    /**
     * SiLU, Shazeer (2020) section 2 with β = 1: {@code x · σ(x) = x / (1 + e^(−x))}. The
     * exponential is rounded to FP32 first; the addition and division are FP32 operations.
     */
    public static float silu(float x) {
        float exp = (float) Math.exp(-x);
        return x / (1f + exp);
    }

    /**
     * Softmax in place over the first {@code length} entries (Vaswani et al., 2017, section 3.2.1).
     * The row maximum is subtracted first; softmax is invariant to that shift, and it keeps every
     * exponent at or below zero so nothing overflows.
     */
    public static void softmaxInPlace(float[] scores, int length) {
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < length; i++) {
            max = Math.max(max, scores[i]);
        }
        float sum = 0f;
        for (int i = 0; i < length; i++) {
            scores[i] = (float) Math.exp(scores[i] - max);
            sum += scores[i];
        }
        for (int i = 0; i < length; i++) {
            scores[i] /= sum;
        }
    }

    /** Dot product of two FP32 slices of equal length, accumulated in index order. */
    public static float dot(float[] a, int aOffset, float[] b, int bOffset, int length) {
        float sum = 0f;
        for (int i = 0; i < length; i++) {
            sum += a[aOffset + i] * b[bOffset + i];
        }
        return sum;
    }
}
