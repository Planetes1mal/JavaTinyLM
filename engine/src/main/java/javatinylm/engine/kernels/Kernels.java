package javatinylm.engine.kernels;

import javatinylm.engine.concurrent.WorkerPool;
import javatinylm.engine.weights.WeightMatrix;
import javatinylm.engine.weights.WeightVector;

public final class Kernels {
    private Kernels() { }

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

    public static void rmsNorm(float[] x, WeightVector gain, float epsilon, float[] y) {
        rmsNorm(x, 0, x.length, gain, epsilon, y);
    }

    public static float silu(float x) {
        float exp = (float) Math.exp(-x);
        return x / (1f + exp);
    }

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

    public static float dot(float[] a, int aOffset, float[] b, int bOffset, int length) {
        float sum = 0f;
        for (int i = 0; i < length; i++) {
            sum += a[aOffset + i] * b[bOffset + i];
        }
        return sum;
    }
}
