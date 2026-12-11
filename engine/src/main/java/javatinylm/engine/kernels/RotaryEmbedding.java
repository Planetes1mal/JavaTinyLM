package javatinylm.engine.kernels;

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

    private static float angle(double base, int headDim, int position, int i) {
        double exponent = (2.0 * i) / headDim;
        float inverseFrequency = 1f / (float) Math.pow(base, exponent);
        return (float) position * inverseFrequency;
    }

    public int positions() {
        return cos.length;
    }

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
