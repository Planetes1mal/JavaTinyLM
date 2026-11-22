package javatinylm.engine.sampling;

import java.util.SplittableRandom;

/**
 * Samples from {@code softmax(logits / temperature)} with a seeded generator, so the same seed and
 * the same logits always give the same tokens.
 *
 * <p>The probabilities are formed in double precision: the raw maximum logit is subtracted first,
 * then the difference is divided by the temperature, so a tiny temperature sharpens to the argmax
 * instead of overflowing. The token is chosen by one uniform draw against the running cumulative
 * sum; this is sampling bookkeeping, not part of the FP32 forward pass.
 */
public final class TemperatureSampler implements Sampler {
    private final double temperature;
    private final long seed;
    private final SplittableRandom random;

    /** @throws IllegalArgumentException for a temperature that is not a positive finite number */
    public TemperatureSampler(double temperature, long seed) {
        if (Double.isNaN(temperature) || Double.isInfinite(temperature) || temperature <= 0) {
            throw new IllegalArgumentException("temperature must be a positive finite number, got " + temperature);
        }
        this.temperature = temperature;
        this.seed = seed;
        this.random = new SplittableRandom(seed);
    }

    @Override
    public int next(float[] logits) {
        if (logits.length == 0) {
            throw new IllegalArgumentException("logits must not be empty");
        }
        double max = Double.NEGATIVE_INFINITY;
        for (float logit : logits) {
            max = Math.max(max, logit);
        }
        double[] weights = new double[logits.length];
        double total = 0;
        for (int i = 0; i < logits.length; i++) {
            weights[i] = Math.exp((logits[i] - max) / temperature);
            total += weights[i];
        }
        double target = random.nextDouble() * total;
        double cumulative = 0;
        for (int i = 0; i < weights.length; i++) {
            cumulative += weights[i];
            if (target < cumulative) {
                return i;
            }
        }
        return weights.length - 1;
    }

    @Override
    public String describe() {
        return "temperature=" + temperature + " seed=" + seed;
    }
}
