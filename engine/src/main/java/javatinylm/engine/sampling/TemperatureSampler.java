package javatinylm.engine.sampling;

import java.util.SplittableRandom;

public final class TemperatureSampler implements Sampler {
    private final double temperature;
    private final long seed;
    private final SplittableRandom random;
    private final int topK;
    private final double topP;

    public TemperatureSampler(double temperature, long seed) {
        this(temperature, seed, 0, 1);
    }

    public TemperatureSampler(double temperature, long seed, int topK, double topP) {
        if (Double.isNaN(temperature) || Double.isInfinite(temperature) || temperature <= 0) {
            throw new IllegalArgumentException("temperature must be a positive finite number, got " + temperature);
        }
        if (topK < 0) throw new IllegalArgumentException("top_k must be non-negative");
        if (!(topP > 0 && topP <= 1)) throw new IllegalArgumentException("top_p must be in (0, 1]");
        this.temperature = temperature;
        this.seed = seed;
        this.topK = topK;
        this.topP = topP;
        this.random = new SplittableRandom(seed);
    }

    @Override
    public Sample sample(float[] logits, int candidateCount) {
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
        if (topP < 1 || topK > 0 && topK < logits.length) {
            total = Distribution.filter(logits, weights, topK, topP);
        }
        double target = random.nextDouble() * total;
        double cumulative = 0;
        int selected = 0;
        for (int i = 0; i < weights.length; i++) {
            if (weights[i] == 0) continue;
            selected = i;
            cumulative += weights[i];
            if (target < cumulative) break;
        }
        return Distribution.result(logits, selected, weights, total, candidateCount);
    }

    @Override
    public String describe() {
        return "temperature=" + temperature + " seed=" + seed + " top_k=" + topK + " top_p=" + topP;
    }
}
