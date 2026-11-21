package javatinylm.engine.sampling;

/** Picks the largest logit; among equal maxima the smallest token ID wins. */
public final class GreedySampler implements Sampler {
    @Override
    public int next(float[] logits) {
        if (logits.length == 0) {
            throw new IllegalArgumentException("logits must not be empty");
        }
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return best;
    }

    @Override
    public String describe() {
        return "greedy";
    }
}
