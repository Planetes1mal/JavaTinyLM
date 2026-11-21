package javatinylm.engine.sampling;

/** Chooses the next token from a vector of logits. */
public interface Sampler {
    /** Returns the chosen token ID, {@code 0 <= id < logits.length}. */
    int next(float[] logits);

    /** A short label for logs, such as {@code greedy} or {@code temperature=0.8 seed=1}. */
    String describe();
}
