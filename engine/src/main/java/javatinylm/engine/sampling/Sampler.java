package javatinylm.engine.sampling;

public interface Sampler {
    int next(float[] logits);

    String describe();
}
