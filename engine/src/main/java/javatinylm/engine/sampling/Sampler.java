package javatinylm.engine.sampling;

import java.util.List;

public interface Sampler {
    record Candidate(int tokenId, double modelProbability, double probability) { }
    record Sample(int tokenId, List<Candidate> candidates) { }

    Sample sample(float[] logits, int candidateCount);

    default int next(float[] logits) {
        return sample(logits, 0).tokenId();
    }

    String describe();
}
