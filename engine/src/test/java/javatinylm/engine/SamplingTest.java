package javatinylm.engine;

import javatinylm.engine.sampling.GreedySampler;
import javatinylm.engine.sampling.Sampler;
import javatinylm.engine.sampling.TemperatureSampler;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class SamplingTest {
    @Test
    void topKBreaksTiesByIdAndPreservesModelProbabilities() {
        var sample = new TemperatureSampler(1, 42, 2, 1).sample(new float[]{0, 0, 0, 0}, 5);
        var candidates = sample.candidates();
        assertEquals(List.of(0, 1, 2, 3), candidates.stream().map(Sampler.Candidate::tokenId).toList());
        assertTrue(candidates.stream().allMatch(c -> c.modelProbability() == 0.25));
        assertEquals(List.of(0.5, 0.5, 0.0, 0.0), candidates.stream().map(Sampler.Candidate::probability).toList());
        assertTrue(sample.tokenId() < 2);
    }

    @Test
    void topPUsesTheMassLeftAfterTopKAndIncludesTheCrossingToken() {
        float[] scores = {0, 0, 0, 0};
        var full = new TemperatureSampler(1, 2, 0, 0.6).sample(scores, 4);
        var filtered = new TemperatureSampler(1, 2, 2, 0.6).sample(scores, 4);
        assertEquals(1.0 / 3, full.candidates().get(2).probability());
        assertEquals(0, full.candidates().get(3).probability());
        assertEquals(0.5, filtered.candidates().get(1).probability());
        assertEquals(0, filtered.candidates().get(2).probability());
        var exact = new TemperatureSampler(1, 2, 0, 0.5).sample(scores, 4);
        assertEquals(filtered.candidates(), exact.candidates());
    }

    @Test
    void temperatureAffectsSamplingWithoutChangingRawScores() {
        float[] logits = {1000, 1002, 999};
        var sample = new TemperatureSampler(2, 42, 0, 1).sample(logits, 3);
        var best = sample.candidates().getFirst();
        assertEquals(1, best.tokenId());
        assertEquals(1 / (1 + Math.exp(-2) + Math.exp(-3)), best.modelProbability(), 1e-12);
        assertEquals(1 / (1 + Math.exp(-1) + Math.exp(-1.5)), best.probability(), 1e-12);
        assertEquals(1, new TemperatureSampler(3, 42, 1, 1).next(logits));
        assertEquals(1, new TemperatureSampler(3, 42, 0, 0.01).next(logits));
        var greedy = new GreedySampler().sample(logits, 3);
        assertEquals(1, greedy.tokenId());
        assertEquals(1, greedy.candidates().getFirst().probability());
        assertEquals(best.modelProbability(), greedy.candidates().getFirst().modelProbability());
    }

    @Test
    void inspectionDoesNotChangeTheRandomSequenceAndIncludesTheActualPick() {
        var plain = new TemperatureSampler(0.9, 31, 9, 0.95);
        var inspected = new TemperatureSampler(0.9, 31, 9, 0.95);
        var logits = new float[12];
        boolean outside = false;
        for (int i = 0; i < 40; i++) {
            int id = plain.next(logits);
            var sample = inspected.sample(logits, 5);
            assertEquals(id, sample.tokenId());
            assertTrue(sample.candidates().stream().anyMatch(c -> c.tokenId() == id && c.probability() > 0));
            assertEquals(id >= 5 ? 6 : 5, sample.candidates().size());
            outside |= id >= 5;
        }
        assertTrue(outside);
    }

    @Test
    void rejectsInvalidFilters() {
        assertThrows(IllegalArgumentException.class, () -> new TemperatureSampler(1, 0, -1, 1));
        for (double p : new double[]{0, -1, 1.01, Double.NaN}) {
            assertThrows(IllegalArgumentException.class, () -> new TemperatureSampler(1, 0, 1, p));
        }
    }
}
