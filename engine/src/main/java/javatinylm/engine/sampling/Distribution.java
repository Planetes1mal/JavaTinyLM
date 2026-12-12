package javatinylm.engine.sampling;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

final class Distribution {
    private Distribution() { }

    private static int[] highest(float[] logits, int count) {
        Comparator<Integer> weakestFirst = Comparator.<Integer>comparingDouble(i -> logits[i])
                .thenComparing(Comparator.reverseOrder());
        var best = new PriorityQueue<>(count, weakestFirst);
        for (int id = 0; id < logits.length; id++) {
            if (best.size() < count) {
                best.add(id);
            } else if (logits[id] > logits[best.element()]) {
                best.remove();
                best.add(id);
            }
        }
        int[] ids = new int[count];
        for (int i = count - 1; i >= 0; i--) ids[i] = best.remove();
        return ids;
    }

    static double filter(float[] logits, double[] weights, int topK, double topP) {
        int count = topK == 0 ? logits.length : Math.min(topK, logits.length);
        double[] ranked;
        if (count == logits.length) {
            ranked = weights.clone();
            Arrays.sort(ranked);
        } else {
            int[] ids = highest(logits, count);
            ranked = new double[count];
            for (int i = 0; i < count; i++) ranked[count - i - 1] = weights[ids[i]];
        }
        double mass = 0;
        for (int i = count - 1; i >= 0; i--) mass += ranked[i];
        double threshold = topP * mass;
        double kept = 0;
        int start = count;
        do {
            kept += ranked[--start];
        } while (start > 0 && (topP == 1 || kept < threshold));
        double cutoff = ranked[start];
        int ties = 0;
        for (int i = start; i < count && ranked[i] == cutoff; i++) ties++;
        for (int i = 0; i < weights.length; i++) {
            if (weights[i] == cutoff && ties > 0) ties--;
            else if (weights[i] <= cutoff) weights[i] = 0;
        }
        return kept;
    }

    static Sampler.Sample result(float[] logits, int selected, double[] weights, double total, int count) {
        if (count < 0) throw new IllegalArgumentException("candidateCount must be non-negative");
        if (count == 0) return new Sampler.Sample(selected, List.of());
        int[] ids = highest(logits, Math.min(count, logits.length));
        double max = logits[ids[0]];
        double sum = 0;
        for (float logit : logits) sum += Math.exp(logit - max);
        var candidates = new ArrayList<Sampler.Candidate>();
        if (Arrays.stream(ids).noneMatch(id -> id == selected)) {
            ids = Arrays.copyOf(ids, ids.length + 1);
            ids[ids.length - 1] = selected;
        }
        for (int id : ids) {
            double probability = weights == null ? (id == selected ? 1 : 0) : weights[id] / total;
            candidates.add(new Sampler.Candidate(id, Math.exp(logits[id] - max) / sum, probability));
        }
        return new Sampler.Sample(selected, List.copyOf(candidates));
    }
}
