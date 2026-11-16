package javatinylm.engine.tokenizer;

import javatinylm.engine.json.JsonArray;
import javatinylm.engine.json.JsonObject;
import javatinylm.engine.json.JsonString;

import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;

final class BpeModel {
    private record Merge(int rank, int token) { }
    private record Pair(int rank, int left, int right, int leftToken, int rightToken, int mergedToken) { }
    private final Map<String, Integer> vocab;
    private final Map<Long, Merge> merges;

    BpeModel(JsonObject model, Map<String, Integer> vocab) {
        this.vocab = vocab;
        var pairs = new HashMap<Long, Merge>();
        int rank = 0;
        for (var value : model.getArray("merges").values()) {
            String left, right;
            if (value instanceof JsonString text) {
                // A merge spelled as one string, "left right": the ByteLevel alphabet never contains a raw space.
                int space = text.value().indexOf(' ');
                if (space <= 0 || space == text.value().length() - 1) throw new IllegalArgumentException("Invalid BPE merge");
                left = text.value().substring(0, space);
                right = text.value().substring(space + 1);
            } else if (value instanceof JsonArray pair && pair.values().size() == 2
                    && pair.values().get(0) instanceof JsonString l && pair.values().get(1) instanceof JsonString r) {
                // Qwen3 writes ["left", "right"].
                left = l.value();
                right = r.value();
            } else {
                throw new IllegalArgumentException("BPE merges must be \"left right\" strings or [left, right] pairs");
            }
            Integer l = vocab.get(left), r = vocab.get(right), joined = vocab.get(left + right);
            if (l == null || r == null || joined == null) throw new IllegalArgumentException("BPE merge references missing vocabulary entries");
            if (pairs.put(key(l, r), new Merge(rank++, joined)) != null) throw new IllegalArgumentException("Duplicate BPE merge");
        }
        // Keep HashMap's collision handling: packed pair keys have many identical Long hashes.
        merges = Collections.unmodifiableMap(pairs);
    }

    int[] encode(String piece) {
        return encode(piece, Set.of());
    }

    int[] encode(String piece, Set<Integer> excluded) {
        int[] ids = new int[piece.length()];
        int length = 0;
        for (int i = 0; i < piece.length(); i++) {
            Integer id = vocab.get(String.valueOf(piece.charAt(i)));
            if (id != null && excluded.contains(id)) {
                throw new IllegalArgumentException("Ordinary text requires a special byte token: " + id);
            }
            // With no unk_token or byte fallback, the checkpoint drops absent initial symbols.
            if (id != null) ids[length++] = id;
        }
        if (length < 2) return Arrays.copyOf(ids, length);
        int[] previous = new int[length], next = new int[length];
        var queue = new PriorityQueue<Pair>(Comparator.comparingInt(Pair::rank).thenComparingInt(Pair::left));
        for (int i = 0; i < length; i++) {
            previous[i] = i - 1;
            next[i] = i + 1 < length ? i + 1 : -1;
            if (i > 0) offer(queue, ids, i - 1, i, excluded);
        }
        int remaining = length;
        while (!queue.isEmpty()) {
            Pair pair = queue.remove();
            int left = pair.left(), right = pair.right();
            if (next[left] != right || ids[left] != pair.leftToken() || ids[right] != pair.rightToken()) continue;
            ids[left] = pair.mergedToken();
            ids[right] = -1;
            next[left] = next[right];
            if (next[left] >= 0) previous[next[left]] = left;
            remaining--;
            if (previous[left] >= 0) offer(queue, ids, previous[left], left, excluded);
            if (next[left] >= 0) offer(queue, ids, left, next[left], excluded);
        }
        int[] result = new int[remaining];
        for (int i = 0, at = 0; i >= 0; i = next[i]) result[at++] = ids[i];
        return result;
    }

    private void offer(PriorityQueue<Pair> queue, int[] ids, int left, int right, Set<Integer> excluded) {
        Merge merge = merges.get(key(ids[left], ids[right]));
        if (merge != null && !excluded.contains(merge.token())) {
            queue.add(new Pair(merge.rank(), left, right, ids[left], ids[right], merge.token()));
        }
    }

    private static long key(int left, int right) {
        return ((long) left << 32) | (right & 0xFFFFFFFFL);
    }
}
