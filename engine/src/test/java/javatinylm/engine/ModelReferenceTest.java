package javatinylm.engine;

import javatinylm.engine.concurrent.WorkerPool;
import javatinylm.engine.forward.InferenceSession;
import javatinylm.engine.forward.Transformer;
import javatinylm.engine.json.JsonObject;
import javatinylm.engine.sampling.GreedySampler;
import javatinylm.engine.tokenizer.ChatTemplate;
import javatinylm.engine.tokenizer.Tokenizer;
import javatinylm.engine.weights.ModelWeights;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class ModelReferenceTest {
    private static final double TOLERANCE = 1e-4;
    private static JsonObject reference;
    private static Tokenizer tokenizer;
    private static ChatTemplate template;
    private static ModelWeights weights;
    private static WorkerPool pool;
    private static Transformer transformer;

    @BeforeAll
    static void load() throws IOException {
        assumeTrue(Files.exists(Reference.MODEL.resolve("model.safetensors")),
                "models/Qwen3-0.6B/model.safetensors is missing; run scripts/download-models.sh");
        reference = Reference.load();
        tokenizer = Tokenizer.load(Reference.MODEL.resolve("tokenizer.json"));
        template = ChatTemplate.load(Reference.MODEL);
        weights = ModelWeights.load(Reference.MODEL);
        pool = new WorkerPool(4);
        transformer = new Transformer(weights, pool, 256);
    }

    @AfterAll
    static void close() {
        if (pool != null) pool.close();
        if (weights != null) weights.close();
    }

    @Test
    void forwardPassMatchesHuggingFace() {
        JsonObject forward = reference.getObject("forward");
        int[] ids = Reference.ints(forward.getArray("ids"));
        assertArrayEquals(ids, tokenizer.encode(forward.getString("text")));
        Map<String, float[][]> observed = new HashMap<>();
        transformer.forward(ids, (name, values) -> observed.put(name,
                Arrays.stream(values).map(float[]::clone).toArray(float[][]::new)));

        System.out.printf("%-11s %14s %14s %14s%n", "stage", "max abs error", "largest value", "relative");
        for (JsonObject stage : Reference.objects(forward.getArray("stages"))) {
            String name = stage.getString("name");
            int stride = stage.getInt("stride");
            float[][] actual = observed.get(name);
            double[] norms = Reference.doubles(stage.getArray("norms"));
            double error = 0;
            double largest = 0;
            for (int position = 0; position < ids.length; position++) {
                double[] expected = Reference.doubles(stage.getArray("values").values().get(position).asArray());
                for (int i = 0; i < expected.length; i++) {
                    error = Math.max(error, Math.abs(actual[position][i * stride] - expected[i]));
                    largest = Math.max(largest, Math.abs(expected[i]));
                }
                double norm = 0;
                for (float value : actual[position]) norm += (double) value * value;
                assertEquals(norms[position], Math.sqrt(norm), TOLERANCE * norms[position], name + " norm at " + position);
            }
            double relative = error / Math.max(1, largest);
            System.out.printf("%-11s %14.3e %14.4g %14.3e%n", name, error, largest, relative);
            assertTrue(relative <= TOLERANCE, name + ": error " + error + " for values up to " + largest);
        }

        float[][] logits = observed.get("logits");
        int[] argmax = new int[ids.length];
        GreedySampler greedy = new GreedySampler();
        for (int position = 0; position < ids.length; position++) argmax[position] = greedy.next(logits[position]);
        assertArrayEquals(Reference.ints(forward.getArray("argmax")), argmax);
        int[] topIds = Reference.ints(forward.getArray("top_ids"));
        double[] topValues = Reference.doubles(forward.getArray("top_values"));
        float[] last = logits[ids.length - 1];
        for (int i = 0; i < topIds.length; i++) {
            assertEquals(topValues[i], last[topIds[i]], TOLERANCE * Math.max(1, Math.abs(topValues[i])), "logit of " + topIds[i]);
        }
    }

    @Test
    void promptPrefillMatchesFullVocabularyScoresAndKeepsTheCacheInSync() {
        int[] ids = Reference.ints(reference.getObject("forward").getArray("ids"));
        float[][] expected = transformer.forward(ids, null);
        var session = new InferenceSession(transformer, true, ids.length);
        for (int i = 0; i < ids.length - 1; i++) session.prefill(ids[i]);
        assertEquals(ids.length - 1, session.cache().length());
        assertArrayEquals(expected[ids.length - 1], session.step(ids[ids.length - 1]));
        assertArrayEquals(ids, session.tokens());

        session.reset();
        assertArrayEquals(expected[ids.length - 1], session.feed(ids));
        var uncached = new InferenceSession(transformer, false, ids.length);
        uncached.feed(Arrays.copyOf(ids, ids.length - 1));
        assertArrayEquals(expected[ids.length - 1], uncached.step(ids[ids.length - 1]));
    }

    @Test
    void reuseStopsAtDivergenceAndRecomputesTheLastPromptPosition() {
        int[] ids = Reference.ints(reference.getObject("forward").getArray("ids"));
        var first = new InferenceSession(transformer, true, ids.length);
        float[] full = first.feed(ids);
        var repeat = new InferenceSession(transformer, true, 32);
        assertEquals(ids.length - 1, repeat.reusePrefix(first, ids));
        assertArrayEquals(full, repeat.step(ids[ids.length - 1]));
        int[] edited = ids.clone();
        edited[2] = ids[0];
        var next = new InferenceSession(transformer, true, 16);
        assertEquals(2, next.reusePrefix(first, edited));
        float[] result = next.feed(Arrays.copyOfRange(edited, 2, edited.length));
        assertArrayEquals(new InferenceSession(transformer, true, 16).feed(edited), result);
        assertArrayEquals(ids, first.tokens());
        next.reset();
        assertEquals(0, next.reusePrefix(first, new int[]{ids[1], ids[2]}));
    }

    @Test
    void greedyGenerationMatchesHuggingFace() {
        JsonObject generation = reference.getObject("generation");
        int[] prompt = template.encode(tokenizer, Reference.messages(generation.getArray("messages")), true);
        assertArrayEquals(Reference.ints(generation.getArray("prompt_ids")), prompt);
        int[] expected = Reference.ints(generation.getArray("ids"));
        InferenceSession session = new InferenceSession(transformer, true, prompt.length + expected.length);
        GreedySampler greedy = new GreedySampler();
        int[] actual = new int[expected.length];
        float[] logits = session.feed(prompt);
        for (int i = 0; i < actual.length; i++) {
            actual[i] = greedy.next(logits);
            if (i + 1 < actual.length) logits = session.step(actual[i]);
        }
        System.out.println("generated: " + tokenizer.decode(actual));
        assertArrayEquals(expected, actual);
        assertEquals(generation.getString("text"), tokenizer.decode(actual));
    }
}
