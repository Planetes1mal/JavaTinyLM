package javatinylm.engine;

import javatinylm.engine.json.Json;
import javatinylm.engine.json.JsonArray;
import javatinylm.engine.json.JsonNumber;
import javatinylm.engine.json.JsonObject;
import javatinylm.engine.tokenizer.ChatTemplate;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Path;
import java.util.List;

final class Reference {
    static final Path MODEL = Path.of("..", "models", "Qwen3-0.6B");

    private Reference() { }

    static JsonObject load() throws IOException {
        try (InputStream in = Reference.class.getResourceAsStream("qwen3-reference.json")) {
            return Json.parse(in.readAllBytes()).asObject();
        }
    }

    static List<JsonObject> objects(JsonArray array) {
        return array.values().stream().map(value -> value.asObject()).toList();
    }

    static int[] ints(JsonArray array) {
        return array.values().stream().mapToInt(value -> ((JsonNumber) value).intValueExact()).toArray();
    }

    static double[] doubles(JsonArray array) {
        return array.values().stream().mapToDouble(value -> ((JsonNumber) value).doubleValue()).toArray();
    }

    static List<ChatTemplate.Message> messages(JsonArray array) {
        return objects(array).stream()
                .map(message -> new ChatTemplate.Message(message.getString("role"), message.getString("content")))
                .toList();
    }
}
