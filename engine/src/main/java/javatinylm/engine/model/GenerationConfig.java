package javatinylm.engine.model;

import javatinylm.engine.json.Json;
import javatinylm.engine.json.JsonArray;
import javatinylm.engine.json.JsonException;
import javatinylm.engine.json.JsonNumber;
import javatinylm.engine.json.JsonObject;
import javatinylm.engine.json.JsonValue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Beginning-of-sequence token and an ordered, immutable list of stop-token IDs. */
public record GenerationConfig(int bosTokenId, List<Integer> eosTokenIds) {
    /** Copies EOS IDs so callers cannot mutate the stop-token list. */
    public GenerationConfig {
        eosTokenIds = List.copyOf(eosTokenIds);
    }

    /** Reads a local generation_config.json without loading model weights. */
    public static GenerationConfig load(Path path) throws IOException {
        return fromJson(Json.parse(Files.readAllBytes(path)).asObject());
    }

    /** Accepts one EOS integer or a list of EOS integers; all token IDs must be nonnegative ints. */
    public static GenerationConfig fromJson(JsonObject config) {
        int bos = tokenId(config.get("bos_token_id"), "bos_token_id");
        JsonValue eos = config.get("eos_token_id");
        var ids = new ArrayList<Integer>();
        if (eos instanceof JsonArray array) {
            for (int index = 0; index < array.values().size(); index++) {
                ids.add(tokenId(array.values().get(index), "eos_token_id[" + index + "]"));
            }
        } else {
            ids.add(tokenId(eos, "eos_token_id"));
        }
        if (ids.isEmpty()) {
            throw new JsonException("Field 'eos_token_id' must not be empty", eos.byteOffset());
        }
        return new GenerationConfig(bos, ids);
    }

    private static int tokenId(JsonValue value, String field) {
        if (value instanceof JsonNumber number) {
            try {
                int id = number.intValueExact();
                if (id >= 0) {
                    return id;
                }
            } catch (JsonException exception) {
                throw new JsonException("Field '" + field + "' must be an exact int token ID", value.byteOffset());
            }
        }
        throw new JsonException("Field '" + field + "' must be a nonnegative integer token ID", value.byteOffset());
    }
}
