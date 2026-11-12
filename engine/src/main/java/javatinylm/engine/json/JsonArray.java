package javatinylm.engine.json;

import java.util.List;

/** An immutable JSON array in input order. */
public record JsonArray(List<JsonValue> values, long byteOffset) implements JsonValue {
    /** Copies the values so callers cannot mutate the parsed array. */
    public JsonArray {
        values = List.copyOf(values);
    }
}
