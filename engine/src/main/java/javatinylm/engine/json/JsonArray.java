package javatinylm.engine.json;

import java.util.List;

public record JsonArray(List<JsonValue> values, long byteOffset) implements JsonValue {
    public JsonArray {
        values = List.copyOf(values);
    }
}
