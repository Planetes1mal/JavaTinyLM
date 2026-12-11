package javatinylm.engine.json;

import java.util.Objects;

public record JsonString(String value, long byteOffset) implements JsonValue {
    public JsonString {
        Objects.requireNonNull(value);
    }
}
