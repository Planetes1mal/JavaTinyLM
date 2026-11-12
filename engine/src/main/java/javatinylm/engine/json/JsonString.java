package javatinylm.engine.json;

import java.util.Objects;

/** A decoded JSON string; escaped surrogate pairs use Java's UTF-16 representation. */
public record JsonString(String value, long byteOffset) implements JsonValue {
    /** Requires a non-null string value. */
    public JsonString {
        Objects.requireNonNull(value);
    }
}
