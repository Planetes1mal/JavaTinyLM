package javatinylm.engine.json;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/** An immutable JSON object whose members retain their insertion order. */
public record JsonObject(Map<String, JsonValue> members, long byteOffset) implements JsonValue {
    /** Copies the members so callers cannot mutate the parsed object. */
    public JsonObject {
        members = Collections.unmodifiableMap(new LinkedHashMap<>(members));
        members.forEach((key, value) -> {
            Objects.requireNonNull(key);
            Objects.requireNonNull(value);
        });
    }

    /** Returns a required member; a missing key reports the containing object's location. */
    public JsonValue get(String key) {
        JsonValue value = members.get(key);
        if (value == null) {
            throw new JsonException("Missing key '" + key + "'", byteOffset);
        }
        return value;
    }

    /** Returns a required string member. */
    public String getString(String key) {
        return require(key, JsonString.class).value();
    }

    /** Returns a required numeric member, retaining its original literal. */
    public JsonNumber getNumber(String key) {
        return require(key, JsonNumber.class);
    }

    /** Returns a required object member. */
    public JsonObject getObject(String key) {
        return require(key, JsonObject.class);
    }

    /** Returns a required array member. */
    public JsonArray getArray(String key) {
        return require(key, JsonArray.class);
    }

    /** Returns a required boolean member. */
    public boolean getBoolean(String key) {
        return require(key, JsonBoolean.class).value();
    }

    /** Returns a required exact long, identifying the key if conversion fails. */
    public long getLong(String key) {
        JsonNumber number = getNumber(key);
        try {
            return number.longValueExact();
        } catch (JsonException exception) {
            throw new JsonException("Key '" + key + "' is not an exact long", number.byteOffset());
        }
    }

    /** Returns a required exact int, identifying the key if conversion fails. */
    public int getInt(String key) {
        JsonNumber number = getNumber(key);
        try {
            return number.intValueExact();
        } catch (JsonException exception) {
            throw new JsonException("Key '" + key + "' is not an exact int", number.byteOffset());
        }
    }

    private <T extends JsonValue> T require(String key, Class<T> type) {
        JsonValue value = get(key);
        if (!type.isInstance(value)) {
            throw new JsonException("Key '" + key + "' must be " + type.getSimpleName(), value.byteOffset());
        }
        return type.cast(value);
    }
}
