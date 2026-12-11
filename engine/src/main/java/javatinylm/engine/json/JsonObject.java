package javatinylm.engine.json;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

public record JsonObject(Map<String, JsonValue> members, long byteOffset) implements JsonValue {
    public JsonObject {
        members = Collections.unmodifiableMap(new LinkedHashMap<>(members));
        members.forEach((key, value) -> {
            Objects.requireNonNull(key);
            Objects.requireNonNull(value);
        });
    }

    public JsonValue get(String key) {
        JsonValue value = members.get(key);
        if (value == null) {
            throw new JsonException("Missing key '" + key + "'", byteOffset);
        }
        return value;
    }

    public String getString(String key) {
        return require(key, JsonString.class).value();
    }

    public JsonNumber getNumber(String key) {
        return require(key, JsonNumber.class);
    }

    public JsonObject getObject(String key) {
        return require(key, JsonObject.class);
    }

    public JsonArray getArray(String key) {
        return require(key, JsonArray.class);
    }

    public boolean getBoolean(String key) {
        return require(key, JsonBoolean.class).value();
    }

    public long getLong(String key) {
        JsonNumber number = getNumber(key);
        try {
            return number.longValueExact();
        } catch (JsonException exception) {
            throw new JsonException("Key '" + key + "' is not an exact long", number.byteOffset());
        }
    }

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
