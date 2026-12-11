package javatinylm.engine.json;

import java.math.BigDecimal;
import java.util.Objects;

public record JsonNumber(String literal, long byteOffset) implements JsonValue {
    public JsonNumber {
        Objects.requireNonNull(literal);
    }

    public long longValueExact() {
        try {
            return new BigDecimal(literal).longValueExact();
        } catch (ArithmeticException | NumberFormatException exception) {
            throw new JsonException("Number '" + literal + "' is not an exact long", byteOffset);
        }
    }

    public int intValueExact() {
        try {
            return new BigDecimal(literal).intValueExact();
        } catch (ArithmeticException | NumberFormatException exception) {
            throw new JsonException("Number '" + literal + "' is not an exact int", byteOffset);
        }
    }

    public double doubleValue() {
        return Double.parseDouble(literal);
    }
}
