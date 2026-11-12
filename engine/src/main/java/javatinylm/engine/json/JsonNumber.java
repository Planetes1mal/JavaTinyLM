package javatinylm.engine.json;

import java.math.BigDecimal;
import java.util.Objects;

/** A JSON number retaining its exact source spelling rather than a rounded double. */
public record JsonNumber(String literal, long byteOffset) implements JsonValue {
    /** Requires the source literal supplied by the parser. */
    public JsonNumber {
        Objects.requireNonNull(literal);
    }

    /** Converts an integral value exactly; fractional or out-of-range values throw JsonException. */
    public long longValueExact() {
        try {
            return new BigDecimal(literal).longValueExact();
        } catch (ArithmeticException | NumberFormatException exception) {
            throw new JsonException("Number '" + literal + "' is not an exact long", byteOffset);
        }
    }

    /** Converts an integral value exactly; fractional or out-of-range values throw JsonException. */
    public int intValueExact() {
        try {
            return new BigDecimal(literal).intValueExact();
        } catch (ArithmeticException | NumberFormatException exception) {
            throw new JsonException("Number '" + literal + "' is not an exact int", byteOffset);
        }
    }

    /** Converts with Java double rounding; extreme magnitudes may overflow to infinity. */
    public double doubleValue() {
        return Double.parseDouble(literal);
    }
}
