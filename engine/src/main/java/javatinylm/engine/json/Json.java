package javatinylm.engine.json;

import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;

/** RFC 8259 parsing with duplicate-key rejection and at most 512 nested containers. */
public final class Json {
    private Json() { }

    /** Parses a UTF-16 Java string using UTF-8 byte offsets; rejects raw unpaired surrogates. */
    public static JsonValue parse(String text) {
        CharBuffer input = CharBuffer.wrap(text);
        try {
            ByteBuffer encoded = StandardCharsets.UTF_8.newEncoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT).encode(input);
            byte[] bytes = new byte[encoded.remaining()];
            encoded.get(bytes);
            return parse(bytes);
        } catch (CharacterCodingException exception) {
            long offset = text.substring(0, input.position()).getBytes(StandardCharsets.UTF_8).length;
            throw new JsonException("Unpaired surrogate in input", offset);
        }
    }

    /** Parses strict UTF-8, rejecting malformed bytes, a leading BOM, and trailing content. */
    public static JsonValue parse(byte[] utf8) {
        ByteBuffer input = ByteBuffer.wrap(utf8);
        String text;
        try {
            text = StandardCharsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT).decode(input).toString();
        } catch (CharacterCodingException exception) {
            throw new JsonException("Invalid UTF-8", input.position());
        }
        if (text.startsWith("\uFEFF")) {
            throw new JsonException("Leading BOM is not allowed", 0);
        }
        return new Parser(text).document();
    }

    private static final class Parser {
        private final String text;
        private final int[] byteOffsets;
        private int position;

        private Parser(String text) {
            this.text = text;
            byteOffsets = new int[text.length() + 1];
            int offset = 0;
            for (int i = 0; i < text.length(); i++) {
                byteOffsets[i] = offset;
                char c = text.charAt(i);
                if (Character.isHighSurrogate(c)) {
                    byteOffsets[++i] = offset;
                    offset += 4;
                } else {
                    offset += c < 0x80 ? 1 : c < 0x800 ? 2 : 3;
                }
            }
            byteOffsets[text.length()] = offset;
        }

        private JsonValue document() {
            whitespace();
            JsonValue result = value(0);
            whitespace();
            if (position != text.length()) {
                throw error("Trailing content");
            }
            return result;
        }

        private JsonValue value(int depth) {
            if (position == text.length()) {
                throw error("Expected a value");
            }
            long offset = byteOffsets[position];
            char c = text.charAt(position);
            if ((c == '{' || c == '[') && depth == 512) {
                throw error("Nesting exceeds 512 containers");
            }
            return switch (c) {
                case '{' -> object(depth + 1, offset);
                case '[' -> array(depth + 1, offset);
                case '"' -> new JsonString(string(), offset);
                case 't' -> { literal("true"); yield new JsonBoolean(true, offset); }
                case 'f' -> { literal("false"); yield new JsonBoolean(false, offset); }
                case 'n' -> { literal("null"); yield new JsonNull(offset); }
                default -> {
                    if (c != '-' && !digit(c)) {
                        throw error("Expected a value");
                    }
                    yield number(offset);
                }
            };
        }

        private JsonObject object(int depth, long offset) {
            position++;
            whitespace();
            var members = new LinkedHashMap<String, JsonValue>();
            if (take('}')) {
                return new JsonObject(members, offset);
            }
            while (true) {
                int keyPosition = position;
                String key = string();
                if (members.containsKey(key)) {
                    throw new JsonException("Duplicate key '" + key + "'", byteOffsets[keyPosition]);
                }
                whitespace();
                expect(':');
                whitespace();
                members.put(key, value(depth));
                whitespace();
                if (take('}')) {
                    return new JsonObject(members, offset);
                }
                expect(',');
                whitespace();
            }
        }

        private JsonArray array(int depth, long offset) {
            position++;
            whitespace();
            var values = new ArrayList<JsonValue>();
            if (take(']')) {
                return new JsonArray(values, offset);
            }
            while (true) {
                values.add(value(depth));
                whitespace();
                if (take(']')) {
                    return new JsonArray(values, offset);
                }
                expect(',');
                whitespace();
            }
        }

        private String string() {
            expect('"');
            var result = new StringBuilder();
            while (position < text.length()) {
                char c = text.charAt(position);
                if (c < 0x20) {
                    throw error("Unescaped control character");
                }
                position++;
                if (c == '"') {
                    return result.toString();
                }
                if (c == '\\') {
                    if (position == text.length()) {
                        throw error("Unfinished escape");
                    }
                    c = text.charAt(position++);
                    result.append(switch (c) {
                        case '"', '\\', '/' -> c;
                        case 'b' -> '\b';
                        case 'f' -> '\f';
                        case 'n' -> '\n';
                        case 'r' -> '\r';
                        case 't' -> '\t';
                        case 'u' -> unicodeUnit();
                        default -> throw new JsonException("Invalid escape", byteOffsets[position - 1]);
                    });
                } else {
                    result.append(c);
                }
            }
            throw error("Unterminated string");
        }

        private char unicodeUnit() {
            int unit = 0;
            for (int i = 0; i < 4; i++) {
                if (position == text.length()) {
                    throw error("Incomplete Unicode escape");
                }
                char c = text.charAt(position);
                int hex = c >= '0' && c <= '9' ? c - '0'
                        : c >= 'a' && c <= 'f' ? c - 'a' + 10
                        : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
                if (hex < 0) {
                    throw error("Expected hexadecimal digit");
                }
                unit = unit * 16 + hex;
                position++;
            }
            // Appending UTF-16 units preserves pairs and RFC 8259's isolated escaped units.
            return (char) unit;
        }

        private JsonNumber number(long offset) {
            int start = position;
            take('-');
            if (take('0')) {
                if (position < text.length() && digit(text.charAt(position))) {
                    throw error("Leading zero in number");
                }
            } else {
                digits();
            }
            if (take('.')) {
                digits();
            }
            if (take('e') || take('E')) {
                if (!take('+')) {
                    take('-');
                }
                digits();
            }
            return new JsonNumber(text.substring(start, position), offset);
        }

        private void digits() {
            int start = position;
            while (position < text.length() && digit(text.charAt(position))) {
                position++;
            }
            if (position == start) {
                throw error("Expected decimal digit");
            }
        }

        private static boolean digit(char c) {
            return c >= '0' && c <= '9';
        }

        private void literal(String expected) {
            for (int i = 0; i < expected.length(); i++) {
                expect(expected.charAt(i));
            }
        }

        private boolean take(char expected) {
            if (position < text.length() && text.charAt(position) == expected) {
                position++;
                return true;
            }
            return false;
        }

        private void expect(char expected) {
            if (!take(expected)) {
                throw error("Expected '" + expected + "'");
            }
        }

        private void whitespace() {
            while (position < text.length()) {
                char c = text.charAt(position);
                if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                    break;
                }
                position++;
            }
        }

        private JsonException error(String message) {
            return new JsonException(message, byteOffsets[position]);
        }
    }
}
