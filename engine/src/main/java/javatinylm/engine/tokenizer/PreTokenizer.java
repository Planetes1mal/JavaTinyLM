package javatinylm.engine.tokenizer;

import javatinylm.engine.json.JsonObject;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;

interface PreTokenizer {
    record Piece(String text, int start, int end) { }

    List<Piece> split(String text);

    /**
     * Accepts two Sequence shapes: the Llama-style Digits followed by ByteLevel with its own
     * expression, and Qwen3's Split with the checkpoint's expression followed by ByteLevel as a
     * pure byte mapping. Anything else fails explicitly.
     */
    static PreTokenizer load(JsonObject config) {
        if (!config.getString("type").equals("Sequence")) {
            throw new IllegalArgumentException("Unsupported pre_tokenizer: " + config.getString("type"));
        }
        var stages = config.getArray("pretokenizers").values();
        if (stages.size() != 2) throw new IllegalArgumentException("Unsupported pre_tokenizer Sequence");
        JsonObject first = stages.get(0).asObject();
        JsonObject bytes = stages.get(1).asObject();
        if (!bytes.getString("type").equals("ByteLevel") || bytes.getBoolean("add_prefix_space")) {
            throw new IllegalArgumentException("Unsupported pre_tokenizer ByteLevel options");
        }
        boolean byteLevelExpression = bytes.getBoolean("use_regex");
        return switch (first.getString("type")) {
            case "Digits" -> {
                if (!first.getBoolean("individual_digits") || !byteLevelExpression) {
                    throw new IllegalArgumentException("Unsupported pre_tokenizer: expected individual Digits before ByteLevel with its expression");
                }
                yield new RegexByteLevel(RegexByteLevel.BYTE_LEVEL_EXPRESSION, true);
            }
            case "Split" -> {
                if (!first.getString("behavior").equals("Isolated") || first.getBoolean("invert") || byteLevelExpression) {
                    throw new IllegalArgumentException("Unsupported pre_tokenizer: expected an isolated Split before ByteLevel without its expression");
                }
                yield new RegexByteLevel(first.getObject("pattern").getString("Regex"), false);
            }
            default -> throw new IllegalArgumentException("Unsupported pre_tokenizer: " + first.getString("type"));
        };
    }
}

/** Cuts the text at every match of one expression, then maps each piece's bytes to the ByteLevel alphabet. */
final class RegexByteLevel implements PreTokenizer {
    /** The GPT-2 expression that ByteLevel applies itself when use_regex is true. */
    static final String BYTE_LEVEL_EXPRESSION = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";
    private final Pattern expression;
    private final boolean individualDigits;

    RegexByteLevel(String expression, boolean individualDigits) {
        // Unicode classes for \s, \p{L} and \p{N}; the flag also makes (?i:…) fold case by Unicode rules.
        this.expression = Pattern.compile(expression, Pattern.UNICODE_CHARACTER_CLASS);
        this.individualDigits = individualDigits;
    }

    @Override
    public List<Piece> split(String text) {
        var result = new ArrayList<Piece>();
        int start = 0, offset = 0;
        if (individualDigits) {
            // Digits(individual_digits) isolates every Number character; the expression then runs on each part.
            for (int at = 0; at < text.length();) {
                int cp = text.codePointAt(at);
                int end = at + Character.charCount(cp);
                int type = Character.getType(cp);
                if (type == Character.DECIMAL_DIGIT_NUMBER || type == Character.LETTER_NUMBER || type == Character.OTHER_NUMBER) {
                    offset = pieces(text, start, at, offset, result);
                    offset = pieces(text, at, end, offset, result);
                    start = end;
                }
                at = end;
            }
        }
        pieces(text, start, text.length(), offset, result);
        return List.copyOf(result);
    }

    /** Isolated splitting of original[start, end): every match is a piece, and so is any gap between matches. */
    private int pieces(String original, int start, int end, int offset, List<Piece> result) {
        var matcher = expression.matcher(original.substring(start, end));
        int previous = start;
        while (matcher.find()) {
            int begin = start + matcher.start(), finish = start + matcher.end();
            if (begin > previous) offset = piece(original, previous, begin, offset, result);
            offset = piece(original, begin, finish, offset, result);
            previous = finish;
        }
        return previous < end ? piece(original, previous, end, offset, result) : offset;
    }

    /** Offsets count Unicode code points, as the reference reports them. */
    private static int piece(String original, int begin, int end, int offset, List<Piece> result) {
        int finish = offset + original.codePointCount(begin, end);
        result.add(new Piece(ByteAlphabet.encode(original.substring(begin, end)), offset, finish));
        return finish;
    }
}
