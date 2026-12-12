package javatinylm.engine.tokenizer;

import javatinylm.engine.json.Json;
import javatinylm.engine.json.JsonNull;
import javatinylm.engine.json.JsonNumber;
import javatinylm.engine.json.JsonObject;
import javatinylm.engine.json.JsonString;
import javatinylm.engine.json.JsonValue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Set;

public final class Tokenizer {
    private static final byte[] NO_BYTES = new byte[0];
    private final boolean nfc;
    private final PreTokenizer preTokenizer;
    private final BpeModel model;
    private final List<Added> rawTokens;
    private final List<Added> normalizedTokens;
    private final Map<Integer, byte[]> tokenBytes;
    private final Set<Integer> specialIds;

    private record Added(int id, String content, boolean normalized) { }
    private record Section(String text, Added token) { }

    private Tokenizer(JsonObject config) {
        nfc = normalizer(config.get("normalizer"));
        JsonValue postProcessor = config.get("post_processor");
        if (!(postProcessor instanceof JsonNull) && !hasType(postProcessor, "ByteLevel")) {
            throw new IllegalArgumentException("Unsupported post_processor");
        }
        requireNull(config, "truncation");
        requireNull(config, "padding");
        preTokenizer = PreTokenizer.load(config.getObject("pre_tokenizer"));
        if (!config.getObject("decoder").getString("type").equals("ByteLevel")) {
            throw new IllegalArgumentException("Unsupported decoder");
        }
        JsonObject definition = config.getObject("model");
        if (!definition.getString("type").equals("BPE")) throw new IllegalArgumentException("Unsupported model");
        requireNull(definition, "dropout");
        requireNull(definition, "unk_token");
        for (String name : List.of("continuing_subword_prefix", "end_of_word_suffix")) {
            JsonValue affix = definition.get(name);
            if (!(affix instanceof JsonNull) && !(affix instanceof JsonString text && text.value().isEmpty())) {
                throw new IllegalArgumentException("Unsupported BPE " + name);
            }
        }
        for (String name : List.of("fuse_unk", "byte_fallback", "ignore_merges")) {
            if (definition.getBoolean(name)) throw new IllegalArgumentException("Unsupported BPE " + name);
        }
        var vocab = new HashMap<String, Integer>();
        var bytes = new HashMap<Integer, byte[]>();
        for (var entry : definition.getObject("vocab").members().entrySet()) {
            if (!(entry.getValue() instanceof JsonNumber number)) throw new IllegalArgumentException("Invalid vocabulary ID");
            int id = number.intValueExact();
            if (id < 0 || bytes.put(id, ByteAlphabet.decode(entry.getKey())) != null) {
                throw new IllegalArgumentException("Invalid or duplicate vocabulary ID " + id);
            }
            vocab.put(entry.getKey(), id);
        }
        var raw = new ArrayList<Added>();
        var normalized = new ArrayList<Added>();
        var special = new HashSet<Integer>();
        for (var value : config.getArray("added_tokens").values()) {
            JsonObject token = value.asObject();
            for (String flag : List.of("single_word", "lstrip", "rstrip")) {
                if (token.getBoolean(flag)) {
                    throw new IllegalArgumentException("Unsupported added token " + flag + "=true: " + token.getString("content"));
                }
            }
            Added added = new Added(token.getInt("id"), token.getString("content"),
                    token.getBoolean("normalized"));
            if (added.id() < 0 || added.content().isEmpty()) throw new IllegalArgumentException("Invalid added token");
            if (nfc && added.normalized() && !Normalizer.isNormalized(added.content(), Normalizer.Form.NFC)) {
                throw new IllegalArgumentException("Unsupported added token: normalized=true content is not NFC: " + added.content());
            }
            bytes.put(added.id(), ByteAlphabet.decodeAdded(added.content()));
            if (token.getBoolean("special")) special.add(added.id());
            (added.normalized() ? normalized : raw).add(added);
        }
        rawTokens = List.copyOf(raw);
        normalizedTokens = List.copyOf(normalized);
        tokenBytes = Map.copyOf(bytes);
        specialIds = Set.copyOf(special);
        model = new BpeModel(definition, Map.copyOf(vocab));
    }

    public static Tokenizer load(Path tokenizerJson) throws IOException {
        return fromJson(Json.parse(Files.readAllBytes(tokenizerJson)).asObject());
    }

    static Tokenizer fromJson(JsonObject config) {
        return new Tokenizer(config);
    }

    public int[] encode(String text) {
        validateText(text);
        var sections = splitAdded(List.of(new Section(text, null)), rawTokens);
        if (nfc) {
            var composed = new ArrayList<Section>(sections.size());
            for (Section section : sections) {
                composed.add(section.token() != null ? section : new Section(nfc(section.text()), null));
            }
            sections = composed;
        }
        sections = splitAdded(sections, normalizedTokens);
        var ids = new ArrayList<Integer>();
        for (Section section : sections) {
            if (section.token() != null) {
                ids.add(section.token().id());
            } else {
                for (var piece : preTokenizer.split(section.text())) {
                    for (int id : model.encode(piece.text())) ids.add(id);
                }
            }
        }
        return ids.stream().mapToInt(Integer::intValue).toArray();
    }

    public int[] encodeOrdinary(String text) {
        validateText(text);
        var ids = new ArrayList<Integer>();
        for (var piece : preTokenizer.split(nfc ? nfc(text) : text)) {
            for (int id : model.encode(piece.text(), specialIds)) ids.add(id);
        }
        return ids.stream().mapToInt(Integer::intValue).toArray();
    }

    public String decode(int[] ids) {
        var buffer = new ByteArrayOutputStream();
        for (int id : ids) buffer.writeBytes(bytes(id));
        return Utf8Decoder.decode(buffer.toByteArray());
    }

    public String tokenPiece(int id) {
        byte[] raw = bytes(id);
        if (raw.length == 0) return "#" + id;
        String text = Utf8Decoder.decode(raw);
        return text.indexOf('\uFFFD') >= 0 && !Arrays.equals(raw, text.getBytes(StandardCharsets.UTF_8))
                ? "0x" + HexFormat.of().withUpperCase().formatHex(raw) : text;
    }

    List<PreTokenizer.Piece> preTokenize(String text) {
        validateText(text);
        return preTokenizer.split(text);
    }

    byte[] bytes(int id) {
        byte[] bytes = tokenBytes.get(id);
        return bytes == null ? NO_BYTES : bytes;
    }

    private static String nfc(String text) {
        return Normalizer.normalize(text, Normalizer.Form.NFC);
    }

    private static boolean normalizer(JsonValue value) {
        if (value instanceof JsonNull) return false;
        if (hasType(value, "NFC")) return true;
        throw new IllegalArgumentException("Unsupported normalizer");
    }

    private static boolean hasType(JsonValue value, String type) {
        return value instanceof JsonObject object && object.getString("type").equals(type);
    }

    private static List<Section> splitAdded(List<Section> input, List<Added> tokens) {
        var result = new ArrayList<Section>();
        for (Section section : input) {
            if (section.token() != null || tokens.isEmpty()) {
                result.add(section);
                continue;
            }
            String text = section.text();
            int[] next = new int[tokens.size()];
            for (int i = 0; i < next.length; i++) next[i] = text.indexOf(tokens.get(i).content());
            int cursor = 0;
            while (cursor < text.length()) {
                Added best = null;
                int first = text.length();
                for (int i = 0; i < next.length; i++) {
                    Added token = tokens.get(i);
                    if (next[i] >= 0 && next[i] < cursor) next[i] = text.indexOf(token.content(), cursor);
                    int at = next[i];
                    if (at >= 0 && (at < first || at == first && (best == null || token.content().length() > best.content().length()))) {
                        best = token;
                        first = at;
                    }
                }
                if (best == null) {
                    result.add(new Section(text.substring(cursor), null));
                    break;
                }
                if (first > cursor) result.add(new Section(text.substring(cursor, first), null));
                result.add(new Section(best.content(), best));
                cursor = first + best.content().length();
            }
        }
        return result;
    }

    private static void requireNull(JsonObject config, String name) {
        if (!(config.get(name) instanceof JsonNull)) throw new IllegalArgumentException("Unsupported " + name);
    }

    private static void validateText(String text) {
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (Character.isHighSurrogate(c)) {
                if (i + 1 >= text.length() || !Character.isLowSurrogate(text.charAt(++i))) {
                    throw new IllegalArgumentException("Input contains an unpaired UTF-16 surrogate");
                }
            } else if (Character.isLowSurrogate(c)) {
                throw new IllegalArgumentException("Input contains an unpaired UTF-16 surrogate");
            }
        }
    }
}
