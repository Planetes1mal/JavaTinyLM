package javatinylm.engine.tokenizer;

import javatinylm.engine.json.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.function.BiConsumer;
import java.util.stream.IntStream;

public final class Qwen3ChatTemplate implements ChatTemplate {
    private static final String START = "<|im_start|>";
    private static final String END = "<|im_end|>\n";
    private static final String THINK = "<think>\n\n</think>\n\n";
    private static final List<String> ROLES = List.of("system", "user", "assistant");
    static final String PINNED_TEMPLATE_SHA256 = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8";

    private Qwen3ChatTemplate() { }

    public static Qwen3ChatTemplate load(Path tokenizerConfig) throws IOException {
        String source = Json.parse(Files.readAllBytes(tokenizerConfig)).asObject().getString("chat_template");
        String actual = sha256(source);
        if (!actual.equals(PINNED_TEMPLATE_SHA256)) {
            throw new IllegalArgumentException("Unsupported Qwen3 chat template: sha256 " + actual
                    + " is not the pinned Qwen3-0.6B template " + PINNED_TEMPLATE_SHA256 + "; verify its rendering rules before adding it");
        }
        return new Qwen3ChatTemplate();
    }

    static String sha256(String text) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException exception) {
            throw new IllegalStateException(exception);
        }
    }

    @Override
    public String render(List<Message> messages, boolean addGenerationPrompt) {
        var text = new StringBuilder();
        walk(messages, addGenerationPrompt, (structure, content) -> text.append(structure).append(content));
        return text.toString();
    }

    @Override
    public int[] encode(Tokenizer tokenizer, List<Message> messages, boolean addGenerationPrompt) {
        var ids = IntStream.builder();
        walk(messages, addGenerationPrompt, (structure, content) -> {
            for (int id : tokenizer.encode(structure)) ids.add(id);
            for (int id : tokenizer.encodeOrdinary(content)) ids.add(id);
        });
        return ids.build().toArray();
    }

    private static void walk(List<Message> messages, boolean addGenerationPrompt, BiConsumer<String, String> emit) {
        if (messages.isEmpty()) throw new IllegalArgumentException("Cannot apply chat template to an empty conversation");
        int lastUser = messages.size() - 1;
        for (int i = messages.size() - 1; i >= 0; i--) {
            String content = messages.get(i).content();
            if (messages.get(i).role().equals("user")
                    && !(content.startsWith("<tool_response>") && content.endsWith("</tool_response>"))) {
                lastUser = i;
                break;
            }
        }
        for (int i = 0; i < messages.size(); i++) {
            Message message = messages.get(i);
            if (!ROLES.contains(message.role())) throw new IllegalArgumentException("Unsupported chat role: " + message.role());
            if (message.role().equals("assistant") && message.content().contains("</think>")) {
                throw new IllegalArgumentException("Assistant reasoning content (</think>) is not supported");
            }
            if (message.role().equals("assistant") && i > lastUser && i == messages.size() - 1) {
                emit.accept(START + "assistant\n" + THINK.substring(0, THINK.length() - 2),
                        "\n\n" + message.content().replaceFirst("^\n+", ""));
            } else {
                emit.accept(START, message.role() + '\n' + message.content());
            }
            emit.accept(END, "");
        }
        if (addGenerationPrompt) emit.accept(START + "assistant\n" + THINK, "");
    }
}
