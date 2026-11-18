package javatinylm.engine.tokenizer;

import javatinylm.engine.model.ModelConfig;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

/** Renders chat messages before tokenization, with model-specific template implementations. */
public interface ChatTemplate {
    /**
     * Selects the template by the checkpoint's model family in config.json; a family without a
     * template is refused. Each implementation checks that tokenizer_config.json carries the
     * template it renders (Qwen3 by the SHA-256 of the pinned template), so a checkpoint with a
     * different template fails explicitly instead of being rendered wrongly.
     */
    static ChatTemplate load(Path modelDirectory) throws IOException {
        Path tokenizerConfig = modelDirectory.resolve("tokenizer_config.json");
        ModelConfig.Family family = ModelConfig.load(modelDirectory.resolve("config.json")).family();
        return switch (family) {
            case QWEN3 -> Qwen3ChatTemplate.load(tokenizerConfig);
            default -> throw new IllegalArgumentException("No chat template for " + family + " checkpoints");
        };
    }

    /** One chat role and its unmodified text content. */
    record Message(String role, String content) {
        /** Requires non-null role and content. */
        public Message {
            Objects.requireNonNull(role);
            Objects.requireNonNull(content);
        }
    }

    /** Renders the messages and optionally appends an assistant generation prefix. */
    String render(List<Message> messages, boolean addGenerationPrompt);

    /** Encodes template structure while treating message contents as ordinary text. */
    int[] encode(Tokenizer tokenizer, List<Message> messages, boolean addGenerationPrompt);
}
