package javatinylm.engine.tokenizer;

import javatinylm.engine.model.ModelConfig;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

public interface ChatTemplate {
    static ChatTemplate load(Path modelDirectory) throws IOException {
        Path tokenizerConfig = modelDirectory.resolve("tokenizer_config.json");
        ModelConfig.Family family = ModelConfig.load(modelDirectory.resolve("config.json")).family();
        return switch (family) {
            case QWEN3 -> Qwen3ChatTemplate.load(tokenizerConfig);
            default -> throw new IllegalArgumentException("No chat template for " + family + " checkpoints");
        };
    }

    record Message(String role, String content) {
        public Message {
            Objects.requireNonNull(role);
            Objects.requireNonNull(content);
        }
    }

    String render(List<Message> messages, boolean addGenerationPrompt);

    int[] encode(Tokenizer tokenizer, List<Message> messages, boolean addGenerationPrompt);
}
