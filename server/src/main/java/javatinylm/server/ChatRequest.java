package javatinylm.server;

import javatinylm.engine.tokenizer.ChatTemplate;
import java.util.List;
import java.util.Set;

public record ChatRequest(List<ChatTemplate.Message> messages, Integer max_new_tokens,
                          Double temperature, Long seed) {
    public ChatRequest {
        if (messages == null || messages.isEmpty() || messages.size() > 64)
            throw new IllegalArgumentException("messages must contain 1 to 64 messages");
        messages = List.copyOf(messages);
        int characters = 0;
        for (var message : messages) {
            if (message == null || !Set.of("system", "user", "assistant").contains(message.role()))
                throw new IllegalArgumentException("message role must be system, user or assistant");
            characters += message.content().length();
        }
        if (characters > 16_384) throw new IllegalArgumentException("messages exceed 16384 characters");
        max_new_tokens = max_new_tokens == null ? 128 : max_new_tokens;
        temperature = temperature == null ? 0.0 : temperature;
        seed = seed == null ? 0L : seed;
        if (max_new_tokens < 1 || max_new_tokens > 1024)
            throw new IllegalArgumentException("max_new_tokens must be between 1 and 1024");
        if (!Double.isFinite(temperature) || temperature < 0 || temperature > 10)
            throw new IllegalArgumentException("temperature must be between 0 and 10");
    }
}
