package javatinylm.server;

import javatinylm.engine.tokenizer.ChatTemplate;
import javatinylm.engine.tokenizer.Tokenizer;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

public record ChatRequest(List<ChatTemplate.Message> messages, Integer max_new_tokens,
                          Double temperature, Long seed, Integer top_k, Double top_p, Boolean include_candidates) {
    public ChatRequest(List<ChatTemplate.Message> messages, Integer maxNewTokens, Double temperature, Long seed) {
        this(messages, maxNewTokens, temperature, seed, null, null, null);
    }

    public ChatRequest {
        if (messages == null || messages.isEmpty())
            throw new IllegalArgumentException("messages must not be empty");
        for (var message : messages) {
            if (message == null || !Set.of("system", "user", "assistant").contains(message.role()))
                throw new IllegalArgumentException("message role must be system, user or assistant");
        }
        messages = List.copyOf(messages);
        max_new_tokens = max_new_tokens == null ? 128 : max_new_tokens;
        temperature = temperature == null ? 0.0 : temperature;
        seed = seed == null ? 0L : seed;
        top_k = top_k == null ? 0 : top_k;
        top_p = top_p == null ? 1.0 : top_p;
        include_candidates = Boolean.TRUE.equals(include_candidates);
        if (max_new_tokens < 1 || max_new_tokens > 1024)
            throw new IllegalArgumentException("max_new_tokens must be between 1 and 1024");
        if (!Double.isFinite(temperature) || temperature < 0 || temperature > 10)
            throw new IllegalArgumentException("temperature must be between 0 and 10");
        if (top_k < 0) throw new IllegalArgumentException("top_k must be non-negative");
        if (!(top_p > 0 && top_p <= 1)) throw new IllegalArgumentException("top_p must be in (0, 1]");
    }

    int[] prompt(ChatTemplate template, Tokenizer tokenizer, int maxContext) {
        var window = new ArrayList<>(messages);
        int first = window.getFirst().role().equals("system") ? 1 : 0;
        int characters = window.stream().mapToInt(m -> m.content().length()).sum();
        while (true) {
            boolean canTrim = window.size() >= first + 3
                    && window.get(first).role().equals("user")
                    && window.get(first + 1).role().equals("assistant")
                    && window.get(first + 2).role().equals("user");
            if (window.size() <= 64 && characters <= 16_384) {
                int[] ids = template.encode(tokenizer, window, true);
                if (ids.length + max_new_tokens <= maxContext) return ids;
                if (!canTrim) {
                    if (ids.length < maxContext) return ids;
                    throw new IllegalArgumentException("Prompt exceeds the " + maxContext + "-token context window");
                }
            } else if (!canTrim) {
                throw new IllegalArgumentException(window.size() > 64
                        ? "messages exceed 64 entries" : "messages exceed 16384 characters");
            }
            characters -= window.get(first).content().length() + window.get(first + 1).content().length();
            window.subList(first, first + 2).clear();
        }
    }
}
