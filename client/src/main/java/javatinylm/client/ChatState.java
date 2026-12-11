package javatinylm.client;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Immutable conversation state. Every action returns a new state, so the JavaFX thread only renders
 * snapshots. The generation number rejects late events from an earlier request.
 *
 * @param history committed turns, with the exact API text including any end marker
 * @param turn the request in flight, or null when idle
 * @param unsent the prompt of a request that ended without any answer, offered back to the input
 */
record ChatState(List<Message> history, Turn turn, long generation, ChatEvent.Stats stats, Notice notice,
                 String unsent) {
    /** The literal the model's end-of-turn token decodes to; the API keeps it in the answer text. */
    static final String END_MARKER = "<|im_end|>";

    /** The request in flight: its prompt, the raw answer so far, and the sampled token IDs. */
    record Turn(String prompt, String answer, List<Integer> tokenIds, String requestId) { }

    /** A status line for the user; errors are styled differently. */
    record Notice(String text, boolean error) { }

    ChatState {
        history = List.copyOf(history);
    }

    static ChatState empty() {
        return new ChatState(List.of(), null, 0, null, new Notice("Ready", false), null);
    }

    boolean streaming() {
        return turn != null;
    }

    /** Starts a new request with a fresh generation number. */
    ChatState send(String prompt) {
        if (streaming()) {
            throw new IllegalStateException("A request is already running");
        }
        return new ChatState(history, new Turn(prompt, "", List.of(), null), generation + 1, null,
                new Notice("Connecting…", false), null);
    }

    /** The messages for the request in flight. The end marker is dropped because the template adds its own. */
    List<Message> requestMessages() {
        var messages = new ArrayList<Message>();
        for (Message message : history) {
            String content = message.content();
            if (message.role().equals("assistant") && content.endsWith(END_MARKER)) {
                content = content.substring(0, content.length() - END_MARKER.length());
            }
            messages.add(new Message(message.role(), content));
        }
        messages.add(new Message("user", turn.prompt()));
        return messages;
    }

    /** Applies one event if it belongs to the current request; otherwise returns this state unchanged. */
    ChatState apply(long eventGeneration, ChatEvent event) {
        if (turn == null || eventGeneration != generation) {
            return this;
        }
        return switch (event) {
            case ChatEvent.Started started -> withTurn(new Turn(turn.prompt(), turn.answer(), turn.tokenIds(),
                    started.requestId()), new Notice("Waiting for the server…", false));
            case ChatEvent.Token token -> withTurn(append(token), notice);
            case ChatEvent.Stats next -> new ChatState(history, turn, generation, next, progress(next), unsent);
            case ChatEvent.Done done -> end(new Notice(doneText(done), false));
            case ChatEvent.ServerError error -> end(new Notice("Server error: " + error.message(), true));
            case ChatEvent.Failure failure -> end(new Notice(failure.message(), true));
        };
    }

    /** Ends the request locally after the user presses Stop; later events are then ignored. */
    ChatState stop() {
        return streaming() ? end(new Notice("Stopped", false)) : this;
    }

    /**
     * One message as displayed. The role is the API role, or "pending" for a reply that has no text yet;
     * live marks the request in flight.
     */
    record Shown(String role, String text, boolean live) { }

    /**
     * The conversation as display messages. Assistant end markers are hidden but stay in the stored API text;
     * user and system text is shown literally. Until the first text arrives, the reply in flight is a pending
     * message that shows the current notice.
     */
    List<Shown> shown() {
        var messages = new ArrayList<Shown>();
        for (Message message : history) {
            String content = message.content();
            messages.add(new Shown(message.role(),
                    message.role().equals("assistant") ? visible(content, false) : content, false));
        }
        if (turn != null) {
            messages.add(new Shown("user", turn.prompt(), true));
            String answer = visible(turn.answer(), true);
            messages.add(answer.isEmpty() ? new Shown("pending", notice.text(), true)
                    : new Shown("assistant", answer, true));
        }
        return messages;
    }

    /** Display values of the latest request's statistics, one per stat tile. */
    record StatsText(String firstToken, String rate, String queue, String tokens) { }

    /** First-token latency, rate, queue position, and generated tokens; the queue shows "–" once a request ends. */
    StatsText statsText() {
        if (stats == null) {
            return new StatsText("–", "–", "–", "0");
        }
        String first = stats.firstTokenMs() == null ? "–"
                : String.format(Locale.ROOT, "%.0f ms", stats.firstTokenMs());
        String queue = !streaming() ? "–" : stats.queuePosition() == 0 ? "running" : "#" + stats.queuePosition();
        return new StatsText(first, String.format(Locale.ROOT, "%.1f tok/s", stats.tokensPerSecond()), queue,
                Integer.toString(stats.generatedTokens()));
    }

    /** True while the request in flight waits in the server's queue. */
    boolean queued() {
        return streaming() && stats != null && stats.queuePosition() > 0;
    }

    /**
     * Hides a trailing end marker. While streaming, a trailing partial marker is held back too,
     * because the marker can arrive split across token pieces.
     */
    static String visible(String raw, boolean streaming) {
        if (raw.endsWith(END_MARKER)) {
            return raw.substring(0, raw.length() - END_MARKER.length());
        }
        if (streaming) {
            for (int length = Math.min(raw.length(), END_MARKER.length() - 1); length > 0; length--) {
                if (raw.endsWith(END_MARKER.substring(0, length))) {
                    return raw.substring(0, raw.length() - length);
                }
            }
        }
        return raw;
    }

    private Turn append(ChatEvent.Token token) {
        List<Integer> ids = turn.tokenIds();
        if (token.tokenId() != null) {
            var copy = new ArrayList<>(ids);
            copy.add(token.tokenId());
            ids = List.copyOf(copy);
        }
        return new Turn(turn.prompt(), turn.answer() + token.text(), ids, turn.requestId());
    }

    /** Plain-language end reason; the server's reason codes are eos, max_new_tokens, context_full, cancelled. */
    private static String doneText(ChatEvent.Done done) {
        String what = switch (done.reason()) {
            case "eos" -> "Finished";
            case "max_new_tokens" -> "Reached the token limit";
            case "context_full" -> "Context window is full";
            case "cancelled" -> "Cancelled";
            default -> "Done (" + done.reason() + ")";
        };
        return what + " · " + done.generatedTokens() + " tokens";
    }

    private Notice progress(ChatEvent.Stats next) {
        if (next.queuePosition() > 0) {
            return new Notice("Queued at position " + next.queuePosition(), false);
        }
        return new Notice(next.firstTokenMs() == null ? "Reading the prompt…" : "Generating…", false);
    }

    private ChatState withTurn(Turn next, Notice nextNotice) {
        return new ChatState(history, next, generation, stats, nextNotice, unsent);
    }

    /** Commits the turn if any answer text arrived; otherwise hands the prompt back for editing. */
    private ChatState end(Notice last) {
        if (turn.answer().isEmpty()) {
            return new ChatState(history, null, generation, stats, last, turn.prompt());
        }
        var next = new ArrayList<>(history);
        next.add(new Message("user", turn.prompt()));
        next.add(new Message("assistant", turn.answer()));
        return new ChatState(next, null, generation, stats, last, null);
    }
}
