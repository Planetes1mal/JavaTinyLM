package javatinylm.client;

import java.util.ArrayList;
import java.util.List;

/** Completed messages and the partial reply share a single owner on the JavaFX thread. */
final class ChatState {
    private final List<Message> history = new ArrayList<>();
    private final StringBuilder answer = new StringBuilder();
    private String prompt;
    private String status = "Ready";

    boolean streaming() { return prompt != null; }
    String status() { return status; }

    List<Message> send(String text) {
        prompt = text;
        status = "Connecting…";
        var messages = new ArrayList<>(history);
        messages.add(new Message("user", prompt));
        return List.copyOf(messages);
    }

    void apply(ChatEvent event) {
        switch (event) {
            case ChatEvent.Started ignored -> status = "Waiting for the server…";
            case ChatEvent.Token token -> answer.append(token.text());
            case ChatEvent.Done done -> finish("Done: " + done.reason());
            case ChatEvent.ServerError error -> finish("Server error: " + error.message());
            case ChatEvent.Failure failure -> finish(failure.message());
        }
    }

    private void finish(String notice) {
        String text = answer.toString();
        if (text.endsWith("<|im_end|>")) text = text.substring(0, text.length() - "<|im_end|>".length());
        if (!text.isEmpty()) {
            history.add(new Message("user", prompt));
            history.add(new Message("assistant", text));
        }
        answer.setLength(0);
        prompt = null;
        status = notice;
    }

    String transcript() {
        var out = new StringBuilder();
        for (Message message : history) append(out, message.role(), message.content());
        if (streaming()) {
            append(out, "user", prompt);
            append(out, "assistant", answer.toString());
        }
        return out.toString();
    }

    private static void append(StringBuilder out, String role, String text) {
        out.append(role.equals("user") ? "You" : "Assistant").append(":\n").append(text).append("\n\n");
    }
}
