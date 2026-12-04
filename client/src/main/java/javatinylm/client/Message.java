package javatinylm.client;

import java.util.Objects;

/** One chat message as sent to the server; the content is the exact API text. */
record Message(String role, String content) {
    Message {
        Objects.requireNonNull(role);
        Objects.requireNonNull(content);
    }
}
