package javatinylm.client;

import java.util.Objects;

record Message(String role, String content) {
    Message {
        Objects.requireNonNull(role);
        Objects.requireNonNull(content);
    }
}
