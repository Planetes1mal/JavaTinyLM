package javatinylm.client;

/** Incremental text/event-stream parser: feed it lines, and it returns a record at each blank line. */
final class SseParser {
    /** One dispatched record; multi-line data is joined with newlines. */
    record Record(String event, String data) { }

    private String event = "";
    private final StringBuilder data = new StringBuilder();
    private boolean hasData;

    /** Consumes one line without its terminator; returns a record when a blank line completes one. */
    Record line(String line) {
        if (line.isEmpty()) {
            Record record = hasData ? new Record(event.isEmpty() ? "message" : event, data.toString()) : null;
            event = "";
            data.setLength(0);
            hasData = false;
            return record;
        }
        if (line.startsWith(":")) {
            return null;
        }
        int colon = line.indexOf(':');
        String field = colon < 0 ? line : line.substring(0, colon);
        String value = colon < 0 ? "" : line.substring(colon + 1);
        if (value.startsWith(" ")) {
            value = value.substring(1);
        }
        switch (field) {
            case "event" -> event = value;
            case "data" -> {
                if (hasData) {
                    data.append('\n');
                }
                data.append(value);
                hasData = true;
            }
            default -> { }
        }
        return null;
    }
}
