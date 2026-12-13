package javatinylm.client;

import javatinylm.engine.json.JsonException;
import javatinylm.engine.json.JsonObject;
import javafx.animation.KeyFrame;
import javafx.animation.Timeline;
import javafx.application.Platform;
import javafx.geometry.Pos;
import javafx.scene.Node;
import javafx.scene.canvas.Canvas;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.control.TextField;
import javafx.scene.layout.*;
import javafx.scene.paint.Color;
import javafx.scene.text.Font;
import javafx.scene.text.TextAlignment;
import javafx.util.Duration;

import java.util.ArrayDeque;
import java.util.Locale;
import java.util.concurrent.CompletableFuture;

final class ServerMonitor extends VBox {

    private final ChatClient client;
    private final TextField endpoint;
    private final Timeline timer;
    private final Label connection = label("Connecting", "connection");
    private final Label model = label("Local model", "model-name");
    private final Label speed = label("–", "throughput");
    private final Label total = label("", "subtle");
    private final Label slots = label("–", "measure");
    private final Label waiting = label("–", "measure");
    private final Label activeMemory = label("–", "measure");
    private final Label reuse = label("–", "measure");
    private final Label cache = label("–", "subtle");
    private final Label counts = label("", "subtle");
    private final ProgressBar occupancy = new ProgressBar(0);
    private final Canvas plot = new Canvas(300, 106);
    private record Reading(long time, double rate) { }
    private final ArrayDeque<Reading> rates = new ArrayDeque<>();
    private final VBox activity = new VBox(3);
    private CompletableFuture<JsonObject> pending;
    private long previousTime, previousTokens;
    private JsonObject last;
    private boolean closed;
    private boolean editing;

    ServerMonitor(ChatClient client, TextField endpoint) {
        this.client = client;
        this.endpoint = endpoint;
        getStyleClass().add("monitor");
        var graph = new StackPane(plot);
        graph.setMinWidth(0);
        plot.widthProperty().bind(graph.widthProperty());
        plot.widthProperty().addListener(o -> draw());
        var traffic = section("Throughput", row(speed, label("tok/s", "unit"), spring(), total), graph);
        var top = row(metric("Active", slots), metric("Waiting", waiting));
        var bottom = row(metric("Active KV", activeMemory), metric("Prompt reuse", reuse));
        occupancy.setMaxWidth(Double.MAX_VALUE);
        occupancy.setAccessibleText("Idle cache memory usage");
        var memory = section("Capacity", top, bottom, occupancy, cache);
        var requests = section("Requests", activity, counts);
        getChildren().addAll(traffic, memory, requests);
        counts.setWrapText(true);
        connection.setGraphic(new Region());
        connection.getGraphic().getStyleClass().add("light");
        timer = new Timeline(new KeyFrame(Duration.seconds(1), e -> poll()));
        timer.setCycleCount(Timeline.INDEFINITE);
        endpoint.textProperty().addListener(o -> {
            editing = endpoint.isFocused();
            reset("Connecting");
        });
        endpoint.setOnAction(e -> connect());
        endpoint.focusedProperty().addListener((o, was, focused) -> { if (!focused && editing) connect(); });
        timer.play();
        poll();
    }

    Label connection() { return connection; }
    Label model() { return model; }

    void close() {
        closed = true;
        timer.stop();
        if (pending != null) pending.cancel(true);
    }

    private static Label label(String text, String style) {
        var label = new Label(text);
        label.getStyleClass().add(style);
        return label;
    }

    private static Region spring() {
        var spring = new Region();
        HBox.setHgrow(spring, Priority.ALWAYS);
        return spring;
    }

    private static HBox row(Node... elements) {
        var row = new HBox(10, elements);
        row.setAlignment(Pos.CENTER_LEFT);
        return row;
    }

    private static VBox metric(String caption, Label value) {
        var result = new VBox(4, label(caption, "subtle"), value);
        HBox.setHgrow(result, Priority.ALWAYS);
        result.setPrefWidth(0);
        result.setMinWidth(0);
        return result;
    }

    private static VBox section(String name, Node... children) {
        var group = new VBox(12, label(name, "section-title"));
        group.getStyleClass().add("monitor-block");
        group.getChildren().addAll(children);
        group.setMinWidth(0);
        return group;
    }

    private void connect() {
        editing = false;
        poll();
    }

    private void poll() {
        String address = endpoint.getText();
        if (closed || editing || pending != null || address.isBlank()) return;
        try {
            pending = client.metrics(address);
        } catch (IllegalArgumentException ex) {
            reset("Offline");
            return;
        }
        pending.whenComplete((snapshot, error) -> Platform.runLater(() -> {
            pending = null;
            if (closed || !endpoint.getText().equals(address)) return;
            if (error != null) {
                reset("Offline");
                return;
            }
            try {
                var load = snapshot.getObject("load");
                long tokens = load.getLong("generated_tokens");
                long now = System.nanoTime();
                if (previousTime != 0 && tokens < previousTokens) reset("Connecting");
                if (previousTime != 0) {
                    rates.addLast(new Reading(now, (tokens - previousTokens) * 1e9 / (now - previousTime)));
                    while (now - rates.getFirst().time() > 30_000_000_000L) rates.removeFirst();
                }
                previousTokens = tokens;
                previousTime = now;
                last = snapshot;
                connection.setText("Online");
                connection.getStyleClass().setAll("connection", "online");
                model.setText(snapshot.getString("model") + "   /   CPU × " + snapshot.getInt("threads"));
                render();
            } catch (JsonException ex) {
                reset("Unavailable");
            }
        }));
    }

    private void reset(String status) {
        last = null;
        previousTime = 0;
        rates.clear();
        connection.setText(status);
        connection.getStyleClass().setAll("connection", "offline");
        model.setText("Local model");
        render();
    }

    private static String mib(long bytes) {
        return String.format(Locale.ROOT, "%.1f MiB", bytes / 1048576.0);
    }

    private void render() {
        draw();
        activity.getChildren().clear();
        if (last == null) {
            for (Label value : new Label[]{speed, slots, waiting, activeMemory, reuse, cache}) value.setText("–");
            occupancy.setProgress(0);
            counts.setText("");
            total.setText("");
            activity.getChildren().add(label("Waiting for server data", "subtle"));
            return;
        }
        var load = last.getObject("load");
        var idle = last.getObject("cache");
        speed.setText(rates.isEmpty() ? "–" : String.format(Locale.ROOT, "%.1f", rates.getLast().rate()));
        total.setText(load.getLong("generated_tokens") + " tokens");
        slots.setText(load.getInt("active") + " / " + load.getInt("slots"));
        waiting.setText(load.getInt("waiting") + " / " + load.getInt("queue_capacity"));
        activeMemory.setText(mib(load.getLong("active_cache_bytes")));
        long prompt = load.getLong("prompt_tokens");
        reuse.setText(prompt == 0 ? "–" : String.format(Locale.ROOT, "%.1f%%", load.getLong("reused_tokens") * 100.0 / prompt));
        long budget = idle.getLong("capacity_bytes"), bytes = idle.getLong("bytes");
        occupancy.setProgress(budget == 0 ? 0 : (double) bytes / budget);
        cache.setText("Idle KV   " + mib(bytes) + " / " + (budget >> 20) + " MiB   ·   " + idle.getInt("entries") + " saved");
        counts.setText(load.getLong("completed") + " done   ·   " + load.getLong("cancelled") + " stopped   ·   "
                + load.getLong("rejected") + " rejected   ·   " + load.getLong("failed") + " failed");
        var rows = load.getArray("requests").values();
        if (rows.isEmpty()) {
            activity.getChildren().add(label("No requests yet", "subtle"));
            return;
        }
        activity.getChildren().add(requestLine(true, "ID", "State", "Reuse", "Output", "Total"));
        for (var entry : rows) {
            var item = entry.asObject();
            String number = "#" + item.getLong("number");
            String phase = item.getString("phase");
            String reused = "" + item.getInt("reused_tokens");
            String output = "" + item.getInt("generated_tokens");
            String elapsed = seconds(item.getLong("elapsed_ms"));
            activity.getChildren().add(requestLine(false, number, phase, reused, output, elapsed));
        }
    }

    private static String seconds(long ms) {
        return String.format(Locale.ROOT, "%.1fs", ms / 1000.0);
    }

    private HBox requestLine(boolean header, String... cells) {
        var row = row();
        row.setSpacing(4);
        for (int i = 0; i < cells.length; i++) {
            String style = header ? "subtle" : i == 1 ? "state-" + cells[i] : "request-number";
            Label value = label(cells[i], style);
            value.setPrefWidth(i == 1 ? 65 : 28);
            value.setMinWidth(0);
            value.setMaxWidth(Double.MAX_VALUE);
            if (i >= 2) value.setAlignment(Pos.CENTER_RIGHT);
            HBox.setHgrow(value, Priority.ALWAYS);
            row.getChildren().add(value);
        }
        row.getStyleClass().add(header ? "request-titles" : "request-row");
        return row;
    }

    private void draw() {
        var g = plot.getGraphicsContext2D();
        double w = plot.getWidth(), base = plot.getHeight() - 22;
        if (w < 60) return;
        double peak = Math.max(2, Math.ceil(rates.stream().mapToDouble(Reading::rate).max().orElse(0) / 2) * 2);
        g.clearRect(0, 0, w, plot.getHeight());
        g.setFont(Font.font("Menlo", 11));
        g.setStroke(Color.web("#E2E8F1"));
        g.setLineWidth(1);
        g.setFill(Color.web("#596982"));
        g.setTextAlign(TextAlignment.LEFT);
        for (int i = 0; i <= 2; i++) {
            double y = 9 + (base - 9) * i / 2;
            g.strokeLine(27, y, w, y);
            g.fillText(String.valueOf((int) peak * (2 - i) / 2), 0, y + 4);
        }
        g.fillText("30s ago", 27, base + 18);
        g.setTextAlign(TextAlignment.RIGHT);
        g.fillText("Now", w, base + 18);
        if (rates.isEmpty()) return;
        double lastY = base;
        g.beginPath();
        for (Reading point : rates) {
            double x = w - 1 - (w - 28) * (previousTime - point.time()) / 30_000_000_000.0;
            lastY = base - (base - 9) * point.rate() / peak;
            if (point == rates.getFirst()) g.moveTo(x, lastY);
            else g.lineTo(x, lastY);
        }
        Color line = Color.web("#3666E5");
        g.setLineWidth(2);
        g.setStroke(line);
        g.stroke();
        g.lineTo(w, base);
        g.lineTo(w - 1 - (w - 28) * (previousTime - rates.getFirst().time()) / 30_000_000_000.0, base);
        g.closePath();
        g.setFill(line.deriveColor(0, 1, 1, 0.12));
        g.fill();
        g.setFill(line);
        g.fillOval(w - 6, lastY - 3, 6, 6);
    }
}
