package javatinylm.client;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import javafx.application.Application;
import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.geometry.Orientation;
import javafx.geometry.Rectangle2D;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.control.Separator;
import javafx.scene.control.TextArea;
import javafx.scene.control.TextField;
import javafx.scene.input.KeyCode;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.VBox;
import javafx.stage.Screen;
import javafx.stage.Stage;

/**
 * The chat window. Only the JavaFX application thread touches controls and the state field;
 * background SSE events reach it through Platform.runLater.
 */
public final class ChatApp extends Application {
    private static final int MAX_NEW_TOKENS = envInt("JAVATINYLM_MAX_NEW_TOKENS", 256, 1, 1024);

    private final List<ChatPane> panes = new ArrayList<>();

    public static void main(String[] args) {
        launch(args);
    }

    @Override
    public void start(Stage stage) {
        boolean dual = "1".equals(System.getenv("JAVATINYLM_DUAL_WINDOW"))
                || "true".equalsIgnoreCase(System.getenv("JAVATINYLM_DUAL_WINDOW"));
        Screen screen = pickScreen(System.getenv("JAVATINYLM_TARGET_SCREEN"));
        Rectangle2D bounds = screen.getVisualBounds();

        if (dual) {
            ChatPane paneA = new ChatPane("Window A", System.getenv("JAVATINYLM_PROMPT_A"));
            ChatPane paneB = new ChatPane("Window B", System.getenv("JAVATINYLM_PROMPT_B"));
            panes.add(paneA);
            panes.add(paneB);

            VBox left = paneA.root();
            VBox right = paneB.root();
            HBox.setHgrow(left, Priority.ALWAYS);
            HBox.setHgrow(right, Priority.ALWAYS);
            left.setMaxWidth(Double.MAX_VALUE);
            right.setMaxWidth(Double.MAX_VALUE);

            var separator = new Separator(Orientation.VERTICAL);
            var root = new HBox(0, left, separator, right);
            root.setFillHeight(true);

            double width = Math.min(bounds.getWidth() - 28, Math.max(1080, bounds.getWidth() * 0.94));
            double height = Math.min(bounds.getHeight() - 28, Math.max(640, bounds.getHeight() * 0.90));
            String title = System.getenv("JAVATINYLM_WINDOW_TITLE");
            stage.setTitle(title != null && !title.isBlank() ? title : "JavaTinyLM chat — Window A & Window B");
            stage.setScene(new Scene(root, width, height));
            stage.setX(bounds.getMinX() + (bounds.getWidth() - width) / 2);
            stage.setY(bounds.getMinY() + (bounds.getHeight() - height) / 2);
            stage.show();
            paneA.focusInput();
            return;
        }

        ChatPane single = new ChatPane(null, System.getenv("JAVATINYLM_INITIAL_PROMPT"));
        panes.add(single);
        String title = System.getenv("JAVATINYLM_WINDOW_TITLE");
        stage.setTitle(title != null && !title.isBlank() ? title : "JavaTinyLM chat");
        String side = System.getenv("JAVATINYLM_WINDOW_SIDE");
        if ("left".equalsIgnoreCase(side) || "right".equalsIgnoreCase(side)) {
            double gap = 12;
            double width = Math.max(480, (bounds.getWidth() - gap * 3) / 2);
            double height = Math.max(520, bounds.getHeight() - gap * 2);
            stage.setX("left".equalsIgnoreCase(side) ? bounds.getMinX() + gap : bounds.getMinX() + gap * 2 + width);
            stage.setY(bounds.getMinY() + gap);
            stage.setScene(new Scene(single.root(), width, height));
        } else {
            stage.setScene(new Scene(single.root(), 720, 640));
        }
        stage.show();
        single.focusInput();
    }

    /** Closing the window cancels all running requests, waiting at most one second each for DELETE. */
    @Override
    public void stop() {
        for (ChatPane pane : panes) {
            pane.close();
        }
    }

    private static Screen pickScreen(String target) {
        Screen primary = Screen.getPrimary();
        if (!"external".equalsIgnoreCase(target)) {
            return primary;
        }
        for (Screen candidate : Screen.getScreens()) {
            if (!candidate.equals(primary)) {
                return candidate;
            }
        }
        return primary;
    }

    private static int envInt(String name, int fallback, int min, int max) {
        String raw = System.getenv(name);
        if (raw == null || raw.isBlank()) {
            return fallback;
        }
        try {
            return Math.max(min, Math.min(max, Integer.parseInt(raw.strip())));
        } catch (NumberFormatException ignored) {
            return fallback;
        }
    }

    /** One independent chat client pane with its own HTTP/SSE session, state, and controls. */
    private static final class ChatPane {
        private final ChatClient client = new ChatClient();
        private final TextField endpoint = new TextField(
                System.getenv().getOrDefault("JAVATINYLM_ENDPOINT", "http://127.0.0.1:8080"));
        private final TextArea transcript = new TextArea();
        private final TextArea input = new TextArea();
        private final Button send = new Button("Send");
        private final Button stop = new Button("Stop");
        private final Label stats = new Label();
        private final Label status = new Label();
        private final VBox root;
        private ChatState state = ChatState.empty();
        private ChatClient.Call call;

        ChatPane(String heading, String initialPrompt) {
            transcript.setEditable(false);
            transcript.setWrapText(true);
            input.setWrapText(true);
            input.setPrefRowCount(3);
            input.setPromptText("Ask a question. Press Send or Cmd/Ctrl+Enter.");
            input.textProperty().addListener((observable, before, after) -> render());
            input.setOnKeyPressed(key -> {
                if (key.getCode() == KeyCode.ENTER && key.isShortcutDown()) {
                    send();
                    key.consume();
                }
            });
            send.setOnAction(action -> send());
            stop.setOnAction(action -> stopGeneration());
            HBox.setHgrow(endpoint, Priority.ALWAYS);
            VBox.setVgrow(transcript, Priority.ALWAYS);

            var box = new VBox(8);
            if (heading != null && !heading.isBlank()) {
                var header = new Label(heading);
                header.setStyle("-fx-font-size: 15px; -fx-font-weight: bold; -fx-text-fill: #1F3F7A;");
                box.getChildren().add(header);
            }
            box.getChildren().addAll(
                    new HBox(8, new Label("Server"), endpoint),
                    transcript,
                    input,
                    new HBox(8, send, stop, stats),
                    status);
            box.setPadding(new Insets(12));
            this.root = box;

            if (initialPrompt != null && !initialPrompt.isBlank()) {
                input.setText(initialPrompt);
            }
            render();
        }

        VBox root() {
            return root;
        }

        void focusInput() {
            input.requestFocus();
        }

        void close() {
            if (call != null) {
                call.stop().completeOnTimeout(null, 1, TimeUnit.SECONDS).join();
            }
        }

        private void send() {
            String prompt = input.getText().strip();
            if (prompt.isEmpty() || state.streaming()) {
                return;
            }
            state = state.send(prompt);
            input.clear();
            long generation = state.generation();
            try {
                call = client.start(endpoint.getText(), state.requestMessages(), MAX_NEW_TOKENS,
                        event -> Platform.runLater(() -> apply(generation, event)));
            } catch (IllegalArgumentException exception) {
                apply(generation, new ChatEvent.Failure("Invalid endpoint: " + exception.getMessage()));
                return;
            }
            render();
        }

        private void stopGeneration() {
            if (call != null) {
                call.stop();
            }
            update(state.stop());
        }

        private void apply(long generation, ChatEvent event) {
            update(state.apply(generation, event));
        }

        private void update(ChatState next) {
            if (next == state) {
                return;
            }
            state = next;
            if (!state.streaming()) {
                call = null;
                if (state.unsent() != null && input.getText().isBlank()) {
                    input.setText(state.unsent());
                }
            }
            render();
        }

        private void render() {
            String text = state.transcript();
            String shown = transcript.getText();
            if (!text.equals(shown)) {
                if (text.startsWith(shown)) {
                    transcript.appendText(text.substring(shown.length()));
                } else {
                    transcript.setText(text);
                }
                transcript.setScrollTop(Double.MAX_VALUE);
            }
            stats.setText(state.statsLine());
            status.setText(state.notice().text());
            status.setStyle(state.notice().error() ? "-fx-text-fill: #b00020;" : "");
            send.setDisable(state.streaming() || input.getText().isBlank());
            stop.setDisable(!state.streaming());
            endpoint.setDisable(state.streaming());
        }
    }
}
