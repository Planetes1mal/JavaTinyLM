package javatinylm.client;

import java.util.concurrent.TimeUnit;
import javafx.application.Application;
import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.control.TextArea;
import javafx.scene.control.TextField;
import javafx.scene.input.KeyCode;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.VBox;
import javafx.stage.Stage;

/**
 * The chat window. Only the JavaFX application thread touches controls and the state field;
 * background SSE events reach it through Platform.runLater.
 */
public final class ChatApp extends Application {
    private static final int MAX_NEW_TOKENS = 256;

    private final ChatClient client = new ChatClient();
    private final TextField endpoint = new TextField(
            System.getenv().getOrDefault("JAVATINYLM_ENDPOINT", "http://127.0.0.1:8080"));
    private final TextArea transcript = new TextArea();
    private final TextArea input = new TextArea();
    private final Button send = new Button("Send");
    private final Button stop = new Button("Stop");
    private final Label stats = new Label();
    private final Label status = new Label();
    private ChatState state = ChatState.empty();
    private ChatClient.Call call;

    public static void main(String[] args) {
        launch(args);
    }

    @Override
    public void start(Stage stage) {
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
        var root = new VBox(8,
                new HBox(8, new Label("Server"), endpoint),
                transcript,
                input,
                new HBox(8, send, stop, stats),
                status);
        root.setPadding(new Insets(12));
        render();
        stage.setTitle("JavaTinyLM chat");
        stage.setScene(new Scene(root, 720, 640));
        stage.show();
        input.requestFocus();
    }

    /** Closing the window cancels a running request, waiting at most one second for the DELETE. */
    @Override
    public void stop() {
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
