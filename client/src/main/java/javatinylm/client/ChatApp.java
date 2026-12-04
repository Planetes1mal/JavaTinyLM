package javatinylm.client;

import javafx.application.Application;
import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.control.TextArea;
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
    private final TextArea transcript = new TextArea();
    private final TextArea input = new TextArea();
    private final Button send = new Button("Send");
    private final Label status = new Label();
    private final ChatState state = new ChatState();

    public static void main(String[] args) {
        launch(args);
    }

    @Override
    public void start(Stage stage) {
        transcript.setEditable(false);
        transcript.setWrapText(true);
        input.setWrapText(true);
        input.setPrefRowCount(3);
        input.setPromptText("Ask a question.");
        input.textProperty().addListener((observable, before, after) -> render());
        send.setOnAction(action -> send());
        VBox.setVgrow(transcript, Priority.ALWAYS);
        var root = new VBox(8, transcript, input, send, status);
        root.setPadding(new Insets(12));
        render();
        stage.setTitle("JavaTinyLM chat");
        stage.setScene(new Scene(root, 720, 640));
        stage.show();
        input.requestFocus();
    }

    private void send() {
        String prompt = input.getText().strip();
        if (prompt.isEmpty() || state.streaming()) return;
        var messages = state.send(prompt);
        input.clear();
        render();
        client.start(messages, MAX_NEW_TOKENS, event -> Platform.runLater(() -> {
            state.apply(event);
            render();
        }));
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
        status.setText(state.status());
        send.setDisable(state.streaming() || input.getText().isBlank());
    }
}
