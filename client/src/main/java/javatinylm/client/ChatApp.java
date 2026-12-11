package javatinylm.client;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import javafx.animation.PauseTransition;
import javafx.application.Application;
import javafx.application.Platform;
import javafx.geometry.Orientation;
import javafx.geometry.Pos;
import javafx.geometry.Rectangle2D;
import javafx.scene.Parent;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.Separator;
import javafx.scene.control.TextArea;
import javafx.scene.control.TextField;
import javafx.scene.input.Clipboard;
import javafx.scene.input.ClipboardContent;
import javafx.scene.input.KeyCode;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.StackPane;
import javafx.scene.layout.VBox;
import javafx.scene.shape.SVGPath;
import javafx.stage.Screen;
import javafx.stage.Stage;
import javafx.util.Duration;

/**
 * The chat window. Only the JavaFX application thread touches controls and the state field;
 * background SSE events reach it through Platform.runLater. The look lives in chat.css.
 */
public final class ChatApp extends Application {
    private static final int MAX_NEW_TOKENS = envInt("JAVATINYLM_MAX_NEW_TOKENS", 256, 1, 1024);
    private static final String SEND_HINT =
            (System.getProperty("os.name", "").startsWith("Mac") ? "⌘↩" : "Ctrl+Enter") + " to send";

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
        stage.setMinWidth(520);
        stage.setMinHeight(520);

        if (dual) {
            ChatPane paneA = new ChatPane("Window A", "accent-a", System.getenv("JAVATINYLM_PROMPT_A"));
            ChatPane paneB = new ChatPane("Window B", "accent-b", System.getenv("JAVATINYLM_PROMPT_B"));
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
            stage.setScene(styledScene(root, width, height));
            stage.setX(bounds.getMinX() + (bounds.getWidth() - width) / 2);
            stage.setY(bounds.getMinY() + (bounds.getHeight() - height) / 2);
            stage.show();
            paneA.focusInput();
            return;
        }

        ChatPane single = new ChatPane(null, "accent-a", System.getenv("JAVATINYLM_INITIAL_PROMPT"));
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
            stage.setScene(styledScene(single.root(), width, height));
        } else {
            stage.setScene(styledScene(single.root(), 720, 680));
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

    private static Scene styledScene(Parent root, double width, double height) {
        root.getStyleClass().add("app");
        var scene = new Scene(root, width, height);
        scene.getStylesheets().add(ChatApp.class.getResource("chat.css").toExternalForm());
        return scene;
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

    /** The request phase that colors the status badge and the pending bubble. */
    private static String phaseClass(ChatState state) {
        if (state.notice().error()) {
            return "phase-error";
        }
        if (!state.streaming()) {
            return "phase-idle";
        }
        if (state.queued()) {
            return "phase-queued";
        }
        boolean firstToken = state.stats() != null && state.stats().firstTokenMs() != null;
        return firstToken ? "phase-generating" : "phase-waiting";
    }

    private static void setPhase(Region node, String phase) {
        node.getStyleClass().removeIf(styleClass -> styleClass.startsWith("phase-"));
        node.getStyleClass().add(phase);
    }

    /**
     * One independent chat client pane with its own HTTP/SSE session, state, and controls: a header with the
     * server field and status badge, four stat tiles, the message bubbles, and the composer.
     */
    private static final class ChatPane {
        private static final String COPY_ICON = "M5 1h7.5A1.5 1.5 0 0 1 14 2.5V10h-1.5V2.5H5z"
                + "M3 4h6.5A1.5 1.5 0 0 1 11 5.5v7A1.5 1.5 0 0 1 9.5 14H3a1.5 1.5 0 0 1-1.5-1.5v-7A1.5 1.5 0 0 1 3 4z"
                + "m0 1.5v7h6.5v-7z";

        private final ChatClient client = new ChatClient();
        private final TextField endpoint = new TextField(
                System.getenv().getOrDefault("JAVATINYLM_ENDPOINT", "http://127.0.0.1:8080"));
        private final Label status = new Label();
        private final Label firstToken = new Label();
        private final Label rate = new Label();
        private final Label queue = new Label();
        private final Label tokens = new Label();
        private final VBox messages = new VBox(14);
        private final ScrollPane scroll = new ScrollPane(messages);
        private final Label empty = new Label("Ask the model anything.\nReplies stream in token by token.");
        private final TextArea input = new TextArea();
        private final Button send = new Button("Send");
        private final Button stop = new Button("Stop");
        private final List<Row> rows = new ArrayList<>();
        private final VBox root;
        private ChatState state = ChatState.empty();
        private ChatClient.Call call;
        /** True while the view sits at the bottom, so new text keeps it there; scrolling up turns it off. */
        private boolean followBottom = true;
        private boolean adjustingScroll;
        /** The message height the scroll position was last settled for; other heights mean a layout change. */
        private double settledHeight;

        /**
         * One message on screen. The bubble is a Label for your messages and pending replies, and a VBox of
         * rendered Markdown for replies; copy is null for a pending reply.
         */
        private static final class Row {
            private final String role;
            private final Region bubble;
            private Button copy;
            private String text = "";

            Row(String role, Region bubble) {
                this.role = role;
                this.bubble = bubble;
            }
        }

        ChatPane(String heading, String accent, String initialPrompt) {
            input.setWrapText(true);
            input.setPrefRowCount(2);
            input.setPromptText("Ask a question");
            input.getStyleClass().add("composer-input");
            input.textProperty().addListener((observable, before, after) -> render());
            input.setOnKeyPressed(key -> {
                if (key.getCode() == KeyCode.ENTER && key.isShortcutDown()) {
                    send();
                    key.consume();
                }
            });
            send.setOnAction(action -> send());
            stop.setOnAction(action -> stopGeneration());
            send.getStyleClass().add("primary");
            stop.getStyleClass().add("secondary");
            endpoint.getStyleClass().add("endpoint");

            var dot = new Region();
            dot.getStyleClass().add("dot");
            status.setGraphic(dot);
            status.getStyleClass().add("badge");
            for (Region control : List.of(send, stop, status)) {
                control.setMinWidth(Region.USE_PREF_SIZE);
            }

            var title = new Label(heading != null && !heading.isBlank() ? heading : "JavaTinyLM");
            title.getStyleClass().add("title");
            var titleSpacer = new Region();
            HBox.setHgrow(titleSpacer, Priority.ALWAYS);
            var titleRow = new HBox(10, title, titleSpacer, status);
            titleRow.setAlignment(Pos.CENTER_LEFT);
            var serverLabel = new Label("Server");
            serverLabel.getStyleClass().add("field-label");
            HBox.setHgrow(endpoint, Priority.ALWAYS);
            var serverRow = new HBox(8, serverLabel, endpoint);
            serverRow.setAlignment(Pos.CENTER_LEFT);
            var header = new VBox(10, titleRow, serverRow);
            header.getStyleClass().add("header");

            var tiles = new HBox(10, tile("FIRST TOKEN", firstToken), tile("RATE", rate),
                    tile("QUEUE", queue), tile("TOKENS", tokens));

            messages.getStyleClass().add("messages");
            scroll.setFitToWidth(true);
            scroll.setHbarPolicy(ScrollPane.ScrollBarPolicy.NEVER);
            scroll.getStyleClass().add("message-scroll");
            // ScrollPane itself moves vvalue when the content grows, to keep the top line in place; only a
            // change while the height is settled comes from the user.
            scroll.vvalueProperty().addListener((observable, before, after) -> {
                if (!adjustingScroll && messages.getHeight() == settledHeight) {
                    followBottom = atBottom();
                }
            });
            messages.heightProperty().addListener((observable, before, after) -> {
                pinToBottom();
                Platform.runLater(() -> {
                    settledHeight = messages.getHeight();
                    pinToBottom();
                });
            });
            empty.getStyleClass().add("empty");
            empty.setMouseTransparent(true);
            var conversation = new StackPane(scroll, empty);
            VBox.setVgrow(conversation, Priority.ALWAYS);

            var hint = new Label(SEND_HINT);
            hint.getStyleClass().add("hint");
            var actionSpacer = new Region();
            HBox.setHgrow(actionSpacer, Priority.ALWAYS);
            var actions = new HBox(8, hint, actionSpacer, stop, send);
            actions.setAlignment(Pos.CENTER_LEFT);
            var composer = new VBox(6, input, actions);
            composer.getStyleClass().add("composer");

            var body = new VBox(12, tiles, conversation, composer);
            body.getStyleClass().add("body");
            VBox.setVgrow(body, Priority.ALWAYS);
            this.root = new VBox(header, body);
            root.getStyleClass().addAll("pane", accent);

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

        private static VBox tile(String caption, Label value) {
            var name = new Label(caption);
            name.getStyleClass().add("tile-caption");
            value.getStyleClass().add("tile-value");
            var tile = new VBox(2, name, value);
            tile.getStyleClass().add("tile");
            tile.setMaxWidth(Double.MAX_VALUE);
            HBox.setHgrow(tile, Priority.ALWAYS);
            return tile;
        }

        private void send() {
            String prompt = input.getText().strip();
            if (prompt.isEmpty() || state.streaming()) {
                return;
            }
            state = state.send(prompt);
            followBottom = true;
            input.clear();
            input.requestFocus();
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
            // The Stop button is disabled now; without this, focus would jump to the Server field.
            input.requestFocus();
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
            renderMessages();
            var stats = state.statsText();
            firstToken.setText(stats.firstToken());
            rate.setText(stats.rate());
            queue.setText(stats.queue());
            tokens.setText(stats.tokens());
            queue.getStyleClass().remove("hot");
            if (state.queued()) {
                queue.getStyleClass().add("hot");
            }
            status.setText(state.notice().text());
            setPhase(status, phaseClass(state));
            send.setDisable(state.streaming() || input.getText().isBlank());
            stop.setDisable(!state.streaming());
            endpoint.setDisable(state.streaming());
        }

        /** Rebuilds the bubbles when the list of roles changes; otherwise only updates changed text. */
        private void renderMessages() {
            List<ChatState.Shown> shown = state.shown();
            boolean sameRoles = shown.size() == rows.size();
            for (int i = 0; sameRoles && i < shown.size(); i++) {
                sameRoles = shown.get(i).role().equals(rows.get(i).role);
            }
            if (!sameRoles) {
                messages.getChildren().clear();
                rows.clear();
                for (ChatState.Shown message : shown) {
                    addRow(message.role());
                }
            }
            for (int i = 0; i < shown.size(); i++) {
                ChatState.Shown message = shown.get(i);
                Row row = rows.get(i);
                if (!row.text.equals(message.text())) {
                    row.text = message.text();
                    if (row.bubble instanceof Label label) {
                        label.setText(message.text());
                    } else {
                        ((VBox) row.bubble).getChildren().setAll(MarkdownView.render(message.text()));
                    }
                }
                if (row.copy != null) {
                    row.copy.setVisible(!message.live());
                } else {
                    setPhase(row.bubble, phaseClass(state));
                }
            }
            empty.setVisible(shown.isEmpty());
        }

        private void addRow(String role) {
            Region bubble;
            if (role.equals("assistant")) {
                bubble = new VBox(6);
            } else {
                var label = new Label();
                label.setWrapText(true);
                bubble = label;
            }
            bubble.setMinHeight(Region.USE_PREF_SIZE);
            bubble.getStyleClass().addAll("bubble", role);
            bubble.maxWidthProperty().bind(scroll.widthProperty().multiply(role.equals("user") ? 0.72 : 0.86));
            var row = new Row(role, bubble);
            if (!role.equals("pending")) {
                row.copy = copyButton(row);
            }

            if (role.equals("user")) {
                // Your own message: the copy button sits to the left and shows on hover.
                var line = new HBox(6, row.copy, bubble);
                line.setAlignment(Pos.BOTTOM_RIGHT);
                line.getStyleClass().add("user-row");
                messages.getChildren().add(line);
            } else {
                var who = new Label("Assistant");
                who.getStyleClass().add("who");
                var column = new VBox(4, who, bubble);
                column.setFillWidth(false);
                if (row.copy != null) {
                    column.getChildren().add(row.copy);
                }
                messages.getChildren().add(column);
            }
            rows.add(row);
        }

        private boolean atBottom() {
            return scroll.getVvalue() >= scroll.getVmax() - 0.002
                    || messages.getHeight() <= scroll.getViewportBounds().getHeight();
        }

        /** Keeps the view at the bottom while it was there; otherwise ScrollPane keeps your place. */
        private void pinToBottom() {
            if (followBottom) {
                adjustingScroll = true;
                scroll.setVvalue(scroll.getVmax());
                adjustingScroll = false;
            }
        }

        /** A small button under a bubble that puts the message's raw text, Markdown included, on the clipboard. */
        private static Button copyButton(Row row) {
            var icon = new SVGPath();
            icon.setContent(COPY_ICON);
            icon.getStyleClass().add("copy-icon");
            var copy = new Button("Copy", icon);
            copy.getStyleClass().add("copy");
            copy.setFocusTraversable(false);
            var reset = new PauseTransition(Duration.seconds(1.5));
            reset.setOnFinished(finished -> copy.setText("Copy"));
            copy.setOnAction(action -> {
                var content = new ClipboardContent();
                content.putString(row.text);
                Clipboard.getSystemClipboard().setContent(content);
                copy.setText("Copied");
                reset.playFromStart();
            });
            return copy;
        }
    }
}
