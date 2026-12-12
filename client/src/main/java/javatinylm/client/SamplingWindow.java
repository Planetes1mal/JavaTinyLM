package javatinylm.client;

import javafx.geometry.Pos;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.control.OverrunStyle;
import javafx.scene.control.Slider;
import javafx.scene.control.TextField;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.stage.Screen;
import javafx.stage.Stage;
import javafx.stage.Window;

import java.util.ArrayList;
import java.util.List;

final class SamplingWindow {
    private final TextField temperature = new TextField("0");
    private final TextField topK = new TextField("0");
    private final TextField topP = new TextField("1");
    private final TextField seed = new TextField("0");
    private final TextField maxTokens;
    private final Label hint = new Label();
    private final Label step = new Label();
    private final Label prefix = new Label();
    private final Label picked = new Label();
    private final Label summary = new Label();
    private final Slider slider = new Slider(1, 1, 1);
    private final Button back = new Button("‹");
    private final Button next = new Button("›");
    private final Button latest = new Button("Latest");
    private final CandidateChart chart = new CandidateChart();
    private final List<ChatEvent.Token> tokens = new ArrayList<>();
    private final VBox controls;
    private final VBox root;
    private final String title;
    private Stage window;
    private boolean following = true;
    private boolean greedy;
    private int index;

    SamplingWindow(String paneName, int limit) {
        title = (paneName == null ? "JavaTinyLM" : paneName) + " — Sampling";
        maxTokens = new TextField(Integer.toString(limit));
        var greedy = new Button("Greedy");
        var sample = new Button("Sample");
        greedy.setOnAction(e -> preset("0", "0", "1"));
        sample.setOnAction(e -> preset("0.7", "20", "0.8"));
        var name = heading("Sampling");
        var presets = line(name, spacer(), greedy, sample);
        var fields = line(field("Temperature", temperature), field("Top-K", topK), field("Top-P", topP),
                field("Seed", seed), field("Max tokens", maxTokens));
        hint.getStyleClass().add("sampling-note");
        controls = new VBox(12, presets, fields, hint);
        for (TextField input : List.of(temperature, topK, topP, seed, maxTokens)) {
            input.textProperty().addListener((obs, old, value) -> settings());
        }
        settings();

        prefix.setTextOverrun(OverrunStyle.LEADING_ELLIPSIS);
        prefix.getStyleClass().add("token-prefix");
        picked.getStyleClass().add("token-picked");
        picked.setMaxWidth(185);
        picked.setMinWidth(Region.USE_PREF_SIZE);
        var context = line(prefix, picked);
        context.getStyleClass().add("token-context");
        step.getStyleClass().add("step-number");
        slider.setBlockIncrement(1);
        slider.setMaxWidth(Double.MAX_VALUE);
        HBox.setHgrow(slider, Priority.ALWAYS);
        slider.valueProperty().addListener((o, old, n) -> select((int) Math.round(n.doubleValue()) - 1));
        back.setOnAction(e -> select(index - 1));
        next.setOnAction(e -> select(index + 1));
        latest.setOnAction(e -> select(tokens.size() - 1));
        var timeline = line(back, next, step, slider, latest);
        summary.getStyleClass().add("sampling-note");
        var candidates = new VBox(10, heading("Next token"), context, chart, timeline, summary);
        candidates.getStyleClass().add("candidate-section");
        root = new VBox(controls, candidates);
        root.getStyleClass().addAll("app", "sampling-window");
        draw();
    }

    private static Label heading(String text) {
        var label = new Label(text);
        label.getStyleClass().add("sampling-title");
        return label;
    }

    private static HBox line(javafx.scene.Node... items) {
        var row = new HBox(8, items);
        row.setAlignment(Pos.CENTER_LEFT);
        return row;
    }

    private static Region spacer() {
        var spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);
        return spacer;
    }

    private static VBox field(String caption, TextField input) {
        input.setPrefColumnCount(7);
        input.setAccessibleText(caption);
        var label = new Label(caption);
        label.setLabelFor(input);
        var column = new VBox(5, label, input);
        HBox.setHgrow(column, Priority.ALWAYS);
        return column;
    }

    private void preset(String t, String k, String p) {
        temperature.setText(t);
        topK.setText(k);
        topP.setText(p);
    }

    SamplingSettings settings() {
        try {
            var settings = new SamplingSettings(Double.parseDouble(temperature.getText().strip()),
                    Integer.parseInt(topK.getText().strip()), Double.parseDouble(topP.getText().strip()),
                    Long.parseLong(seed.getText().strip()), Integer.parseInt(maxTokens.getText().strip()));
            hint.getStyleClass().remove("invalid");
            hint.setText(settings.temperature() == 0 ? "Greedy picks the highest score. Top-K, Top-P and seed are inactive."
                    : "Applies to your next message. Top-K 0 and Top-P 1 turn off the filters.");
            return settings;
        } catch (IllegalArgumentException ex) {
            if (!hint.getStyleClass().contains("invalid")) hint.getStyleClass().add("invalid");
            hint.setText(ex instanceof NumberFormatException ? "Use numbers. Top-K, seed and max tokens must be integers." : ex.getMessage());
            return null;
        }
    }

    void show(Window owner) {
        if (window == null) {
            window = new Stage();
            window.initOwner(owner);
            window.setTitle(title);
            window.setResizable(false);
            var scene = new Scene(root);
            scene.getStylesheets().add(ChatApp.class.getResource("chat.css").toExternalForm());
            window.setScene(scene);
            window.sizeToScene();
            var bounds = Screen.getScreensForRectangle(owner.getX(), owner.getY(), owner.getWidth(), owner.getHeight())
                    .getFirst().getVisualBounds();
            double x = owner.getX() + owner.getWidth() + 8;
            if (x + window.getWidth() > bounds.getMaxX()) x = owner.getX() - window.getWidth() - 8;
            window.setX(Math.max(bounds.getMinX(), x));
            window.setY(Math.max(bounds.getMinY(), Math.min(owner.getY(), bounds.getMaxY() - window.getHeight())));
        }
        window.show();
        window.toFront();
        draw();
    }

    void begin(SamplingSettings settings) {
        tokens.clear();
        index = 0;
        following = true;
        slider.setMax(1);
        slider.setValue(1);
        controls.setDisable(true);
        greedy = settings.temperature() == 0;
        summary.setText(greedy ? "Greedy  ·  The highest model probability wins."
                : "T " + settings.temperature() + "    Top-K " + settings.topK() + "    Top-P " + settings.topP()
                + "    Seed " + settings.seed());
        draw();
    }

    void end() {
        controls.setDisable(false);
        draw();
    }

    void accept(ChatEvent.Token token) {
        if (token.candidates().isEmpty()) return;
        tokens.add(token);
        slider.setMax(tokens.size());
        select(following ? tokens.size() - 1 : index);
    }

    private void select(int position) {
        if (position < 0 || position >= tokens.size()) return;
        index = position;
        following = index == tokens.size() - 1;
        if (!slider.isValueChanging() && slider.getValue() != index + 1) slider.setValue(index + 1);
        if (window != null && window.isShowing()) draw();
    }

    private void draw() {
        boolean empty = tokens.isEmpty();
        step.setText(empty ? "0 / 0" : (index + 1) + " / " + tokens.size());
        back.setDisable(index <= 0);
        next.setDisable(following);
        latest.setDisable(following);
        slider.setDisable(tokens.size() < 2);
        prefix.setText(empty ? "No tokens yet" : "Start of reply");
        picked.setVisible(!empty);
        if (empty) {
            chart.draw(null, "", greedy);
            return;
        }
        var token = tokens.get(index);
        var context = new StringBuilder();
        for (int i = Math.max(0, index - 24); i < index; i++) context.append(tokens.get(i).text());
        if (!context.isEmpty()) prefix.setText(context.toString().replace('\n', ' '));
        picked.setText(selectedPiece(token));
        chart.draw(token, index == 0 ? "Start" : selectedPiece(tokens.get(index - 1)), greedy);
    }

    private String selectedPiece(ChatEvent.Token token) {
        return token.candidates().stream().filter(c -> c.id() == token.tokenId())
                .map(c -> CandidateChart.piece(c.text())).findFirst().orElse(token.text());
    }
}
