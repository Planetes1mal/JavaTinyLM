package javatinylm.client;

import java.util.Locale;
import java.util.regex.Pattern;
import javafx.geometry.Pos;
import javafx.scene.control.Label;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.scene.text.Text;
import javafx.scene.text.TextFlow;

final class CodeBlockView {
    private static final Pattern JAVA = Pattern.compile(
            "(?<note>[/][/][^\\n]*|[/][*][\\s\\S]*?(?:[*][/]|$))"
            + "|(?<literal>\"(?:[^\"\\\\\\n]|\\\\.)*+\"|'(?:[^'\\\\\\n]|\\\\.)*+')"
            + "|(?<keyword>\\b(?:abstract|boolean|break|byte|case|catch|char|class|continue|default|do|double|else|enum"
            + "|extends|false|final|finally|float|for|if|implements|import|instanceof|int|interface|long|new|null|package"
            + "|private|protected|public|record|return|short|static|super|switch|this|throw|throws|true|try|var|void|while)\\b)"
            + "|(?<type>\\b[A-Z]\\w*)|(?<number>\\b\\d+(?:\\.\\d+)?\\b)");

    private CodeBlockView() { }

    static VBox create(String info, String literal) {
        String language = info == null ? "" : info.strip().split("\\s+", 2)[0];
        var caption = new Label(language.isBlank() ? "Code" : language.toLowerCase(Locale.ROOT));
        caption.getStyleClass().add("md-language");
        var gap = new Region();
        HBox.setHgrow(gap, Priority.ALWAYS);
        var copy = new CopyButton("Copy code", () -> literal);
        var header = new HBox(8, caption, gap, copy);
        header.setAlignment(Pos.CENTER_LEFT);
        header.getStyleClass().add("md-code-header");
        String code = literal.endsWith("\n") ? literal.substring(0, literal.length() - 1) : literal;
        var text = format(language, code);
        text.setMinWidth(Region.USE_PREF_SIZE);
        text.getStyleClass().add("md-source");
        var block = new VBox(header, MarkdownView.horizontalScroll(text));
        block.getStyleClass().add("md-code-block");
        block.setMinWidth(0);
        return block;
    }

    static TextFlow format(String language, String code) {
        var text = new TextFlow();
        int start = 0;
        if ("java".equalsIgnoreCase(language)) {
            var matcher = JAVA.matcher(code);
            while (matcher.find()) {
                if (matcher.start() > start) text.getChildren().add(new Text(code.substring(start, matcher.start())));
                var token = new Text(matcher.group());
                for (String name : JAVA.namedGroups().keySet()) {
                    if (matcher.start(name) >= 0) token.getStyleClass().add("java-" + name);
                }
                text.getChildren().add(token);
                start = matcher.end();
            }
        }
        if (start < code.length()) text.getChildren().add(new Text(code.substring(start)));
        return text;
    }
}
