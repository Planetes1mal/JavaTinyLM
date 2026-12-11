package javatinylm.client;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import javafx.geometry.Pos;
import javafx.scene.Node;
import javafx.scene.control.Label;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.text.Text;
import javafx.scene.text.TextFlow;

/**
 * Renders the Markdown that the model writes as JavaFX nodes: paragraphs, headings, bullet and numbered
 * lists, quotes, rules, fenced code, simple tables, and bold, italic, inline code and link text. Unclosed
 * markers stay literal, so a reply renders correctly while it is still streaming. The look is in chat.css.
 */
final class MarkdownView {
    private static final Pattern HEADING = Pattern.compile("(#{1,6})\\s+(.*)");
    private static final Pattern RULE = Pattern.compile("(\\*{3,}|-{3,}|_{3,})\\s*");
    private static final Pattern BULLET = Pattern.compile("(\\s*)[-*+]\\s+(.*)");
    private static final Pattern NUMBERED = Pattern.compile("(\\s*)(\\d+)[.)]\\s+(.*)");
    private static final Pattern TABLE_DIVIDER = Pattern.compile("\\|?\\s*:?-{2,}:?\\s*(\\|\\s*:?-{2,}:?\\s*)*\\|?\\s*");

    private MarkdownView() { }

    /** One run of inline text with its emphasis. */
    record Span(String text, boolean bold, boolean italic, boolean code) { }

    /** The block nodes for one reply, top to bottom. */
    static List<Node> render(String markdown) {
        var blocks = new ArrayList<Node>();
        String[] lines = markdown.split("\n", -1);
        var paragraph = new StringBuilder();
        for (int i = 0; i < lines.length; i++) {
            String line = lines[i];
            String trimmed = line.strip();
            Matcher match;
            if (trimmed.startsWith("```")) {
                flush(paragraph, blocks);
                var code = new StringBuilder();
                while (++i < lines.length && !lines[i].strip().startsWith("```")) {
                    code.append(code.isEmpty() ? "" : "\n").append(lines[i]);
                }
                blocks.add(codeBlock(code.toString()));
            } else if (trimmed.isEmpty()) {
                flush(paragraph, blocks);
            } else if ((match = HEADING.matcher(trimmed)).matches()) {
                flush(paragraph, blocks);
                blocks.add(flow(match.group(2), "md-heading", "md-h" + Math.min(match.group(1).length(), 3)));
            } else if (RULE.matcher(trimmed).matches()) {
                flush(paragraph, blocks);
                var rule = new Region();
                rule.getStyleClass().add("md-rule");
                blocks.add(rule);
            } else if ((match = BULLET.matcher(line)).matches()) {
                flush(paragraph, blocks);
                blocks.add(listItem(match.group(1).length(), "•", match.group(2)));
            } else if ((match = NUMBERED.matcher(line)).matches()) {
                flush(paragraph, blocks);
                blocks.add(listItem(match.group(1).length(), match.group(2) + ".", match.group(3)));
            } else if (trimmed.startsWith(">")) {
                flush(paragraph, blocks);
                blocks.add(flow(trimmed.substring(1).strip(), "md-quote"));
            } else if (trimmed.startsWith("|")) {
                flush(paragraph, blocks);
                var rows = new ArrayList<String>();
                for (; i < lines.length && lines[i].strip().startsWith("|"); i++) {
                    rows.add(lines[i].strip());
                }
                i--;
                blocks.add(table(rows));
            } else {
                paragraph.append(paragraph.isEmpty() ? "" : "\n").append(line);
            }
        }
        flush(paragraph, blocks);
        return blocks;
    }

    /** Splits inline Markdown into runs. Exposed for tests; markers without a closing pair stay as text. */
    static List<Span> spans(String text) {
        var out = new ArrayList<Span>();
        parseInline(text, false, false, out);
        return out;
    }

    private static void parseInline(String text, boolean bold, boolean italic, List<Span> out) {
        var plain = new StringBuilder();
        int i = 0;
        while (i < text.length()) {
            int end;
            if (text.charAt(i) == '`' && (end = text.indexOf('`', i + 1)) > i + 1) {
                addPlain(plain, bold, italic, out);
                out.add(new Span(text.substring(i + 1, end), bold, italic, true));
                i = end + 1;
            } else if ((text.startsWith("**", i) || text.startsWith("__", i))
                    && (end = text.indexOf(text.substring(i, i + 2), i + 2)) > i + 2) {
                addPlain(plain, bold, italic, out);
                parseInline(text.substring(i + 2, end), true, italic, out);
                i = end + 2;
            } else if (text.charAt(i) == '*' && i + 1 < text.length() && !Character.isWhitespace(text.charAt(i + 1))
                    && (end = closingStar(text, i + 1)) > i + 1) {
                addPlain(plain, bold, italic, out);
                parseInline(text.substring(i + 1, end), bold, true, out);
                i = end + 1;
            } else if (text.charAt(i) == '[' && (end = text.indexOf("](", i)) > i
                    && text.indexOf(')', end + 2) > end) {
                addPlain(plain, bold, italic, out);
                parseInline(text.substring(i + 1, end), bold, italic, out);
                i = text.indexOf(')', end + 2) + 1;
            } else {
                plain.append(text.charAt(i++));
            }
        }
        addPlain(plain, bold, italic, out);
    }

    /** The next lone '*' that closes an italic run: not part of "**" and not after a space. */
    private static int closingStar(String text, int from) {
        for (int j = from; j < text.length(); j++) {
            char before = text.charAt(j - 1);
            if (text.charAt(j) == '*' && !Character.isWhitespace(before) && before != '*'
                    && (j + 1 >= text.length() || text.charAt(j + 1) != '*')) {
                return j;
            }
        }
        return -1;
    }

    private static void addPlain(StringBuilder plain, boolean bold, boolean italic, List<Span> out) {
        if (!plain.isEmpty()) {
            out.add(new Span(plain.toString(), bold, italic, false));
            plain.setLength(0);
        }
    }

    private static void flush(StringBuilder paragraph, List<Node> blocks) {
        if (!paragraph.isEmpty()) {
            blocks.add(flow(paragraph.toString(), "md-paragraph"));
            paragraph.setLength(0);
        }
    }

    private static TextFlow flow(String text, String... styleClasses) {
        var flow = new TextFlow();
        flow.getStyleClass().addAll(styleClasses);
        for (Span span : spans(text)) {
            if (span.code()) {
                var code = new Label(span.text());
                code.getStyleClass().add("md-inline-code");
                flow.getChildren().add(code);
            } else {
                var run = new Text(span.text());
                run.getStyleClass().add("md-text");
                if (span.bold()) {
                    run.getStyleClass().add("md-bold");
                }
                if (span.italic()) {
                    run.getStyleClass().add("md-italic");
                }
                flow.getChildren().add(run);
            }
        }
        return flow;
    }

    private static Node listItem(int indent, String marker, String text) {
        var mark = new Label(marker);
        mark.getStyleClass().add("md-marker");
        mark.setMinWidth(Region.USE_PREF_SIZE);
        var body = flow(text, "md-paragraph");
        HBox.setHgrow(body, Priority.ALWAYS);
        var item = new HBox(6, mark, body);
        item.setAlignment(Pos.TOP_LEFT);
        item.getStyleClass().add("md-item");
        item.setStyle("-fx-padding: 0 0 0 " + Math.min(indent, 8) * 8 + ";");
        return item;
    }

    private static Node codeBlock(String code) {
        var block = new Label(code);
        block.setWrapText(true);
        block.setMinHeight(Region.USE_PREF_SIZE);
        block.setMaxWidth(Double.MAX_VALUE);
        block.getStyleClass().add("md-code-block");
        return block;
    }

    private static Node table(List<String> rows) {
        var grid = new GridPane();
        grid.getStyleClass().add("md-table");
        grid.setMaxWidth(Region.USE_PREF_SIZE);
        int r = 0;
        for (String row : rows) {
            if (TABLE_DIVIDER.matcher(row).matches()) {
                continue;
            }
            String inner = row.substring(1, row.endsWith("|") && row.length() > 1 ? row.length() - 1 : row.length());
            String[] cells = inner.split("\\|", -1);
            for (int c = 0; c < cells.length; c++) {
                var cell = flow(cells[c].strip(), "md-cell", r == 0 ? "md-head" : "md-body");
                grid.add(cell, c, r);
            }
            r++;
        }
        return grid;
    }
}
