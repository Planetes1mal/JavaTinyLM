package javatinylm.client;

import java.net.URI;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;

import javafx.geometry.Orientation;
import javafx.geometry.Pos;
import javafx.scene.AccessibleRole;
import javafx.scene.control.Label;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.Tooltip;
import javafx.scene.input.KeyCode;
import javafx.scene.input.MouseButton;
import javafx.scene.layout.ColumnConstraints;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.scene.text.TextAlignment;
import javafx.scene.text.TextFlow;
import org.commonmark.ext.gfm.strikethrough.Strikethrough;
import org.commonmark.ext.gfm.strikethrough.StrikethroughExtension;
import org.commonmark.ext.gfm.tables.TableBlock;
import org.commonmark.ext.gfm.tables.TableCell;
import org.commonmark.ext.gfm.tables.TablesExtension;
import org.commonmark.node.*;
import org.commonmark.parser.IncludeSourceSpans;
import org.commonmark.parser.Parser;

final class MarkdownView extends VBox {
    private static final Parser PARSER = Parser.builder()
            .extensions(List.of(TablesExtension.create(), StrikethroughExtension.create()))
            .includeSourceSpans(IncludeSourceSpans.BLOCKS).build();

    private record BlockKey(Class<?> type, String source) { }
    private final List<BlockKey> rendered = new ArrayList<>();
    private final Consumer<String> openLink;

    MarkdownView(Consumer<String> openLink) {
        this.openLink = openLink;
        getStyleClass().add("markdown");
        setMinWidth(0);
    }

    static Node parse(String source) {
        return PARSER.parse(source);
    }

    void update(String source) {
        var document = parse(source);
        boolean references = source.contains("]:");
        int index = 0;
        for (Node block = document.getFirstChild(); block != null; block = block.getNext()) {
            if (block instanceof LinkReferenceDefinition) continue;
            var spans = block.getSourceSpans();
            int from = spans.isEmpty() ? 0 : spans.getFirst().getInputIndex();
            int to = spans.isEmpty() ? source.length() : spans.getLast().getInputIndex() + spans.getLast().getLength();
            var key = new BlockKey(block.getClass(), source.substring(from, to));
            if (index == rendered.size()) {
                rendered.add(key);
                getChildren().add(block(block));
            } else if (references || !key.equals(rendered.get(index))) {
                rendered.set(index, key);
                getChildren().set(index, block(block));
            }
            index++;
        }
        if (index < rendered.size()) {
            getChildren().remove(index, rendered.size());
            rendered.subList(index, rendered.size()).clear();
        }
    }

    private Region block(Node node) {
        return switch (node) {
            case Heading h -> flow(h, "md-heading", "md-h" + Math.min(3, h.getLevel()));
            case FencedCodeBlock code -> CodeBlockView.create(code.getInfo(), code.getLiteral());
            case IndentedCodeBlock code -> CodeBlockView.create("", code.getLiteral());
            case HtmlBlock html -> CodeBlockView.create("html", html.getLiteral());
            case BlockQuote quote -> children(quote, "md-quote");
            case ListBlock list -> list(list);
            case TableBlock table -> table(table);
            case ThematicBreak rule -> {
                var line = new Region();
                line.getStyleClass().add("md-rule");
                yield line;
            }
            default -> flow(node, "md-paragraph");
        };
    }

    private VBox children(Node parent, String style) {
        var group = new VBox();
        group.setMinWidth(0);
        group.getStyleClass().add(style);
        for (Node child = parent.getFirstChild(); child != null; child = child.getNext()) {
            if (!(child instanceof LinkReferenceDefinition)) group.getChildren().add(block(child));
        }
        return group;
    }

    private VBox list(ListBlock list) {
        var items = new VBox(list.isTight() ? 5 : 10);
        items.setMinWidth(0);
        int number = list instanceof OrderedList ordered ? ordered.getMarkerStartNumber() : 0;
        for (Node item = list.getFirstChild(); item != null; item = item.getNext()) {
            var marker = new Label(list instanceof OrderedList ? number++ + "." : "•");
            marker.setMinWidth(USE_PREF_SIZE);
            marker.getStyleClass().add("md-marker");
            var text = children(item, "md-item");
            HBox.setHgrow(text, Priority.ALWAYS);
            var row = new HBox(8, marker, text);
            row.setAlignment(Pos.TOP_LEFT);
            items.getChildren().add(row);
        }
        return items;
    }

    private TextFlow flow(Node block, String... styles) {
        var result = new TextFlow();
        result.setMinWidth(0);
        result.getStyleClass().addAll(styles);
        inline(block, result, List.of(), null);
        return result;
    }

    private void inline(Node parent, TextFlow flow, List<String> styles, String url) {
        for (Node node = parent.getFirstChild(); node != null; node = node.getNext()) {
            String literal = switch (node) {
                case Text t -> t.getLiteral();
                case Code c -> c.getLiteral();
                case HtmlInline h -> h.getLiteral();
                case SoftLineBreak soft -> " ";
                case HardLineBreak hard -> "\n";
                default -> null;
            };
            if (literal != null) {
                var run = new javafx.scene.text.Text(literal);
                run.getStyleClass().add("md-text");
                run.getStyleClass().addAll(styles);
                if (node instanceof Code) run.getStyleClass().add("md-inline-code");
                if (url != null) link(run, url);
                flow.getChildren().add(run);
            } else if (node instanceof Link link) {
                inline(node, flow, styles, webLink(link.getDestination()));
            } else {
                var nested = new ArrayList<>(styles);
                if (node instanceof StrongEmphasis) nested.add("md-bold");
                if (node instanceof Emphasis) nested.add("md-italic");
                if (node instanceof Strikethrough) nested.add("md-strike");
                inline(node, flow, nested, url);
            }
        }
    }

    static String webLink(String destination) {
        try {
            URI target = URI.create(destination);
            if (target.getHost() != null && ("https".equalsIgnoreCase(target.getScheme())
                    || "http".equalsIgnoreCase(target.getScheme()))) return target.toASCIIString();
        } catch (IllegalArgumentException invalid) {
            return null;
        }
        return null;
    }

    private void link(javafx.scene.text.Text run, String url) {
        run.getStyleClass().add("md-link");
        run.setAccessibleRole(AccessibleRole.HYPERLINK);
        run.setFocusTraversable(true);
        Tooltip.install(run, new Tooltip(url));
        run.setOnMouseClicked(e -> {
            if (e.getButton() == MouseButton.PRIMARY) openLink.accept(url);
        });
        run.setOnKeyPressed(e -> {
            if (e.getCode() == KeyCode.ENTER) openLink.accept(url);
        });
    }

    private Region table(TableBlock table) {
        var grid = new GridPane();
        grid.getStyleClass().add("md-table");
        int rowIndex = 0;
        for (Node part = table.getFirstChild(); part != null; part = part.getNext()) {
            for (Node row = part.getFirstChild(); row != null; row = row.getNext()) {
                int col = 0;
                for (Node node = row.getFirstChild(); node != null; node = node.getNext()) {
                    var cell = (TableCell) node;
                    var value = flow(cell, "md-cell", cell.isHeader() ? "md-head" : rowIndex % 2 == 0 ? "md-even" : "md-body");
                    if (cell.getAlignment() == TableCell.Alignment.RIGHT) value.setTextAlignment(TextAlignment.RIGHT);
                    if (cell.getAlignment() == TableCell.Alignment.CENTER) value.setTextAlignment(TextAlignment.CENTER);
                    grid.add(value, col++, rowIndex);
                }
                rowIndex++;
            }
        }
        int columns = grid.getColumnCount();
        for (int i = 0; i < columns; i++) {
            var column = new ColumnConstraints();
            column.setPercentWidth(100.0 / columns);
            grid.getColumnConstraints().add(column);
        }
        grid.setMinWidth(columns * 104);
        return horizontalScroll(grid);
    }

    static ScrollPane horizontalScroll(Region content) {
        var scroll = new ScrollPane(content) {
            @Override public Orientation getContentBias() { return Orientation.HORIZONTAL; }

            @Override protected double computePrefHeight(double width) {
                double min = content.minWidth(-1);
                double available = width < 0 ? content.prefWidth(-1) : width;
                double height = content.prefHeight(Math.max(min, available));
                return Math.ceil(height) + (available < min ? 12 : 0);
            }
        };
        scroll.setFitToWidth(true);
        scroll.setMinWidth(0);
        scroll.setMinHeight(USE_PREF_SIZE);
        scroll.setVbarPolicy(ScrollPane.ScrollBarPolicy.NEVER);
        scroll.getStyleClass().add("md-scroll");
        return scroll;
    }
}
