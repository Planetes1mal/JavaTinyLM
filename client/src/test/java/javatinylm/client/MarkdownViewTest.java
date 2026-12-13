package javatinylm.client;

import javafx.scene.text.Text;
import javafx.scene.text.TextFlow;
import org.commonmark.ext.gfm.tables.TableBlock;
import org.commonmark.node.FencedCodeBlock;
import org.commonmark.node.Paragraph;
import org.junit.jupiter.api.Test;

import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;

class MarkdownViewTest {
    @Test
    void keepsCompletedBlocksAndUpdatesOnlyTheChangingText() {
        var view = new MarkdownView(url -> fail(url));
        view.update("## Example\n\nA **bold");
        var heading = view.getChildren().getFirst();
        assertTrue(heading.getStyleClass().contains("md-h2"));
        view.update("## Example\n\nA **bold _word_** with `a_b` and ~~old~~.");
        assertSame(heading, view.getChildren().getFirst());
        var paragraph = (TextFlow) view.getChildren().getLast();
        assertEquals("A bold word with a_b and old.", text(paragraph));
        assertTrue(paragraph.getChildren().stream().anyMatch(n ->
                n.getStyleClass().contains("md-italic") && n.getStyleClass().contains("md-bold")));
        assertTrue(paragraph.getChildren().stream().anyMatch(n -> n.getStyleClass().contains("md-strike")));
        view.update("Shorter");
        assertEquals(1, view.getChildren().size());
        assertEquals("Shorter", text((TextFlow) view.getChildren().getFirst()));
    }

    @Test
    void preservesHardBreaksEscapesAndUnicode() {
        var view = new MarkdownView(url -> fail(url));
        view.update("One\nline  \n你好 \\* `x|y`");
        assertEquals("One line\n你好 * x|y", text((TextFlow) view.getChildren().getFirst()));
    }

    @Test
    void requiresATableSeparatorAndKeepsEscapedPipesInCells() {
        assertInstanceOf(Paragraph.class, MarkdownView.parse("| not a table |").getFirstChild());
        var table = assertInstanceOf(TableBlock.class, MarkdownView.parse(
                "Name | Count\n--- | ---:\na\\|b | 2").getFirstChild());
        var cell = table.getLastChild().getFirstChild().getFirstChild();
        assertEquals("a|b", ((org.commonmark.node.Text) cell.getFirstChild()).getLiteral());
        assertNull(cell.getNext().getNext());
    }

    @Test
    void rendersAnUnfinishedFenceAndPreservesCodeWhileHighlightingJava() {
        String snippet = "String name = \"Ada\";\n    int score = 10;";
        var fence = assertInstanceOf(FencedCodeBlock.class,
                MarkdownView.parse("~~~java\n" + snippet).getFirstChild());
        assertEquals(snippet + "\n", fence.getLiteral());
        var highlighted = CodeBlockView.format(fence.getInfo(), snippet);
        assertEquals(snippet, text(highlighted));
        assertTrue(highlighted.getChildren().stream().anyMatch(n -> n.getStyleClass().contains("java-literal")));
        assertEquals(snippet, text(CodeBlockView.format("text", snippet)));
    }

    @Test
    void onlyAbsoluteWebLinksCanOpen() {
        assertEquals("https://example.org/x_(a)", MarkdownView.webLink("https://example.org/x_(a)"));
        assertNull(MarkdownView.webLink("file:///tmp/sample"));
        assertNull(MarkdownView.webLink("javascript:alert(1)"));
        assertNull(MarkdownView.webLink("relative/path"));
        assertNull(MarkdownView.webLink("http://bad host"));
    }

    private static String text(TextFlow flow) {
        return flow.getChildren().stream().map(n -> ((Text) n).getText()).collect(Collectors.joining());
    }
}
