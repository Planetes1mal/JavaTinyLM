package javatinylm.client;

import javafx.scene.canvas.Canvas;
import javafx.scene.canvas.GraphicsContext;
import javafx.scene.paint.Color;
import javafx.scene.text.Font;
import javafx.scene.text.FontWeight;
import javafx.scene.text.TextAlignment;

import java.util.Locale;

final class CandidateChart extends Canvas {
    private static final Color INK = Color.web("#182339");
    private static final Color DIM = Color.web("#61718A");
    private static final Color FAINT = Color.web("#DCE3EE");
    private static final Color BLUE = Color.web("#2F6FEB");
    private static final Color ROW = Color.web("#F1F5FA");
    private final GraphicsContext g = getGraphicsContext2D();

    CandidateChart() {
        super(504, 258);
    }

    static String piece(String text) {
        return text.replace(" ", "·").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t");
    }

    private static String percent(double p) {
        if (p > 0 && p < 0.0005) return "<0.1%";
        return String.format(Locale.ROOT, "%.1f%%", p * 100);
    }

    void draw(ChatEvent.Token step, String previous, boolean greedy) {
        double width = getWidth();
        double left = width * 0.25;
        double right = width * 0.36;
        g.clearRect(0, 0, getWidth(), getHeight());
        if (step == null) {
            setAccessibleText("No token selected");
            text("Send a message to see candidate tokens.", width / 2, 128, 12, DIM, TextAlignment.CENTER);
            return;
        }
        var description = new StringBuilder("After ").append(previous);
        text("TOKEN", right + 12, 16, 11, DIM, TextAlignment.LEFT);
        text(greedy ? "MODEL" : "SAMPLING", width - 12, 16, 11, DIM, TextAlignment.RIGHT);
        double center = (getHeight() + 14) / 2;
        box(0, center - 22, left, 44, INK);
        text(shorten(previous, (int) ((left - 16) / 8)), left / 2, center + 4, 13, Color.WHITE, TextAlignment.CENTER);
        double height = (getHeight() - 36) / step.candidates().size();
        double rowHeight = Math.min(30, height - 4);
        int i = 0;
        for (var c : step.candidates()) {
            double y = 25 + height * (i++ + 0.5);
            boolean chosen = step.tokenId() == c.id();
            double probability = greedy ? c.modelProbability() : c.probability();
            Color color = chosen ? Color.WHITE : probability == 0 ? DIM : INK;
            g.setStroke(chosen ? BLUE : FAINT);
            g.setLineWidth(1.5 + probability * 6);
            g.beginPath();
            g.moveTo(left, center);
            g.bezierCurveTo(left + 28, center, right - 28, y, right, y);
            g.stroke();
            box(right, y - rowHeight / 2, width - right, rowHeight, chosen ? BLUE : ROW);
            text(shorten(piece(c.text()), Math.min(15, (int) ((width - right - 100) / 9))), right + 12, y + 4, 13, color, TextAlignment.LEFT);
            if (chosen) text("✓", width - 85, y + 4, 14, color, TextAlignment.CENTER);
            String value = probability == 0 && !greedy ? "out" : percent(probability);
            text(value, width - 12, y + 4, 13, color, TextAlignment.RIGHT);
            description.append(chosen ? ", selected " : ", ").append(piece(c.text())).append(" ").append(value);
        }
        setAccessibleText(description.toString());
    }

    private static String shorten(String text, int max) {
        return text.codePointCount(0, text.length()) <= max ? text : text.substring(0, text.offsetByCodePoints(0, max - 1)) + "…";
    }

    private void box(double x, double y, double w, double h, Color color) {
        g.setFill(color);
        g.fillRoundRect(x, y, w, h, 9, 9);
    }

    private void text(String value, double x, double y, int size, Color color, TextAlignment align) {
        g.setFill(color);
        g.setTextAlign(align);
        g.setFont(Font.font(size == 11 ? "System" : "Menlo", size == 11
                ? FontWeight.BOLD : FontWeight.NORMAL, size));
        g.fillText(value, x, y);
    }
}
