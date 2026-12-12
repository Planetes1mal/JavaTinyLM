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
        g.clearRect(0, 0, getWidth(), getHeight());
        if (step == null) {
            text("Send a message to see candidate tokens.", 252, 128, 14, DIM, TextAlignment.CENTER);
            return;
        }
        text("TOKEN", 195, 16, 10, DIM, TextAlignment.LEFT);
        text(greedy ? "MODEL" : "SAMPLING", 492, 16, 10, DIM, TextAlignment.RIGHT);
        box(0, 114, 126, 44, INK);
        text(shorten(previous, 13), 63, 140, 13, Color.WHITE, TextAlignment.CENTER);
        double height = 222.0 / step.candidates().size();
        int i = 0;
        for (var c : step.candidates()) {
            double y = 25 + height * (i++ + 0.5);
            boolean chosen = step.tokenId() == c.id();
            double probability = greedy ? c.modelProbability() : c.probability();
            Color color = chosen ? Color.WHITE : probability == 0 ? DIM : INK;
            g.setStroke(chosen ? BLUE : FAINT);
            g.setLineWidth(1.5 + probability * 6);
            g.beginPath();
            g.moveTo(126, 136);
            g.bezierCurveTo(155, 136, 149, y, 184, y);
            g.stroke();
            box(183, y - 15, 321, 30, chosen ? BLUE : ROW);
            text(shorten(piece(c.text()), 15), 195, y + 4, 13, color, TextAlignment.LEFT);
            if (chosen) text("✓", 415, y + 4, 14, color, TextAlignment.CENTER);
            text(probability == 0 && !greedy ? "out" : percent(probability), 492, y + 4, 13, color, TextAlignment.RIGHT);
        }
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
        g.setFont(Font.font(size == 10 ? "System" : "Menlo", size == 10
                ? FontWeight.BOLD : FontWeight.NORMAL, size));
        g.fillText(value, x, y);
    }
}
