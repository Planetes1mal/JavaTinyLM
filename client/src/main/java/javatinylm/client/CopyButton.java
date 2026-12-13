package javatinylm.client;

import java.util.function.Supplier;
import javafx.animation.PauseTransition;
import javafx.scene.control.Button;
import javafx.scene.input.Clipboard;
import javafx.scene.input.ClipboardContent;
import javafx.scene.shape.SVGPath;
import javafx.util.Duration;

final class CopyButton extends Button {
    CopyButton(String label, Supplier<String> source) {
        super(label);
        var icon = new SVGPath();
        icon.setContent("M5 1h7.5A1.5 1.5 0 0 1 14 2.5V10h-1.5V2.5H5z"
                + "M3 4h6.5A1.5 1.5 0 0 1 11 5.5v7A1.5 1.5 0 0 1 9.5 14H3a1.5 1.5 0 0 1-1.5-1.5v-7A1.5 1.5 0 0 1 3 4z"
                + "m0 1.5v7h6.5v-7z");
        icon.getStyleClass().add("copy-icon");
        setGraphic(icon);
        getStyleClass().add("copy");
        var reset = new PauseTransition(Duration.seconds(1.5));
        reset.setOnFinished(e -> setText(label));
        setOnAction(e -> {
            var content = new ClipboardContent();
            content.putString(source.get());
            if (Clipboard.getSystemClipboard().setContent(content)) {
                setText("Copied");
                reset.playFromStart();
            }
        });
    }
}
