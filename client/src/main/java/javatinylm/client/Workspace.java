package javatinylm.client;

import javafx.geometry.Pos;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.TextField;
import javafx.scene.control.ToggleButton;
import javafx.scene.control.ToggleGroup;
import javafx.scene.layout.*;
import javafx.scene.shape.SVGPath;

final class Workspace extends VBox {
    private enum Page { CHAT, SAMPLING, SERVER }

    private final VBox chat;
    private final StackPane sampling;
    private final ServerMonitor monitor;
    private final HBox body = new HBox();
    private final VBox inspector = new VBox();
    private final ScrollPane detail = new ScrollPane();
    private final HBox navigation = new HBox(4);
    private final HBox header = new HBox(14);
    private final ToggleButton chatTab = new ToggleButton("Chat");
    private final ToggleButton sampleTab = new ToggleButton("Sampling");
    private final ToggleButton serverTab = new ToggleButton("Monitor");
    private final Button stop = new Button("Stop");
    private Page page = Page.CHAT;
    private boolean narrow = true;

    Workspace(String title, ChatClient client, TextField endpoint, VBox chat, SamplingPanel sampling, Button chatStop) {
        this.chat = chat;
        this.sampling = new StackPane(sampling.panel());
        this.sampling.setAlignment(Pos.TOP_CENTER);
        detail.viewportBoundsProperty().addListener((o, old, bounds) -> {
            if (bounds.getHeight() > 0) sampling.compact(bounds.getHeight() < 640);
        });
        monitor = new ServerMonitor(client, endpoint);
        getStyleClass().add("workspace");
        var name = new Label(title, mark());
        name.getStyleClass().add("brand");
        name.setMinWidth(USE_PREF_SIZE);
        monitor.model().visibleProperty().bind(widthProperty().greaterThanOrEqualTo(660));
        monitor.model().managedProperty().bind(monitor.model().visibleProperty());
        var connection = new HBox(10, monitor.connection(), monitor.model());
        connection.setAlignment(Pos.CENTER_LEFT);
        connection.setMinWidth(USE_PREF_SIZE);
        endpoint.setAccessibleText("Server address");
        endpoint.setPrefColumnCount(16);
        endpoint.setMinWidth(75);
        endpoint.setMaxWidth(270);
        HBox.setHgrow(endpoint, Priority.ALWAYS);
        var server = new HBox(14, connection, endpoint);
        server.getStyleClass().add("server-line");
        server.setAlignment(Pos.CENTER_LEFT);
        HBox.setHgrow(server, Priority.ALWAYS);
        header.getChildren().addAll(name, server);
        header.getStyleClass().add("workspace-header");
        header.setAlignment(Pos.CENTER_LEFT);
        navigation.getStyleClass().add("tool-nav");
        navigation.setAlignment(Pos.CENTER_LEFT);
        var tabs = new ToggleGroup();
        for (var button : new ToggleButton[]{chatTab, sampleTab, serverTab}) button.setToggleGroup(tabs);
        chatTab.setOnAction(e -> show(Page.CHAT));
        sampleTab.setOnAction(e -> show(Page.SAMPLING));
        serverTab.setOnAction(e -> show(Page.SERVER));
        stop.getStyleClass().add("secondary");
        stop.setOnAction(e -> chatStop.fire());
        stop.visibleProperty().bind(chatStop.disableProperty().not().and(chatTab.selectedProperty().not()));
        stop.managedProperty().bind(stop.visibleProperty());
        detail.setFitToWidth(true);
        detail.setHbarPolicy(ScrollPane.ScrollBarPolicy.NEVER);
        detail.getStyleClass().add("tool-scroll");
        VBox.setVgrow(detail, Priority.ALWAYS);
        detail.setMinHeight(0);
        inspector.getStyleClass().add("inspector");
        chat.setMinWidth(0);
        chat.setMinHeight(0);
        inspector.setMinHeight(0);
        body.setMinHeight(0);
        VBox.setVgrow(body, Priority.ALWAYS);
        HBox.setHgrow(chat, Priority.ALWAYS);
        widthProperty().addListener((o, old, width) -> {
            boolean compact = width.doubleValue() < 1010;
            if (compact != narrow) {
                narrow = compact;
                if (narrow) page = Page.CHAT;
                arrange();
            }
        });
        arrange();
    }

    private static StackPane mark() {
        var glyph = new SVGPath();
        glyph.setContent("M2 4a2 2 0 1 0 4 0a2 2 0 1 0 -4 0 M2 16a2 2 0 1 0 4 0a2 2 0 1 0 -4 0 "
                + "M14 4a2 2 0 1 0 4 0a2 2 0 1 0 -4 0 M4 6V14 M4 12C4 7 16 12 16 6");
        glyph.getStyleClass().add("brand-symbol");
        var mark = new StackPane(glyph);
        mark.getStyleClass().add("brand-mark");
        return mark;
    }

    void showSampling() {
        show(Page.SAMPLING);
    }

    void close() {
        monitor.close();
    }

    private void show(Page choice) {
        page = choice;
        if (narrow) {
            body.getChildren().setAll(page == Page.CHAT ? chat : inspector);
        }
        switch (page) {
            case CHAT -> chatTab.setSelected(true);
            case SAMPLING -> sampleTab.setSelected(true);
            case SERVER -> serverTab.setSelected(true);
        }
        if (page != Page.CHAT) {
            var section = page == Page.SERVER ? monitor : sampling;
            if (detail.getContent() != section) detail.setContent(section);
            detail.setVvalue(0);
        }
    }

    private void arrange() {
        getChildren().clear();
        navigation.getChildren().clear();
        inspector.getChildren().clear();
        body.getChildren().clear();
        getChildren().add(header);
        inspector.setMinWidth(0);
        HBox.setHgrow(inspector, narrow ? Priority.ALWAYS : Priority.NEVER);
        if (narrow) {
            var gap = new Region();
            HBox.setHgrow(gap, Priority.ALWAYS);
            navigation.getChildren().addAll(chatTab, sampleTab, serverTab, gap, stop);
            getChildren().add(navigation);
            inspector.setPrefWidth(USE_COMPUTED_SIZE);
            getStyleClass().remove("split-workspace");
        } else {
            if (page == Page.CHAT) page = Page.SAMPLING;
            navigation.getChildren().addAll(sampleTab, serverTab);
            inspector.getChildren().add(navigation);
            inspector.setPrefWidth(498);
            body.getChildren().addAll(chat, inspector);
            getStyleClass().add("split-workspace");
        }
        inspector.getChildren().add(detail);
        getChildren().add(body);
        show(page);
    }
}
