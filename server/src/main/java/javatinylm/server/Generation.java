package javatinylm.server;

interface Generation extends AutoCloseable {
    record Step(Integer tokenId, String text, String reason) { }
    Step advance();
    String finish();
    @Override void close();
}
