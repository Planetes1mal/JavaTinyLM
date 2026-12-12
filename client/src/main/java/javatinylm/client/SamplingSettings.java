package javatinylm.client;

record SamplingSettings(double temperature, int topK, double topP, long seed, int maxTokens) {
    SamplingSettings {
        if (!Double.isFinite(temperature) || temperature < 0 || temperature > 10)
            throw new IllegalArgumentException("Temperature must be between 0 and 10.");
        if (topK < 0 || topK > 151936)
            throw new IllegalArgumentException("Top-K must be between 0 and 151936.");
        if (!(topP > 0 && topP <= 1))
            throw new IllegalArgumentException("Top-P must be greater than 0 and at most 1.");
        if (maxTokens < 1 || maxTokens > 1024)
            throw new IllegalArgumentException("Max tokens must be between 1 and 1024.");
    }

    static SamplingSettings greedy(int maxTokens) {
        return new SamplingSettings(0, 0, 1, 0, maxTokens);
    }
}
