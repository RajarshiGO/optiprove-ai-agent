void kernel(const uint8_t *data, int n, int32_t *hist) {
    for (int v = 0; v < 256; v++)
        hist[v] = 0;
    for (int i = 0; i < n; i++)
        hist[data[i]]++;
}
