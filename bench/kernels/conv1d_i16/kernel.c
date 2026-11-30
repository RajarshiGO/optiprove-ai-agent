void kernel(const int16_t *x, const int16_t *w, int n, int32_t *y) {
    for (int i = 0; i < n; i++) {
        y[i] = 0;
        for (int k = 0; k < 15; k++)
            y[i] += x[i + k] * w[k];
    }
}
