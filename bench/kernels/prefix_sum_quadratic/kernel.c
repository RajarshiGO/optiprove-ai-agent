void kernel(const int32_t *a, int n, int64_t *out) {
    for (int i = 0; i < n; i++) {
        int64_t s = 0;
        for (int j = 0; j <= i; j++)
            s += a[j];
        out[i] = s;
    }
}
