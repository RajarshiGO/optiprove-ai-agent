int64_t kernel(const int32_t *a, int n) {
    if (n == 0)
        return 0;
    int64_t best = a[0];
    for (int i = 0; i < n; i++) {
        int64_t s = 0;
        for (int j = i; j < n; j++) {
            s += a[j];
            if (s > best)
                best = s;
        }
    }
    return best;
}
