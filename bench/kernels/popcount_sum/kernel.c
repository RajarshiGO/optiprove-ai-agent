uint64_t kernel(const uint32_t *a, int n) {
    uint64_t total = 0;
    for (int i = 0; i < n; i++) {
        uint32_t x = a[i];
        while (x) {
            total += x & 1u;
            x >>= 1;
        }
    }
    return total;
}
