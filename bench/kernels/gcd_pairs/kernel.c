void kernel(const uint32_t *a, const uint32_t *b, int n, uint32_t *g) {
    for (int i = 0; i < n; i++) {
        uint32_t x = a[i], y = b[i];
        while (x != y) {
            if (x > y)
                x -= y;
            else
                y -= x;
        }
        g[i] = x;
    }
}
