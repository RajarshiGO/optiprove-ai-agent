void kernel(const uint8_t *rgb, int n, uint8_t *gray) {
    for (int i = 0; i < n; i++) {
        double r = rgb[3 * i], g = rgb[3 * i + 1], b = rgb[3 * i + 2];
        gray[i] = (uint8_t)(0.299 * r + 0.587 * g + 0.114 * b + 0.5);
    }
}
