void kernel(const float *a, int n, float *b) {
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++)
            b[j * n + i] = a[i * n + j];
}
