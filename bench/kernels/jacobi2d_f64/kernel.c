void kernel(const double *a, int n, double *b) {
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            if (i == 0 || j == 0 || i == n - 1 || j == n - 1)
                b[i * n + j] = a[i * n + j];
            else
                b[i * n + j] = 0.2 * (a[i * n + j] + a[(i - 1) * n + j] + a[(i + 1) * n + j]
                                      + a[i * n + j - 1] + a[i * n + j + 1]);
        }
}
