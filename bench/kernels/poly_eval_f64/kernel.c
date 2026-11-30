void kernel(const double *x, const double *c, int n, double *y) {
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int k = 0; k < 8; k++)
            s += c[k] * pow(x[i], (double)k);
        y[i] = s;
    }
}
