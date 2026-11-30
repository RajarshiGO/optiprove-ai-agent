void kernel(const double *x, int n, double *y) {
    for (int i = 0; i < n; i++) {
        double m = x[0];
        for (int j = 1; j < n; j++)
            if (x[j] > m)
                m = x[j];
        double s = 0.0;
        for (int j = 0; j < n; j++)
            s += exp(x[j] - m);
        y[i] = exp(x[i] - m) / s;
    }
}
