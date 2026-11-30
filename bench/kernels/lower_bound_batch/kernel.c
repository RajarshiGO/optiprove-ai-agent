void kernel(const int32_t *arr, const int32_t *q, int n, int32_t *idx) {
    for (int t = 0; t < n; t++) {
        int i = 0;
        while (i < n && arr[i] < q[t])
            i++;
        idx[t] = i;
    }
}
