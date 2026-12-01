#define _POSIX_C_SOURCE 200809L
#include "ctorch.h"
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static void bench(size_t M, size_t K, size_t N) {
    size_t sa[] = {M, K}, sb[] = {K, N};
    CTTensor* A = ct_tensor_randn(2, sa);
    CTTensor* B = ct_tensor_randn(2, sb);
    double flops = 2.0 * (double)M * (double)K * (double)N;

    for (int i = 0; i < 3; i++) ct_tensor_free(ct_tensor_matmul(A, B)); // warm-up

    // pick an iteration count so each sample lasts ~50 ms
    double t0 = now_sec();
    ct_tensor_free(ct_tensor_matmul(A, B));
    double one = now_sec() - t0;
    int iters = (int)(0.05 / (one > 1e-9 ? one : 1e-9)) + 1;

    double samples[7];
    for (int s = 0; s < 7; s++) {
        double t = now_sec();
        for (int i = 0; i < iters; i++) ct_tensor_free(ct_tensor_matmul(A, B));
        samples[s] = (now_sec() - t) / iters;
    }
    qsort(samples, 7, sizeof samples[0], cmp_double);
    printf("matmul %4zux%4zux%4zu: median %8.3f GFLOP/s (best %8.3f)\n", M, K, N, flops / samples[3] * 1e-9, flops / samples[0] * 1e-9);

    ct_tensor_free(A);
    ct_tensor_free(B);
}

int main(void) {
    ct_manual_seed(1);
    bench(64, 784, 128); // MNIST forward, layer 1
    bench(64, 128, 10);  // MNIST forward, layer 2
    bench(256, 256, 256);
    bench(512, 512, 512);
    return 0;
}