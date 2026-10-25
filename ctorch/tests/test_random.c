#include "ctorch.h"
#include <math.h>

static void stats(const CTTensor* t, float* mean, float* std) {
    size_t n = ct_tensor_numel(t);
    double s = 0, s2 = 0;
    for (size_t i = 0; i < n; i++) {
        double v = t->storage->data[i];
        s += v;
        s2 += v * v;
    }
    double m = s / (double)n;
    *mean = (float)m;
    *std = (float)sqrt(s2 / (double)n - m * m);
}

int main(void) {
    ct_manual_seed(42);
    float a1 = ct_rand_uniform(), a2 = ct_rand_uniform();
    ct_manual_seed(42);
    float b1 = ct_rand_uniform(), b2 = ct_rand_uniform();
    printf("same seed repeats: %s (%.6f %.6f)\n", (a1 == b1 && a2 == b2) ? "yes" : "NO", a1, a2);

    size_t big[] = {100000};
    CTTensor* u = ct_tensor_rand(1, big);
    float mean, std, lo = 1, hi = 0;
    stats(u, &mean, &std);
    for (size_t i = 0; i < 100000; i++) {
        float v = u->storage->data[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }

    printf("uniform: mean %.4f (0.5), std %.4f (0.2887), min %.5f, max %.5f\n", mean, std, lo, hi);

    CTTensor* n = ct_tensor_randn(1, big);
    stats(n, &mean, &std);
    printf("normal:  mean %.4f (0), std %.4f (1)\n", mean, std);

    CTTensor* w = ct_tensor_he_init(784, 128);
    stats(w, &mean, &std);
    printf("he init: mean %.4f (0), std %.4f (%.4f), requires_grad %d\n", mean, std, sqrtf(2.0f / 784.0f), w->requires_grad);

    ct_tensor_free(u);
    ct_tensor_free(n);
    ct_tensor_free(w);
    printf("done\n");
    return 0;
}