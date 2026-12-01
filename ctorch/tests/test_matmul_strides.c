#include "ctorch.h"
#include <math.h>

/* naive reference using get(), which honors any strides */
static CTTensor* naive(const CTTensor* a, const CTTensor* b) {
    size_t M = a->shape[0], K = a->shape[1], N = b->shape[1];
    size_t s[] = {M, N};
    CTTensor* c = ct_tensor_zeros(2, s);
    for (size_t i = 0; i < M; i++)
        for (size_t j = 0; j < N; j++) {
            float acc = 0;
            for (size_t k = 0; k < K; k++) {
                size_t ia[] = {i, k}, ib[] = {k, j};
                acc += ct_tensor_get(a, ia) * ct_tensor_get(b, ib);
            }
            c->storage->data[i * N + j] = acc;
        }
    return c;
}

static void check(const char* name, const CTTensor* a, const CTTensor* b) {
    CTTensor* fast = ct_tensor_matmul(a, b);
    CTTensor* ref = naive(a, b);
    float worst = 0;
    size_t n = ct_tensor_numel(ref);
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(fast->storage->data[i] - ref->storage->data[i]);
        if (d > worst) worst = d;
    }
    printf("%-28s worst diff = %.6f  %s\n", name, worst, worst < 1e-3f ? "OK" : "FAIL");
    ct_tensor_free(fast);
    ct_tensor_free(ref);
}

int main(void) {
    ct_manual_seed(11);
    size_t s1[] = {7, 5}, s2[] = {5, 9}, s3[] = {9, 5}, s4[] = {7, 9};
    CTTensor* A = ct_tensor_randn(2, s1);  /* [7,5] */
    CTTensor* B = ct_tensor_randn(2, s2);  /* [5,9] */
    CTTensor* Bt = ct_tensor_randn(2, s3); /* [9,5], used transposed */
    CTTensor* G = ct_tensor_randn(2, s4);  /* [7,9] */

    check("A @ B (both contiguous)", A, B);

    CTTensor* BtT = ct_tensor_transpose(Bt, 0, 1); /* [5,9], strides [1,5] */
    check("A @ transpose (dot kernel)", A, BtT);

    CTTensor* AT = ct_tensor_transpose(A, 0, 1);   /* [5,7], strides [1,5] */
    check("A^T @ G (strided A)", AT, G);

    CTTensor* wide = ct_tensor_randn(2, (size_t[]){5, 18});
    CTTensor* sl = ct_tensor_slice(wide, 1, 0, 18, 2); /* [5,9], strides [18,2] */
    check("A @ sliced (fallback copy)", A, sl);

    ct_tensor_free(A); ct_tensor_free(B); ct_tensor_free(Bt); ct_tensor_free(G);
    ct_tensor_free(BtT); ct_tensor_free(AT); ct_tensor_free(wide); ct_tensor_free(sl);
    printf("done\n");
    return 0;
}