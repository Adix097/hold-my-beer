#include "ctorch.h"

CTTensor* ct_tensor_matmul(const CTTensor* a, const CTTensor* b) {
    CT_CHECK(a->ndim == 2 && b->ndim == 2, "matmul: only 2-d tensors for now");
    CT_CHECK(a->shape[1] == b->shape[0], "matmul: inner dimensions differ");
    size_t M = a->shape[0], K = a->shape[1], N = b->shape[1];

    CTTensor* ac = ct_tensor_contiguous(a);
    CTTensor* bc = ct_tensor_contiguous(b);
    size_t shape[] = {M, N};
    CTTensor* out = ct_tensor_zeros(2, shape);

    const float* A = ac->storage->data + ac->offset;
    const float* B = bc->storage->data + bc->offset;
    float* C = out->storage->data;

    for (size_t i = 0; i < M; i++) {
        for (size_t k = 0; k < K; k++) {
            float aik = A[i * K + k];
            for (size_t j = 0; j < N; j++) {
                C[i * N + j] += aik * B[k * N + j];
            }
        }
    }
    ct_tensor_free(ac);
    ct_tensor_free(bc);
    ct_record(out, "matmul", a, b, ct_backward_matmul);
    return out;
}
