#include "ctorch.h"

static void kernel_axpy(const float* A, size_t sa0, size_t sa1, const float* B, size_t sb0, float* C, size_t M, size_t K, size_t N) {
    for (size_t i = 0; i < M; i++) {
        float* restrict c = C + i * N;
        for (size_t k = 0; k < K; k++) {
            float aik = A[i * sa0 + k * sa1];
            const float* restrict b = B + k * sb0;
            for (size_t j = 0; j < N; j++) c[j] += aik * b[j];
        }
    }
}

// B walks contiguously along k (B was a transposed view)
static void kernel_dot(const float* A, size_t sa0, size_t sa1, const float* B, size_t sb1, size_t sb0, float* C, size_t M, size_t K, size_t N) {
    for (size_t i = 0; i < M; i++) {
        const float* a = A + i * sa0;
        for (size_t j = 0; j < N; j++) {
            const float* b = B + j * sb1;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            size_t k = 0;
            for (; k + 4 <= K; k += 4) {
                s0 += a[(k + 0) * sa1] * b[(k + 0) * sb0];
                s1 += a[(k + 1) * sa1] * b[(k + 1) * sb0];
                s2 += a[(k + 2) * sa1] * b[(k + 2) * sb0];
                s3 += a[(k + 3) * sa1] * b[(k + 3) * sb0];
            }
            for (; k < K; k++) s0 += a[k * sa1] * b[k * sb0];
            C[i * N + j] = (s0 + s1) + (s2 + s3);
        }
    }
}

CTTensor* ct_tensor_matmul(const CTTensor* a, const CTTensor* b) {
    CT_CHECK(a->ndim == 2 && b->ndim == 2, "matmul: only 2-d tensors for now");
    CT_CHECK(a->shape[1] == b->shape[0], "matmul: inner dimensions differ");
    size_t M = a->shape[0], K = a->shape[1], N = b->shape[1];

    size_t shape[] = {M, N};
    CTTensor* out = ct_tensor_zeros(2, shape); // axpy kernel accumulates with +=

    const float* A = a->storage->data + a->offset;
    float* C = out->storage->data;

    if (b->strides[1] == 1) {
        const float* B = b->storage->data + b->offset;
        kernel_axpy(A, a->strides[0], a->strides[1], B, b->strides[0], C, M, K, N);
    } else if (b->strides[0] == 1) {
        const float* B = b->storage->data + b->offset;
        kernel_dot(A, a->strides[0], a->strides[1], B, b->strides[1], b->strides[0], C, M, K, N);
    } else {
        CTTensor* bc = ct_tensor_contiguous(b);
        const float* B = bc->storage->data + bc->offset;
        kernel_axpy(A, a->strides[0], a->strides[1], B, bc->strides[0], C, M, K, N);
        ct_tensor_free(bc);
    }

    ct_record(out, "matmul", a, b, ct_backward_matmul);
    return out;
}