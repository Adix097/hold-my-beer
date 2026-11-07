#ifndef CTORCH_TENSOR_H
#define CTORCH_TENSOR_H

#include "core.h"

typedef struct CTNode CTNode;

typedef struct CTTensor {
    CTStorage* storage;
    size_t ndim;
    size_t shape[CT_MAX_DIMS];
    size_t strides[CT_MAX_DIMS];
    size_t offset;
    int refcount;
    int requires_grad;
    struct CTTensor* grad;
    CTNode* grad_fn;
} CTTensor;

void compute_contiguous_strides(size_t ndim, const uint64_t* shape, uint64_t* strides);

CTTensor* ct_tensor_zeros(size_t ndim, const uint64_t* shape);
CTTensor* ct_tensor_ones(size_t ndim, const uint64_t* shape);
CTTensor* ct_tensor_from_data(const float* data, size_t ndim, const uint64_t* shape);
CTTensor* ct_tensor_retain(CTTensor* t);
void ct_tensor_free(CTTensor* t);

uint64_t ct_tensor_numel(const CTTensor* t);
float ct_tensor_get(const CTTensor* t, const uint64_t* idx);
void ct_tensor_set(CTTensor* t, const uint64_t* idx, float value);
void ct_tensor_print(const CTTensor* t);

#endif
