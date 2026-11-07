#ifndef CTORCH_VIEWS_H
#define CTORCH_VIEWS_H

#include "tensor.h"

CTTensor* ct_tensor_transpose(const CTTensor* t, size_t dim0, size_t dim1);
CTTensor* ct_tensor_permute(const CTTensor* t, const size_t* dims);
CTTensor* ct_tensor_slice(const CTTensor* t, size_t dim, size_t start, size_t end, size_t step);
CTTensor* ct_tensor_select(const CTTensor* t, size_t dim, size_t index);
int ct_tensor_is_contiguous(const CTTensor* t);
CTTensor* ct_tensor_contiguous(const CTTensor* t);
CTTensor* ct_tensor_reshape(const CTTensor* t, size_t ndim, const size_t* new_shape);
CTTensor* ct_tensor_expand(const CTTensor* t, size_t ndim, const size_t* shape);

#endif
