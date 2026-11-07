#ifndef CTORCH_RANDOM_H
#define CTORCH_RANDOM_H

#include "tensor.h"

void ct_manual_seed(uint64_t seed);
float ct_rand_uniform(void);
float ct_rand_normal(void);
CTTensor* ct_tensor_rand(size_t ndim, const size_t* shape);
CTTensor* ct_tensor_randn(size_t ndim, const size_t* shape);
CTTensor* ct_tensor_he_init(size_t fan_in, size_t fan_out);

#endif
