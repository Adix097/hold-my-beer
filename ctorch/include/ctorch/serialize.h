#ifndef CTORCH_SERIALIZE_H
#define CTORCH_SERIALIZE_H

#include "ctorch/tensor.h"

// Save/load parameter tensors in order
// Load overwrites values in place and aborts if the count or any shape differs from the file
void ct_save_params(const char* path, CTTensor* const* params, size_t n);
void ct_load_params(const char* path, CTTensor* const* params, size_t n);

#endif