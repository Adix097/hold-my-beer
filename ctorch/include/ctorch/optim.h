#ifndef CTORCH_OPTIM_H
#define CTORCH_OPTIM_H

#include "ctorch/tensor.h"

#define CT_MAX_PARAMS 64

typedef struct CTSGD {
    CTTensor* params[CT_MAX_PARAMS]; // borrowed, not owned
    size_t n_params;
    float lr;
} CTSGD;

CTSGD* ct_sgd_new(CTTensor* const* params, size_t n_params, float lr);
void ct_sgd_step(CTSGD* opt);
void ct_sgd_zero_grad(CTSGD* opt);
void ct_sgd_free(CTSGD* opt);

#endif