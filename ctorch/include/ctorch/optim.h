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

typedef struct CTAdam {
    CTTensor* params[CT_MAX_PARAMS]; // borrowed, not owned
    float* m[CT_MAX_PARAMS]; // owned: first moment, one buffer per param
    float* v[CT_MAX_PARAMS]; // owned: second moment
    size_t n_params;
    float lr, beta1, beta2, eps;
    int t; // steps taken so far
} CTAdam;

CTAdam* ct_adam_new(CTTensor* const* params, size_t n_params, float lr);
void ct_adam_step(CTAdam* opt);
void ct_adam_zero_grad(CTAdam* opt);
void ct_adam_free(CTAdam* opt);

#endif