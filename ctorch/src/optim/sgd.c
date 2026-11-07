#include "ctorch.h"

CTSGD* ct_sgd_new(CTTensor* const* params, size_t n_params, float lr) {
    CT_CHECK(n_params <= CT_MAX_PARAMS, "sgd: too many parameters");
    CTSGD* opt = calloc(1, sizeof *opt);
    CT_CHECK(opt != NULL, "out of memory (sgd)");
    for (size_t i = 0; i < n_params; i++) opt->params[i] = params[i];
    opt->n_params = n_params;
    opt->lr = lr;
    return opt;
}

void ct_sgd_step(CTSGD* opt) {
    for (size_t i = 0; i < opt->n_params; i++) {
        CTTensor* p = opt->params[i];
        if (p->grad == NULL) continue; // this parameter wasn't used

        CT_CHECK(p->offset == 0 && ct_tensor_is_contiguous(p), "sgd: parameter must be contiguous with offset 0");
        CTTensor* g = ct_tensor_contiguous(p->grad); // safe to read linearly
        CT_CHECK(ct_tensor_numel(g) == ct_tensor_numel(p), "sgd: grad shape mismatch");

        size_t n = ct_tensor_numel(p);
        float* pd = p->storage->data;
        const float* gd = g->storage->data + g->offset;
        for (size_t k = 0; k < n; k++) pd[k] -= opt->lr * gd[k];
        ct_tensor_free(g);
    }
}

void ct_sgd_zero_grad(CTSGD* opt) {
    for (size_t i = 0; i < opt->n_params; i++) {
        ct_tensor_free(opt->params[i]->grad);
        opt->params[i]->grad = NULL;
    }
}

void ct_sgd_free(CTSGD* opt) {
    free(opt);
}