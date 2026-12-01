#include "ctorch.h"
#include <math.h>

CTAdam* ct_adam_new(CTTensor* const* params, size_t n_params, float lr) {
    CT_CHECK(n_params <= CT_MAX_PARAMS, "adam: too many parameters");
    CTAdam* opt = calloc(1, sizeof *opt);
    CT_CHECK(opt != NULL, "out of memory (adam)");
    for (size_t i = 0; i < n_params; i++) {
        CT_CHECK(params[i]->offset == 0 && ct_tensor_is_contiguous(params[i]),
                 "adam: parameter must be contiguous with offset 0");
        opt->params[i] = params[i];
        size_t n = ct_tensor_numel(params[i]);
        opt->m[i] = calloc(n ? n : 1, sizeof(float));
        opt->v[i] = calloc(n ? n : 1, sizeof(float));
        CT_CHECK(opt->m[i] && opt->v[i], "out of memory (adam state)");
    }
    opt->n_params = n_params;
    opt->lr = lr;
    opt->beta1 = 0.9f;
    opt->beta2 = 0.999f;
    opt->eps = 1e-8f;
    return opt;
}

void ct_adam_step(CTAdam* opt) {
    opt->t++;
    float c1 = 1.0f - powf(opt->beta1, (float)opt->t); // bias corrections
    float c2 = 1.0f - powf(opt->beta2, (float)opt->t);

    for (size_t i = 0; i < opt->n_params; i++) {
        CTTensor* p = opt->params[i];
        if (p->grad == NULL) continue;

        CTTensor* g = ct_tensor_contiguous(p->grad);
        size_t n = ct_tensor_numel(p);
        CT_CHECK(ct_tensor_numel(g) == n, "adam: grad shape mismatch");

        float* pd = p->storage->data;
        const float* gd = g->storage->data + g->offset;
        float* m = opt->m[i];
        float* v = opt->v[i];
        for (size_t k = 0; k < n; k++) {
            m[k] = opt->beta1 * m[k] + (1.0f - opt->beta1) * gd[k];
            v[k] = opt->beta2 * v[k] + (1.0f - opt->beta2) * gd[k] * gd[k];
            float mhat = m[k] / c1;
            float vhat = v[k] / c2;
            pd[k] -= opt->lr * mhat / (sqrtf(vhat) + opt->eps);
        }
        ct_tensor_free(g);
    }
}

void ct_adam_zero_grad(CTAdam* opt) {
    for (size_t i = 0; i < opt->n_params; i++) {
        ct_tensor_free(opt->params[i]->grad);
        opt->params[i]->grad = NULL;
    }
}

void ct_adam_free(CTAdam* opt) {
    if (opt == NULL) return;
    for (size_t i = 0; i < opt->n_params; i++) {
        free(opt->m[i]);
        free(opt->v[i]);
    }
    free(opt);
}