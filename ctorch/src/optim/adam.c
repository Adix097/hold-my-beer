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

        float* restrict pd = p->storage->data;
        const float* restrict gd = g->storage->data + g->offset;
        float* restrict m = opt->m[i];
        float* restrict v = opt->v[i];
        const float b1 = opt->beta1, b2 = opt->beta2;
        const float omb1 = 1.0f - b1, omb2 = 1.0f - b2;
        const float step = opt->lr / c1, inv_c2 = 1.0f / c2, eps = opt->eps;
        for (size_t k = 0; k < n; k++) {
            float gk = gd[k];
            float mk = b1 * m[k] + omb1 * gk;
            float vk = b2 * v[k] + omb2 * gk * gk;
            m[k] = mk;
            v[k] = vk;
            pd[k] -= step * mk / (sqrtf(vk * inv_c2) + eps);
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