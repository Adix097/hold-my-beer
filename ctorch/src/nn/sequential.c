#include "ctorch.h"

CTSequential* ct_sequential_new(void) {
    CTSequential* m = calloc(1, sizeof *m);
    CT_CHECK(m != NULL, "out of memory (sequential)");
    return m;
}

void ct_sequential_add_linear(CTSequential* m, size_t in_features, size_t out_features) {
    CT_CHECK(m->n_layers < CT_MAX_LAYERS, "sequential: too many layers");
    CTLayer* l = &m->layers[m->n_layers++];
    l->kind = CT_LAYER_LINEAR;
    l->linear = ct_linear_new(in_features, out_features);
}

void ct_sequential_add_relu(CTSequential* m) {
    CT_CHECK(m->n_layers < CT_MAX_LAYERS, "sequential: too many layers");
    CTLayer* l = &m->layers[m->n_layers++];
    l->kind = CT_LAYER_RELU;
    l->linear = NULL;
}

CTTensor* ct_sequential_forward(const CTSequential* m, const CTTensor* x) {
    CTTensor* cur = ct_tensor_retain((CTTensor*)x);
    for (size_t i = 0; i < m->n_layers; i++) {
        const CTLayer* l = &m->layers[i];
        CTTensor* next = (l->kind == CT_LAYER_LINEAR) ? ct_linear_forward(l->linear, cur) : ct_tensor_relu(cur);
        ct_tensor_free(cur);
        cur = next;
    }
    return cur;
}

size_t ct_sequential_params(CTSequential* m, CTTensor** out) {
    size_t n = 0;
    for (size_t i = 0; i < m->n_layers; i++) {
        if (m->layers[i].kind == CT_LAYER_LINEAR) {
            n += ct_linear_params(m->layers[i].linear, out + n);
        }
    }
    return n;
}

void ct_sequential_free(CTSequential* m) {
    if (m == NULL) return;
    for (size_t i = 0; i < m->n_layers; i++) ct_linear_free(m->layers[i].linear);
    free(m);
}
