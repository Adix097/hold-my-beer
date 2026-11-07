#include "ctorch.h"

CTLinear* ct_linear_new(size_t in_features, size_t out_features) {
    CTLinear* layer = malloc(sizeof *layer);
    CT_CHECK(layer != NULL, "out of memory (linear layer)");
    layer->weight = ct_tensor_he_init(in_features, out_features);
    size_t shape[] = {out_features};
    layer->bias = ct_tensor_zeros(1, shape);
    layer->bias->requires_grad = 1;
    return layer;
}

CTTensor* ct_linear_forward(const CTLinear* layer, const CTTensor* x) {
    CTTensor* xw = ct_tensor_matmul(x, layer->weight);
    CTTensor* y = ct_tensor_add(xw, layer->bias); // bias broadcasts over rows
    ct_tensor_free(xw);
    return y;
}

size_t ct_linear_params(CTLinear* layer, CTTensor** out) {
    out[0] = layer->weight;
    out[1] = layer->bias;
    return 2;
}

void ct_linear_free(CTLinear* layer) {
    if (layer == NULL) return;
    ct_tensor_free(layer->weight);
    ct_tensor_free(layer->bias);
    free(layer);
}
