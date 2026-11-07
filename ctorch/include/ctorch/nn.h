#ifndef CTORCH_NN_H
#define CTORCH_NN_H

#include "ops.h"
#include "random.h"

typedef struct CTLinear {
    CTTensor* weight;
    CTTensor* bias;
} CTLinear;

CTLinear* ct_linear_new(size_t in_features, size_t out_features);
CTTensor* ct_linear_forward(const CTLinear* layer, const CTTensor* x);
size_t ct_linear_params(CTLinear* layer, CTTensor** out);
void ct_linear_free(CTLinear* layer);

#define CT_MAX_LAYERS 16

typedef enum { CT_LAYER_LINEAR, CT_LAYER_RELU } CTLayerKind;

typedef struct CTLayer {
    CTLayerKind kind;
    CTLinear* linear;
} CTLayer;

typedef struct CTSequential {
    CTLayer layers[CT_MAX_LAYERS];
    size_t n_layers;
} CTSequential;

CTSequential* ct_sequential_new(void);
void ct_sequential_add_linear(CTSequential* m, size_t in_features, size_t out_features);
void ct_sequential_add_relu(CTSequential* m);
CTTensor* ct_sequential_forward(const CTSequential* m, const CTTensor* x);
size_t ct_sequential_params(CTSequential* m, CTTensor** out);
void ct_sequential_free(CTSequential* m);

#endif
