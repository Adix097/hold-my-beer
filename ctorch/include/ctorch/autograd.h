#ifndef CTORCH_AUTOGRAD_H
#define CTORCH_AUTOGRAD_H

#include "tensor.h"

struct CTNode {
    const char* name;
    size_t n_inputs;
    CTTensor* inputs[CT_MAX_INPUTS];
    int visited;
    size_t dim;
    int keepdim;
    void (*backward)(CTNode* node, const CTTensor* grad_out, CTTensor** grad_in);
};

CTNode* ct_node_new(const char* name, const CTTensor* a, const CTTensor* b);
void ct_node_free(CTNode* n);

typedef void (*CTBackwardFn)(CTNode*, const CTTensor*, CTTensor**);

extern int ct_grad_enabled;
void ct_record(CTTensor* out, const char* name, const CTTensor* a, const CTTensor* b, CTBackwardFn backward);
void ct_tensor_backward(CTTensor* root);

void ct_backward_add(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_mul(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_sub(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_div(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_neg(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_sum(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_mean(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_exp(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_log(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_sqrt(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_relu(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);
void ct_backward_matmul(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);

#endif
