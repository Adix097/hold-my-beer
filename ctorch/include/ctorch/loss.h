#ifndef CTORCH_LOSS_H
#define CTORCH_LOSS_H

#include "autograd.h"

CTTensor* ct_tensor_cross_entropy(const CTTensor* logits, const CTTensor* targets);
void ct_backward_cross_entropy(CTNode* node, const CTTensor* grad_out, CTTensor** grads_in);

#endif
