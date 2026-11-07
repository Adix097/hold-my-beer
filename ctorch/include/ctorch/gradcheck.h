#ifndef CTORCH_GRADCHECK_H
#define CTORCH_GRADCHECK_H

#include "autograd.h"

typedef CTTensor* (*CTGradFn)(CTTensor* const* inputs);
float ct_gradcheck(CTGradFn f, CTTensor** inputs, size_t n, float eps);

#endif
