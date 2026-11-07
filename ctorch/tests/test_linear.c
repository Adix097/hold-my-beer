#include "ctorch.h"

int main(void) {
    ct_manual_seed(1);

    CTLinear* layer = ct_linear_new(3, 2);
    size_t sx[] = {4, 3};
    CTTensor* x = ct_tensor_randn(2, sx);
    CTTensor* y = ct_linear_forward(layer, x);
    printf("y shape = [%zu, %zu] (expect [4, 2])\n", y->shape[0], y->shape[1]);

    float w[] = {1, 2, 3, 4, 5, 6};
    float b[] = {10, 20};
    for (size_t i = 0; i < 6; i++) layer->weight->storage->data[i] = w[i];
    for (size_t i = 0; i < 2; i++) layer->bias->storage->data[i] = b[i];
    float xv[] = {1, 1, 1};
    size_t s13[] = {1, 3};
    CTTensor* x1 = ct_tensor_from_data(xv, 2, s13);
    CTTensor* y1 = ct_linear_forward(layer, x1);
    printf("y = "); ct_tensor_print(y1);
    printf("(expect [[19, 32]])\n");

    CTTensor* s = ct_tensor_sum(y1, 1, 0);
    CTTensor* L = ct_tensor_sum(s, 0, 0);
    ct_tensor_backward(L);
    printf("dW = "); ct_tensor_print(layer->weight->grad);
    printf("db = "); ct_tensor_print(layer->bias->grad);

    CTTensor* params[2];
    size_t n = ct_linear_params(layer, params);
    printf("params: %zu, weight requires_grad %d, bias requires_grad %d\n",
           n, params[0]->requires_grad, params[1]->requires_grad);

    ct_tensor_free(x);
    ct_tensor_free(y);
    ct_tensor_free(x1);
    ct_tensor_free(y1);
    ct_tensor_free(s);
    ct_tensor_free(L);
    ct_linear_free(layer);
    printf("done\n");
    return 0;
}