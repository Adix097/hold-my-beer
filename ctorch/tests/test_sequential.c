#include "ctorch.h"

int main(void) {
    ct_manual_seed(7);

    /* model: 3 -> 4 -> relu -> 2 */
    CTSequential* m = ct_sequential_new();
    ct_sequential_add_linear(m, 3, 4);
    ct_sequential_add_relu(m);
    ct_sequential_add_linear(m, 4, 2);

    CTTensor* params[8];
    size_t np = ct_sequential_params(m, params);
    printf("parameter tensors: %zu (expect 4)\n", np);

    /* forward on a batch of 5 */
    size_t sx[] = {5, 3};
    CTTensor* x = ct_tensor_randn(2, sx);
    CTTensor* logits = ct_sequential_forward(m, x);
    printf("logits shape = [%zu, %zu] (expect [5, 2])\n", logits->shape[0], logits->shape[1]);

    /* loss with labels: rows alternate class 0 / class 1 */
    float lab[] = {1,0, 0,1, 1,0, 0,1, 1,0};
    size_t sl[] = {5, 2};
    CTTensor* t = ct_tensor_from_data(lab, 2, sl);
    CTTensor* loss = ct_tensor_cross_entropy(logits, t);
    printf("initial loss = %.4f (near ln2 = 0.6931 for 2 classes)\n", loss->storage->data[0]);

    ct_tensor_backward(loss);
    size_t with_grad = 0;
    for (size_t i = 0; i < np; i++) if (params[i]->grad != NULL) with_grad++;
    printf("parameters that received a gradient: %zu (expect 4)\n", with_grad);
    printf("first weight grad shape = [%zu, %zu] (expect [3, 4])\n",
           params[0]->grad->shape[0], params[0]->grad->shape[1]);

    ct_tensor_free(x);
    ct_tensor_free(logits);
    ct_tensor_free(t);
    ct_tensor_free(loss);
    ct_sequential_free(m);
    printf("done\n");
    return 0;
}