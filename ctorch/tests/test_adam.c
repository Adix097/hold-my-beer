#include "ctorch.h"
#include <math.h>

/* L = 100*x^2 + 0.01*y^2 on a [2] parameter */
static CTTensor* scaled_loss(CTTensor* p) {
    float cv[] = {100.0f, 0.01f};
    size_t s2[] = {2};
    CTTensor* c = ct_tensor_from_data(cv, 1, s2);
    CTTensor* sq = ct_tensor_mul(p, p);
    CTTensor* w = ct_tensor_mul(sq, c);
    CTTensor* L = ct_tensor_sum(w, 0, 0);
    ct_tensor_free(c);
    ct_tensor_free(sq);
    ct_tensor_free(w);
    return L;
}

int main(void) {
    size_t s2[] = {2};

    // 1. First step by hand: step ~ lr * sign(grad), whatever the gradient size
    float init[] = {1.0f, 1.0f};
    CTTensor* p = ct_tensor_from_data(init, 1, s2);
    p->requires_grad = 1;
    CTTensor* ps[] = {p};
    CTAdam* adam = ct_adam_new(ps, 1, 0.1f);
    CTTensor* L = scaled_loss(p);
    ct_tensor_backward(L);
    printf("grads = [%.2f, %.2f] (expect [200, 0.02])\n",
           p->grad->storage->data[0], p->grad->storage->data[1]);
    ct_adam_step(adam);
    printf("after step 1: [%.4f, %.4f] (expect [0.9000, 0.9000])\n",
           p->storage->data[0], p->storage->data[1]);
    ct_tensor_free(L);
    ct_adam_zero_grad(adam);
    ct_adam_free(adam);
    ct_tensor_free(p);

    /* 2. Same badly scaled problem: Adam vs SGD, 200 steps */
    CTTensor* pa = ct_tensor_from_data(init, 1, s2);
    CTTensor* pg = ct_tensor_from_data(init, 1, s2);
    pa->requires_grad = 1;
    pg->requires_grad = 1;
    CTTensor* psa[] = {pa};
    CTTensor* psg[] = {pg};
    CTAdam* oa = ct_adam_new(psa, 1, 0.1f);
    CTSGD* og = ct_sgd_new(psg, 1, 0.009f);

    for (int step = 1; step <= 200; step++) {
        CTTensor* La = scaled_loss(pa);
        ct_tensor_backward(La);
        ct_adam_step(oa);
        ct_adam_zero_grad(oa);
        ct_tensor_free(La);

        CTTensor* Lg = scaled_loss(pg);
        ct_tensor_backward(Lg);
        ct_sgd_step(og);
        ct_sgd_zero_grad(og);
        ct_tensor_free(Lg);

        if (step == 1 || step % 50 == 0)
            printf("step %3d: adam = [%8.5f, %8.5f]   sgd = [%8.5f, %8.5f]\n", step,
                   pa->storage->data[0], pa->storage->data[1],
                   pg->storage->data[0], pg->storage->data[1]);
    }
    ct_adam_free(oa);
    ct_sgd_free(og);
    ct_tensor_free(pa);
    ct_tensor_free(pg);
    printf("done\n");
    return 0;
}