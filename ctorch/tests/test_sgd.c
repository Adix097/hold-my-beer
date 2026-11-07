#include "ctorch.h"

int main(void) {
    size_t one[] = {1};

    float wv = 0.0f, cv = 3.0f;
    CTTensor* w = ct_tensor_from_data(&wv, 1, one);
    CTTensor* c = ct_tensor_from_data(&cv, 1, one);
    w->requires_grad = 1;
    CTTensor* params1[] = {w};
    CTSGD* opt = ct_sgd_new(params1, 1, 0.1f);

    for (int step = 1; step <= 50; step++) {
        CTTensor* d = ct_tensor_sub(w, c);
        CTTensor* loss = ct_tensor_mul(d, d);
        ct_tensor_backward(loss);
        if (step == 1)
            printf("grad = %.4f (expect -6)\n", w->grad->storage->data[0]);
        ct_sgd_step(opt);
        ct_sgd_zero_grad(opt);
        if (step == 1)
            printf("after 1 step: w = %.4f (expect 0.6)\n", w->storage->data[0]);
        if (step % 10 == 0)
            printf("step %2d: w = %.4f, loss = %.6f\n", step, w->storage->data[0],
                   loss->storage->data[0]);
        ct_tensor_free(d);
        ct_tensor_free(loss);
    }
    ct_sgd_free(opt);
    ct_tensor_free(w);
    ct_tensor_free(c);

    ct_manual_seed(3);
    CTLinear* layer = ct_linear_new(1, 1);
    CTTensor* params2[2];
    size_t np = ct_linear_params(layer, params2);
    CTSGD* opt2 = ct_sgd_new(params2, np, 0.5f);

    float xs[8], ys[8];
    for (int i = 0; i < 8; i++) {
        xs[i] = (float)i / 8.0f;
        ys[i] = 2.0f * xs[i] + 1.0f;
    }
    size_t s81[] = {8, 1};
    CTTensor* x = ct_tensor_from_data(xs, 2, s81);
    CTTensor* y = ct_tensor_from_data(ys, 2, s81);

    printf("\nlearning y = 2x + 1\n");
    for (int step = 0; step <= 3000; step++) {
        CTTensor* pred = ct_linear_forward(layer, x);
        CTTensor* diff = ct_tensor_sub(pred, y);
        CTTensor* sq = ct_tensor_mul(diff, diff);
        CTTensor* loss = ct_tensor_mean(sq, 0, 0);
        if (step % 1000 == 0)
            printf("step %4d: loss = %.6f\n", step, loss->storage->data[0]);
        ct_tensor_backward(loss);
        ct_sgd_step(opt2);
        ct_sgd_zero_grad(opt2);
        ct_tensor_free(pred);
        ct_tensor_free(diff);
        ct_tensor_free(sq);
        ct_tensor_free(loss);
    }
    printf("learned w = %.3f (expect 2), b = %.3f (expect 1)\n",
           layer->weight->storage->data[0], layer->bias->storage->data[0]);

    ct_sgd_free(opt2);
    ct_tensor_free(x);
    ct_tensor_free(y);
    ct_linear_free(layer);
    printf("done\n");
    return 0;
}