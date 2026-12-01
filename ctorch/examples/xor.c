#include "ctorch.h"

int main(void) {
    ct_manual_seed(0);

    CTSequential* model = ct_sequential_new();
    ct_sequential_add_linear(model, 2, 8);
    ct_sequential_add_relu(model);
    ct_sequential_add_linear(model, 8, 2);

    CTTensor* params[8];
    size_t np = ct_sequential_params(model, params);
    CTAdam* opt = ct_adam_new(params, np, 0.05f);

    float xd[] = {0,0, 0,1, 1,0, 1,1};
    float td[] = {1,0, 0,1, 0,1, 1,0}; // one-hot: class 0 = "zero", class 1 = "one"
    size_t s42[] = {4, 2};
    CTTensor* x = ct_tensor_from_data(xd, 2, s42);
    CTTensor* t = ct_tensor_from_data(td, 2, s42);

    for (int step = 0; step <= 500; step++) {
        CTTensor* logits = ct_sequential_forward(model, x);
        CTTensor* loss = ct_tensor_cross_entropy(logits, t);
        if (step % 100 == 0) printf("step %3d: loss = %.5f\n", step, loss->storage->data[0]);
        ct_tensor_backward(loss);
        ct_adam_step(opt);
        ct_adam_zero_grad(opt);
        ct_tensor_free(logits);
        ct_tensor_free(loss);
    }

    // evaluate without building a graph
    ct_grad_enabled = 0;
    CTTensor* out = ct_sequential_forward(model, x);
    ct_grad_enabled = 1;
    int correct = 0;
    for (size_t i = 0; i < 4; i++) {
        float l0 = out->storage->data[i * 2], l1 = out->storage->data[i * 2 + 1];
        int pred = l1 > l0;
        int want = td[i * 2 + 1] > 0.5f;
        correct += (pred == want);
        printf("(%.0f, %.0f) -> predicted %d, expected %d\n", xd[i * 2], xd[i * 2 + 1], pred, want);
    }
    printf("accuracy: %d/4\n", correct);

    ct_tensor_free(out);
    ct_tensor_free(x);
    ct_tensor_free(t);
    ct_adam_free(opt);
    ct_sequential_free(model);
    return 0;
}