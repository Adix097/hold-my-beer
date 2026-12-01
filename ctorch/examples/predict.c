#include "ctorch.h"
#include <math.h>

int main(int argc, char** argv) {
    size_t which = argc > 1 ? (size_t)atol(argv[1]) : 0;

    CTDataset* test = ct_mnist_load("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte");
    CT_CHECK(which < test->n, "predict: image index out of range");

    CTSequential* model = ct_sequential_new();
    ct_sequential_add_linear(model, 784, 128);
    ct_sequential_add_relu(model);
    ct_sequential_add_linear(model, 128, 10);
    CTTensor* params[8];
    size_t np = ct_sequential_params(model, params);
    ct_load_params("mnist.ctw", params, np);

    const float* img = test->images + which * 784;
    for (size_t r = 0; r < 28; r++) {
        for (size_t c = 0; c < 28; c++) {
            float v = img[r * 28 + c];
            putchar(v > 0.6f ? '#' : v > 0.2f ? '+' : ' ');
        }
        putchar('\n');
    }

    size_t xs[] = {1, 784};
    CTTensor* x = ct_tensor_from_data(img, 2, xs);
    ct_grad_enabled = 0;
    CTTensor* logits = ct_sequential_forward(model, x);
    ct_grad_enabled = 1;

    const float* z = logits->storage->data;
    size_t best = 0;
    for (size_t i = 1; i < 10; i++) if (z[i] > z[best]) best = i;
    float sum = 0;
    for (size_t i = 0; i < 10; i++) sum += expf(z[i] - z[best]);
    printf("\nprediction: %zu (confidence %.1f%%), true label: %d\n", best, 100.0f / sum, test->labels[which]);

    ct_tensor_free(x);
    ct_tensor_free(logits);
    ct_sequential_free(model);
    ct_dataset_free(test);
    return 0;
}