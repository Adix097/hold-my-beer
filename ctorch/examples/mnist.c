#define BATCH 64
#define EPOCHS 5
#define _POSIX_C_SOURCE 200809L

#include "ctorch.h"
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t argmax_row(const float* row, size_t c) {
    size_t best = 0;
    for (size_t i = 1; i < c; i++) if (row[i] > row[best]) best = i;
    return best;
}

// Accuracy over a whole dataset, in chunks, without building graphs
static float evaluate(const CTSequential* model, const CTDataset* d) {
    size_t* idx = malloc(d->n * sizeof *idx);
    for (size_t i = 0; i < d->n; i++) idx[i] = i;
    size_t correct = 0;
    ct_grad_enabled = 0;
    for (size_t s = 0; s < d->n; s += 1000) {
        size_t cnt = (d->n - s < 1000) ? d->n - s : 1000;
        CTTensor *x, *t;
        ct_dataset_batch(d, idx, s, cnt, &x, &t);
        CTTensor* logits = ct_sequential_forward(model, x);

        for (size_t b = 0; b < cnt; b++) {
            if (argmax_row(logits->storage->data + b * 10, 10) == d->labels[idx[s + b]]) correct++;
        }
        
        ct_tensor_free(x);
        ct_tensor_free(t);
        ct_tensor_free(logits);
    }
    ct_grad_enabled = 1;
    free(idx);
    return (float)correct / (float)d->n;
}

int main(void) {
    ct_manual_seed(1);
    CTDataset* train = ct_mnist_load("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte");
    CTDataset* test = ct_mnist_load("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte");

    CTSequential* model = ct_sequential_new();
    ct_sequential_add_linear(model, 784, 128);
    ct_sequential_add_relu(model);
    ct_sequential_add_linear(model, 128, 10);
    CTTensor* params[8];
    size_t np = ct_sequential_params(model, params);
    CTAdam* opt = ct_adam_new(params, np, 0.001f);

    size_t* idx = malloc(train->n * sizeof *idx);
    for (size_t i = 0; i < train->n; i++) idx[i] = i;

    printf("untrained test accuracy: %.2f%% (expect ~10%%)\n", 100.0f * evaluate(model, test));

    double total_train = 0;
    float acc = 0;
    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        double t0 = now_sec();
        ct_shuffle_indices(idx, train->n);
        double loss_sum = 0;
        size_t batches = train->n / BATCH;
        for (size_t b = 0; b < batches; b++) {
            CTTensor *x, *t;
            ct_dataset_batch(train, idx, b * BATCH, BATCH, &x, &t);
            CTTensor* logits = ct_sequential_forward(model, x);
            CTTensor* loss = ct_tensor_cross_entropy(logits, t);
            loss_sum += loss->storage->data[0];
            ct_tensor_backward(loss);
            ct_adam_step(opt);
            ct_adam_zero_grad(opt);
            ct_tensor_free(x);
            ct_tensor_free(t);
            ct_tensor_free(logits);
            ct_tensor_free(loss);
        }
        double train_s = now_sec() - t0;
        total_train += train_s;
        acc = evaluate(model, test);
        printf("epoch %d: avg loss %.4f, test accuracy %.2f%%, train %.3fs\n", epoch, loss_sum / (double)batches, 100.0f * acc, train_s);
    }
    printf("RESULT train_s=%.3f acc=%.2f\n", total_train, 100.0f * acc);

    ct_save_params("mnist.ctw", params, np);
    printf("saved weights to mnist.ctw\n");

    free(idx);
    ct_adam_free(opt);
    ct_sequential_free(model);
    ct_dataset_free(train);
    ct_dataset_free(test);
    return 0;
}