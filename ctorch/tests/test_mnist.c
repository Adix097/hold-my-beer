#include "ctorch.h"

int main(void) {
    CTDataset* d = ct_mnist_load("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte");
    printf("train: n=%zu, %zux%zu (expect 60000, 28x28)\n", d->n, d->rows, d->cols);

    CTDataset* te = ct_mnist_load("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte");
    printf("test:  n=%zu (expect 10000)\n", te->n);

    /* label histogram: each digit should appear roughly 6000 times */
    size_t hist[10] = {0};
    for (size_t i = 0; i < d->n; i++) hist[d->labels[i]]++;
    printf("label counts:");
    for (int c = 0; c < 10; c++) printf(" %zu", hist[c]);
    printf("\n");

    /* draw image 0 (it is a 5) */
    printf("\nimage 0, label %d:\n", d->labels[0]);
    for (size_t r = 0; r < 28; r++) {
        for (size_t c = 0; c < 28; c++) {
            float v = d->images[r * 28 + c];
            putchar(v > 0.6f ? '#' : v > 0.2f ? '+' : ' ');
        }
        putchar('\n');
    }

    /* pixel range */
    float lo = 1, hi = 0;
    for (size_t i = 0; i < 784 * 1000; i++) {
        if (d->images[i] < lo) lo = d->images[i];
        if (d->images[i] > hi) hi = d->images[i];
    }
    printf("\npixel range over first 1000 images: [%.2f, %.2f] (expect [0, 1])\n", lo, hi);

    /* batch of 4 from unshuffled indices: labels must match one-hot rows */
    size_t* idx = malloc(d->n * sizeof *idx);
    for (size_t i = 0; i < d->n; i++) idx[i] = i;
    CTTensor *x, *t;
    ct_dataset_batch(d, idx, 0, 4, &x, &t);
    printf("batch x shape [%zu, %zu], t shape [%zu, %zu]\n", x->shape[0], x->shape[1], t->shape[0], t->shape[1]);
    int ok = 1;
    for (size_t b = 0; b < 4; b++) {
        size_t hot = 0;
        for (size_t c = 0; c < 10; c++) if (t->storage->data[b * 10 + c] == 1.0f) hot = c;
        printf("row %zu: label %d, one-hot at %zu\n", b, d->labels[b], hot);
        if (hot != d->labels[b]) ok = 0;
    }
    printf("one-hot matches labels: %s\n", ok ? "yes" : "NO");
    ct_tensor_free(x);
    ct_tensor_free(t);

    /* shuffle must be a permutation: every index appears exactly once */
    ct_manual_seed(5);
    ct_shuffle_indices(idx, d->n);
    unsigned char* seen = calloc(d->n, 1);
    int perm = 1;
    for (size_t i = 0; i < d->n; i++) {
        if (seen[idx[i]]) perm = 0;
        seen[idx[i]] = 1;
    }
    printf("shuffle is a permutation: %s (first indices: %zu %zu %zu)\n", perm ? "yes" : "NO", idx[0], idx[1], idx[2]);

    free(seen);
    free(idx);
    ct_dataset_free(d);
    ct_dataset_free(te);
    printf("done\n");
    return 0;
}