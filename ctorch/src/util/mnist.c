#include "ctorch.h"
#include <string.h>

static uint32_t read_u32_be(FILE* f) {
    unsigned char b[4];
    CT_CHECK(fread(b, 1, 4, f) == 4, "mnist: unexpected end of file (header)");
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3];
}

CTDataset* ct_mnist_load(const char* images_path, const char* labels_path) {
    FILE* fi = fopen(images_path, "rb");
    CT_CHECK(fi != NULL, "mnist: cannot open images file");
    FILE* fl = fopen(labels_path, "rb");
    CT_CHECK(fl != NULL, "mnist: cannot open labels file");

    CT_CHECK(read_u32_be(fi) == 0x00000803, "mnist: bad magic in images file");
    size_t n = read_u32_be(fi);
    size_t rows = read_u32_be(fi);
    size_t cols = read_u32_be(fi);

    CT_CHECK(read_u32_be(fl) == 0x00000801, "mnist: bad magic in labels file");
    CT_CHECK(read_u32_be(fl) == n, "mnist: image and label counts differ");

    CTDataset* d = calloc(1, sizeof *d);
    CT_CHECK(d != NULL, "out of memory (dataset)");
    d->n = n;
    d->rows = rows;
    d->cols = cols;

    size_t pixels = n * rows * cols;
    unsigned char* raw = malloc(pixels);
    CT_CHECK(raw != NULL, "out of memory (raw pixels)");
    CT_CHECK(fread(raw, 1, pixels, fi) == pixels, "mnist: truncated images file");

    d->images = malloc(pixels * sizeof(float));
    CT_CHECK(d->images != NULL, "out of memory (images)");
    for (size_t i = 0; i < pixels; i++) d->images[i] = (float)raw[i] / 255.0f;
    free(raw);

    d->labels = malloc(n);
    CT_CHECK(d->labels != NULL, "out of memory (labels)");
    CT_CHECK(fread(d->labels, 1, n, fl) == n, "mnist: truncated labels file");
    for (size_t i = 0; i < n; i++) CT_CHECK(d->labels[i] <= 9, "mnist: label out of range");

    fclose(fi);
    fclose(fl);
    return d;
}

void ct_dataset_free(CTDataset* d) {
    if (d == NULL) return;
    free(d->images);
    free(d->labels);
    free(d);
}

void ct_shuffle_indices(size_t* idx, size_t n) {
    for (size_t i = n; i-- > 1;) {
        size_t j = (size_t)(ct_rand_uniform() * (float)(i + 1)); // 0..i
        if (j > i) j = i; // guard against float rounding
        size_t tmp = idx[i];
        idx[i] = idx[j];
        idx[j] = tmp;
    }
}

void ct_dataset_batch(const CTDataset* d, const size_t* idx, size_t start, size_t count, CTTensor** x, CTTensor** t) {
    CT_CHECK(start + count <= d->n, "batch: range exceeds dataset");
    size_t dim = d->rows * d->cols;
    size_t xs[] = {count, dim};
    size_t ts[] = {count, 10};
    *x = ct_tensor_zeros(2, xs);
    *t = ct_tensor_zeros(2, ts);
    for (size_t b = 0; b < count; b++) {
        size_t src = idx[start + b];
        memcpy((*x)->storage->data + b * dim, d->images + src * dim, dim * sizeof(float));
        (*t)->storage->data[b * 10 + d->labels[src]] = 1.0f;
    }
}