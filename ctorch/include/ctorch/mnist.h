#ifndef CTORCH_MNIST_H
#define CTORCH_MNIST_H

#include "ctorch/tensor.h"

typedef struct CTDataset {
    float* images;   // n * rows * cols, scaled to [0, 1]
    uint8_t* labels; // n, each 0..9
    size_t n;
    size_t rows, cols;
} CTDataset;

CTDataset* ct_mnist_load(const char* images_path, const char* labels_path);
void ct_dataset_free(CTDataset* d);

// Fisher-Yates shuffle of an index array
void ct_shuffle_indices(size_t* idx, size_t n);

// Build a batch from idx[start .. start+count)
// Outputs are new tensors the caller frees: x is [count, rows*cols], t is [count, 10] one-hot
void ct_dataset_batch(const CTDataset* d, const size_t* idx, size_t start, size_t count, CTTensor** x, CTTensor** t);

#endif