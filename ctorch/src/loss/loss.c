#include "ctorch.h"
#include <math.h>

// logits and targets are both [N, C]. Returns the mean loss as a 0-d tensor
CTTensor* ct_tensor_cross_entropy(const CTTensor* logits, const CTTensor* targets) {
    CT_CHECK(logits->ndim == 2 && targets->ndim == 2, "cross_entropy: need 2-d inputs");
    CT_CHECK(logits->shape[0] == targets->shape[0] && logits->shape[1] == targets->shape[1], "cross_entropy: shape mismatch");
    size_t N = logits->shape[0], C = logits->shape[1];

    CTTensor* z = ct_tensor_contiguous(logits);
    CTTensor* t = ct_tensor_contiguous(targets);

    const float* zd = z->storage->data + z->offset;
    const float* td = t->storage->data + t->offset;

    float total = 0.0f;
    for (size_t n = 0; n < N; n++) {
        const float* zr = zd + n * C;
        const float* tr = td + n * C;

        float m = zr[0];
        for (size_t c = 1; c < C; c++) if (zr[c] > m) m = zr[c];

        float sum = 0.0f, tsum = 0.0f, dot = 0.0f;
        for (size_t c = 0; c < C; c++) {
            sum += expf(zr[c] - m);
            tsum += tr[c];
            dot += tr[c] * zr[c];
        }
        float lse = m + logf(sum);
        total += lse * tsum - dot;
    }

    CTTensor* out = ct_tensor_zeros(0, NULL);
    out->storage->data[0] = total / (float)N;
    ct_tensor_free(z);
    ct_tensor_free(t);

    ct_record(out, "cross_entropy", logits, targets, ct_backward_cross_entropy);
    return out;
}

void ct_backward_cross_entropy(CTNode* node, const CTTensor* g, CTTensor** grads_in) {
    CTTensor* logits = node->inputs[0];
    CTTensor* targets = node->inputs[1];
    grads_in[0] = grads_in[1] = NULL; // labels never get a gradient
    if (!logits->requires_grad) return;

    size_t N = logits->shape[0], C = logits->shape[1];
    CTTensor* z = ct_tensor_contiguous(logits);
    CTTensor* t = ct_tensor_contiguous(targets);
    const float* zd = z->storage->data + z->offset;
    const float* td = t->storage->data + t->offset;
    float scale = g->storage->data[g->offset] / (float)N; // g is scalar

    CTTensor* out = ct_tensor_zeros(2, logits->shape);
    float* od = out->storage->data;
    
    for (size_t n = 0; n < N; n++) {
        const float* zr = zd + n * C;
        const float* tr = td + n * C;
        float* orow = od + n * C;

        float m = zr[0];
        for (size_t c = 1; c < C; c++) if (zr[c] > m) m = zr[c];
        float sum = 0.0f, tsum = 0.0f;

        for (size_t c = 0; c < C; c++) {
            orow[c] = expf(zr[c] - m);
            sum += orow[c];
            tsum += tr[c];
        }

        for (size_t c = 0; c < C; c++) {
            orow[c] = (orow[c] / sum * tsum - tr[c]) * scale;
        }
    }
    ct_tensor_free(z);
    ct_tensor_free(t);
    grads_in[0] = out;
}