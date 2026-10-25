#include "ctorch.h"
#include <math.h>

static CTTensor* g_targets;

static CTTensor* f_ce(CTTensor* const* in) {
    return ct_tensor_cross_entropy(in[0], g_targets);
}

int main(void) {
    float z1[] = {0, 0}, t1[] = {1, 0};
    size_t s12[] = {1, 2};
    CTTensor* z = ct_tensor_from_data(z1, 2, s12);
    CTTensor* t = ct_tensor_from_data(t1, 2, s12);
    z->requires_grad = 1;
    CTTensor* L = ct_tensor_cross_entropy(z, t);
    printf("loss = %.4f (expect 0.6931)\n", L->storage->data[0]);
    ct_tensor_backward(L);
    printf("grad = "); ct_tensor_print(z->grad);
    ct_tensor_free(z); ct_tensor_free(t); ct_tensor_free(L);

    size_t s110[] = {1, 10};
    CTTensor* zz = ct_tensor_zeros(2, s110);
    float oh[10] = {0};
    oh[3] = 1.0f;
    CTTensor* tt = ct_tensor_from_data(oh, 2, s110);
    CTTensor* L2 = ct_tensor_cross_entropy(zz, tt);
    printf("10 classes, no information: loss = %.4f (expect 2.3026)\n", L2->storage->data[0]);
    ct_tensor_free(zz); ct_tensor_free(tt); ct_tensor_free(L2);

    float big[] = {1000, 0, -1000};
    float right[] = {1, 0, 0}, wrong[] = {0, 0, 1};
    size_t s13[] = {1, 3};
    CTTensor* zb = ct_tensor_from_data(big, 2, s13);
    CTTensor* tr = ct_tensor_from_data(right, 2, s13);
    CTTensor* tw = ct_tensor_from_data(wrong, 2, s13);
    CTTensor* Lr = ct_tensor_cross_entropy(zb, tr);
    CTTensor* Lw = ct_tensor_cross_entropy(zb, tw);
    printf("huge logits: right = %.1f (expect 0), wrong = %.1f (expect 2000)\n",
           Lr->storage->data[0], Lw->storage->data[0]);
    ct_tensor_free(zb); ct_tensor_free(tr); ct_tensor_free(tw);
    ct_tensor_free(Lr); ct_tensor_free(Lw);

    float zd[] = {0.5f, -1.0f, 2.0f, 0.1f,
                  1.5f, 0.3f, -0.7f, 0.0f,
                  -0.2f, 0.8f, 0.4f, 1.1f};

    float td[] = {0, 0, 1, 0,
                  1, 0, 0, 0,
                  0, 0, 0, 1};
                  
    size_t s34[] = {3, 4};
    CTTensor* zb2 = ct_tensor_from_data(zd, 2, s34);
    g_targets = ct_tensor_from_data(td, 2, s34);
    CTTensor* in[] = {zb2};
    float err = ct_gradcheck(f_ce, in, 1, 1e-2f);
    printf("gradcheck batch 3x4: worst error = %.5f  %s\n", err, err < 0.01f ? "OK" : "FAIL");
    ct_tensor_free(zb2);
    ct_tensor_free(g_targets);

    printf("done\n");
    return 0;
}