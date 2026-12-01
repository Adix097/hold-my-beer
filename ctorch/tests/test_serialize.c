#include "ctorch.h"

static CTSequential* make_model(void) {
    CTSequential* m = ct_sequential_new();
    ct_sequential_add_linear(m, 4, 6);
    ct_sequential_add_relu(m);
    ct_sequential_add_linear(m, 6, 3);
    return m;
}

int main(void) {
    ct_manual_seed(1);
    CTSequential* a = make_model();
    ct_manual_seed(2);
    CTSequential* b = make_model();

    CTTensor *pa[8], *pb[8];
    size_t n = ct_sequential_params(a, pa);
    ct_sequential_params(b, pb);

    size_t sx[] = {5, 4};
    ct_manual_seed(9);
    CTTensor* x = ct_tensor_randn(2, sx);

    CTTensor* ya = ct_sequential_forward(a, x);
    CTTensor* yb = ct_sequential_forward(b, x);
    float before = 0;
    for (size_t i = 0; i < 15; i++) {
        before += (ya->storage->data[i] - yb->storage->data[i]) * (ya->storage->data[i] - yb->storage->data[i]);
    }

    printf("different seeds -> outputs differ: squared diff = %.4f (expect > 0)\n", before);

    ct_save_params("/tmp/ctorch_test.ctw", pa, n);
    ct_load_params("/tmp/ctorch_test.ctw", pb, n);

    CTTensor* yb2 = ct_sequential_forward(b, x);
    float after = 0;
    for (size_t i = 0; i < 15; i++) {
        after += (ya->storage->data[i] - yb2->storage->data[i]) * (ya->storage->data[i] - yb2->storage->data[i]);
    }
    
    printf("after save + load -> squared diff = %.8f (expect 0)\n", after);

    ct_tensor_free(x);
    ct_tensor_free(ya);
    ct_tensor_free(yb);
    ct_tensor_free(yb2);
    ct_sequential_free(a);
    ct_sequential_free(b);
    printf("done\n");
    return 0;
}