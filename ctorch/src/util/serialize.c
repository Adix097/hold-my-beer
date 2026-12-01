#include "ctorch.h"

// Floats are written raw (assumes IEEE-754, true on all common platforms)

static void write_u32(FILE* f, uint32_t v) {
    unsigned char b[4] = {(unsigned char)(v), (unsigned char)(v >> 8),
                          (unsigned char)(v >> 16), (unsigned char)(v >> 24)};
    CT_CHECK(fwrite(b, 1, 4, f) == 4, "save: write failed");
}

static uint32_t read_u32(FILE* f) {
    unsigned char b[4];
    CT_CHECK(fread(b, 1, 4, f) == 4, "load: unexpected end of file");
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

void ct_save_params(const char* path, CTTensor* const* params, size_t n) {
    FILE* f = fopen(path, "wb");
    CT_CHECK(f != NULL, "save: cannot open file for writing");
    CT_CHECK(fwrite("CTW1", 1, 4, f) == 4, "save: write failed");
    write_u32(f, (uint32_t)n);
    
    for (size_t i = 0; i < n; i++) {
        CTTensor* p = params[i];
        write_u32(f, (uint32_t)p->ndim);
        for (size_t d = 0; d < p->ndim; d++) write_u32(f, (uint32_t)p->shape[d]);
        CTTensor* c = ct_tensor_contiguous(p);
        size_t numel = ct_tensor_numel(c);
        CT_CHECK(fwrite(c->storage->data + c->offset, sizeof(float), numel, f) == numel, "save: write failed");
        ct_tensor_free(c);
    }
    CT_CHECK(fclose(f) == 0, "save: close failed");
}

void ct_load_params(const char* path, CTTensor* const* params, size_t n) {
    FILE* f = fopen(path, "rb");
    CT_CHECK(f != NULL, "load: cannot open file");
    char magic[4];
    CT_CHECK(fread(magic, 1, 4, f) == 4 && magic[0] == 'C' && magic[1] == 'T' && magic[2] == 'W' && magic[3] == '1', "load: bad magic (not a CTorch weights file)");
    CT_CHECK(read_u32(f) == n, "load: tensor count differs from model");
    for (size_t i = 0; i < n; i++) {
        CTTensor* p = params[i];
        CT_CHECK(read_u32(f) == p->ndim, "load: ndim mismatch");
        for (size_t d = 0; d < p->ndim; d++) {
            CT_CHECK(read_u32(f) == p->shape[d], "load: shape mismatch");
        }    
        
        CT_CHECK(p->offset == 0 && ct_tensor_is_contiguous(p), "load: parameter must be contiguous with offset 0");
        
        size_t numel = ct_tensor_numel(p);
        CT_CHECK(fread(p->storage->data, sizeof(float), numel, f) == numel, "load: truncated file");
    }
    fclose(f);
}