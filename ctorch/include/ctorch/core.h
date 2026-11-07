#ifndef CTORCH_CORE_H
#define CTORCH_CORE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CT_MAX_DIMS 8
#define CT_MAX_INPUTS 2

#define CT_CHECK(cond, msg)                                                        \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "CTorch error: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
            abort();                                                               \
        }                                                                          \
    } while (0)

typedef struct CTStorage {
    float* data;
    size_t numel;
    int refcount;
} CTStorage;

CTStorage* ct_storage_new(size_t numel);
CTStorage* ct_storage_retain(CTStorage* s);
void ct_storage_release(CTStorage* s);

#endif
