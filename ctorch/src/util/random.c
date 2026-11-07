#include "ctorch.h"
#include <math.h>

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

void ct_manual_seed(uint64_t seed) {
    rng_state = seed ? seed : 0x9E3779B97F4A7C15ULL; // seed cannot be zero
}

static uint64_t next_u64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

float ct_rand_uniform(void) {
    return (float)(next_u64() >> 40) / 16777216.0f;
}

float ct_rand_normal(void) {
    float u1 = 1.0f - ct_rand_uniform();
    float u2 = ct_rand_uniform();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

CTTensor* ct_tensor_rand(size_t ndim, const size_t* shape) {
    CTTensor* t = ct_tensor_zeros(ndim, shape);
    size_t n = ct_tensor_numel(t);
    for (size_t i = 0; i < n; i++) t->storage->data[i] = ct_rand_uniform();
    return t;
}

CTTensor* ct_tensor_randn(size_t ndim, const size_t* shape) {
    CTTensor* t = ct_tensor_zeros(ndim, shape);
    size_t n = ct_tensor_numel(t);
    for (size_t i = 0; i < n; i++) t->storage->data[i] = ct_rand_normal();
    return t;
}

CTTensor* ct_tensor_he_init(size_t fan_in, size_t fan_out) {
    size_t shape[] = {fan_in, fan_out};
    CTTensor* t = ct_tensor_randn(2, shape);
    float std = sqrtf(2.0f / (float)fan_in);
    size_t n = ct_tensor_numel(t);
    for (size_t i = 0; i < n; i++) t->storage->data[i] *= std;
    t->requires_grad = 1;
    return t;
}