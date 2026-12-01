# ctorch

A small C tensor and automatic differentiation library.

## Source layout

The public API is split into focused headers under `include/ctorch/`, while
implementations live in matching folders under `src/`:

- `core/` - storage, tensor allocation, indexing, and views
- `ops/` - elementwise operations, reductions, matrix multiplication, and loss functions
- `autograd/` - computation graphs and backward passes
- `nn/` - linear layers and sequential models
- `util/` - random number generation, initialization, and gradient checking

Include `ctorch.h` for the complete backwards-compatible API, or include an
individual module header when only part of the library is needed.

## Build and test

```sh
make test
```

Run one test:

```sh
make test TEST=test_name
```

Run the XOR example:

```sh
make xor
```

Clean build files:

```sh
make clean
```

The project is still experimental and in progress