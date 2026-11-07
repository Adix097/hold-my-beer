# ctorch

A small C tensor and automatic differentiation library.

## Source layout

The public API is split into focused headers under `include/ctorch/`, while
implementations live in matching folders under `src/`:

- `core/` - storage and shared definitions
- `tensor/` - tensor allocation, indexing, and views
- `ops/` - tensor operations and reductions
- `autograd/` - computation graphs and backward passes
- `random/` - random number generation and initialization
- `loss/` - loss functions
- `gradcheck/` - numerical gradient checking
- `nn/` - layers and sequential models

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

Clean build files:

```sh
make clean
```

The project is still experimental and in progress