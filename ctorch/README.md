# CTorch

A small deep learning framework written from scratch in C11: tensors, autograd, layers, optimizers. It has no dependencies beyond libc and libm.

It trains an MLP on MNIST to **97.5% test accuracy**, within about 13% of single-thread PyTorch's training time on the same model.

## Results

Same model for both: `784 -> 128 -> ReLU -> 10`, cross-entropy, Adam (lr 0.001), batch 64, 5 epochs, float32.
Machine: AMD Ryzen 7 7730U (8 cores / 16 threads, AVX2 + FMA), GCC 14.2, PyTorch 2.15.0+cpu, Linux 6.12.
Each configuration ran 5 times. Times cover training only (batch building, forward, backward, optimizer), not evaluation.

| | Train time, 5 epochs (median [min-max]) | Per epoch | Test accuracy |
|---|---|---|---|
| CTorch (1 thread) | 4.21 s [4.17-4.23] | 0.84 s | 97.50% |
| PyTorch (1 thread) | 3.73 s [3.69-3.78] | 0.74 s | 97.44% |
| PyTorch (16 threads) | 3.87 s [3.07-7.36] | 0.77 s | 97.43% |

Matmul microbenchmark, single thread, GFLOP/s (median of 7 samples):

| Size (MxKxN) | CTorch | PyTorch |
|---|---|---|
| 64x784x128 | 34.8 | 95.0 |
| 64x128x10 | 6.2 | 14.3 |
| 256x256x256 | 40.4 | 101.8 |
| 512x512x512 | 38.8 | 104.2 |

Reading the numbers:

- In isolation, PyTorch's matmul is about 2.5x faster. End to end, the gap is only about 13%. At batch 64 on a small model, matmul is only part of each step, and PyTorch pays per-op dispatch overhead that narrows its kernel advantage.
- CTorch's kernel is flat at 35-40 GFLOP/s because it is an auto-vectorized loop that loads and stores `C` on every FMA. PyTorch's kernel keeps register tiles of `C` and gets near this CPU's AVX2 peak. Register blocking is the main missing piece.
- 16 threads did not help and was erratic (3.07-7.36 s). Each batch is only 64 rows, so synchronization costs about as much as the work it saves. Laptop boost clocks also shift under load.

Caveats: one machine; PyTorch uses Kaiming-uniform init while CTorch uses He-normal, and the shuffles differ, so accuracy differs by about 0.06%.
Raw output is in `benchmarks/results_raw.txt`.

## Features

- Reference-counted storage with 64-byte alignment; tensors are strided views (transpose, permute, slice, select, reshape, expand share memory)
- Broadcasting, elementwise ops, reductions (sum, mean, max), strided 2-D matmul
- Reverse-mode autograd: graph recording, topological backward, broadcast-aware gradients
- Backward rules for add, sub, mul, div, neg, exp, log, sqrt, relu, sum, mean, matmul, and a fused numerically stable cross-entropy
- `Linear`, `Sequential`, SGD, Adam, He initialization, a reproducible xorshift RNG
- MNIST IDX loader with batching and shuffling; weight save/load
- `ct_gradcheck`: finite-difference gradient checking

Not implemented: convolutions, batched matmul, dtypes other than float32, GPU, dropout, batch norm, multithreading.

## Build and run

```bash
make test                          # all tests, with AddressSanitizer + UBSan
```

MNIST data (not in the repo):

```bash
mkdir -p data && cd data
BASE=https://storage.googleapis.com/cvdf-datasets/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -O $BASE/$f.gz && gunzip -f $f.gz
done
cd ..
```

Train (release build) and save the weights:

```bash
gcc -std=c11 -O3 -march=native -fno-math-errno -D_POSIX_C_SOURCE=200809L -Iinclude \
    $(find src -name '*.c') examples/mnist.c -o build/mnist_release -lm
./build/mnist_release
```

Classify one test image from the saved weights (prints the digit as ASCII art):

```bash
make example EXAMPLE=predict
./build/examples/predict 1234
```

Other examples: `make example EXAMPLE=xor`.

## How it works

```
Storage (flat floats, refcounted)
   ^
Tensor = storage + shape + strides + offset      transpose = swap strides, no copy
   ^                                             broadcast = stride 0
Ops (new tensor out, inputs never modified)
   ^
Autograd: each result records a node (op + inputs);
          backward walks the graph in reverse topological order,
          accumulating gradients with +=
   ^
nn (Linear, Sequential) + optim (SGD, Adam) + MNIST example
```

- Every op returns a new tensor and never mutates its inputs, which keeps the autograd graph valid. Optimizers are the one in-place exception.
- Tensor headers are reference counted, so the graph keeps intermediates alive until the loss is freed.
- Ops are generated from macros, so the inner loops contain plain arithmetic the compiler can inline and vectorize.

## Verification

- Every backward rule is checked against finite differences (`tests/test_gradcheck.c` and the per-op tests).
- All tests run under AddressSanitizer and UBSan; the suite is leak-free.
- Overflow-safe cross-entropy is tested with logits of +-1000.

## Optimization history

| Change | Seconds/epoch |
|---|---|
| Debug build (-O0, sanitizers) | 73 |
| Release build (-O3 -march=native) | 1.2 |
| Matmul reads strided operands (no transpose copies) | ~1.1-1.2 |
| Vectorizable Adam loop (`restrict`, hoisted constants, `-fno-math-errno`) | 0.8 |

## Layout

```
include/ctorch/   public headers (ctorch.h includes everything)
src/              core, ops, autograd, nn, optim, util
tests/            one executable per test
examples/         xor, mnist, predict
benchmarks/       c/ and python/ sources, run_all.sh, results_raw.txt
```

## Reproducing the benchmarks

```bash
python3 -m venv .venv && .venv/bin/pip install torch numpy --index-url https://download.pytorch.org/whl/cpu
bash benchmarks/run_all.sh
```