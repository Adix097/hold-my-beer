# Benchmarks

This directory contains matmul microbenchmarks and an MNIST training comparison
between `ctorch` and PyTorch. Run the commands from the `ctorch/` project
directory so the source, dataset, and output paths resolve correctly.

## Matrix multiplication

The C benchmark in [`c/bench_matmul.c`](./c/bench_matmul.c) measures four
matrix shapes, including the two fully connected layers used by the MNIST
example. It warms up each shape, targets roughly 50 ms per sample, and reports
median and best throughput in GFLOP/s.

Build and run the optimized C version:

```sh
mkdir -p build
gcc -std=c11 -O3 -march=native -fno-math-errno \
    -D_POSIX_C_SOURCE=200809L -Iinclude \
    $(find src -name '*.c' | sort) benchmarks/c/bench_matmul.c \
    -o build/bench_matmul -lm
./build/bench_matmul
```

The Python comparison in [`python/bench_matmul.py`](./python/bench_matmul.py)
uses PyTorch and the same shapes and sampling approach. It accepts an optional
number of PyTorch CPU threads (default: `1`):

```sh
python3 benchmarks/python/bench_matmul.py
python3 benchmarks/python/bench_matmul.py 16
```

Python matmul runs require PyTorch.

## MNIST training comparison

[`bench_mnist.py`](./bench_mnist.py) trains a 784-128-10 classifier for five
epochs with batch size 64 and Adam. Its optional argument sets PyTorch's CPU
thread count (default: `1`). It reports per-epoch training time and test
accuracy, followed by a `RESULT` line with total training time and final
accuracy.

The MNIST benchmark requires NumPy, PyTorch, and these IDX files:

```text
data/train-images-idx3-ubyte
data/train-labels-idx1-ubyte
data/t10k-images-idx3-ubyte
data/t10k-labels-idx1-ubyte
```

Run one PyTorch configuration with:

```sh
python3 benchmarks/bench_mnist.py 1
```

## Run the repeated comparison

[`run_all.sh`](./run_all.sh) builds an optimized `ctorch` MNIST executable,
then runs it and the PyTorch benchmark with 1 and 16 threads, five times each.
It prints a median and range summary and records system/compiler/library
information and each run in `benchmarks/results_raw.txt`.

```sh
bash benchmarks/run_all.sh
```

The runner requires GCC, Python 3 with NumPy and PyTorch, `lscpu`, and the MNIST
files listed above. It uses `.venv/bin/python` when that executable exists;
otherwise it uses `python3`. **Each run truncates and replaces
`benchmarks/results_raw.txt`.** The timings in that file are specific to the
machine and software versions recorded there, not a general performance
guarantee.
