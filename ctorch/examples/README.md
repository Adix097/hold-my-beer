# Examples

These programs show how to use `ctorch` for training and inference. Run the
commands below from the `ctorch/` project directory; the MNIST programs resolve
their data and model files relative to the current working directory.

## Programs

| Program | What it demonstrates | Requirements |
| --- | --- | --- |
| [`xor.c`](./xor.c) | Trains a small two-layer network on the four XOR inputs with cross-entropy loss and Adam, then reports its predictions. | None |
| [`mnist.c`](./mnist.c) | Trains a 784-128-10 classifier for five epochs, reports loss, test accuracy, and training time, then saves the parameters. | MNIST IDX data files (see below) |
| [`predict.c`](./predict.c) | Loads the saved MNIST model, prints an image as ASCII art, and reports its predicted and true labels. | MNIST test data and a model saved by `mnist.c` |

## Build and run

The Makefile builds an example and runs it with the `example` target. For
example, to run XOR:

```sh
make example EXAMPLE=xor
```

To build without running, use the corresponding build target:

```sh
make build/examples/xor
```

Replace `xor` with `mnist` or `predict` to select another program. To build and
run all examples, use `make examples`.

## Running the MNIST examples

Both MNIST programs expect these files under `ctorch/data/`:

```text
data/train-images-idx3-ubyte
data/train-labels-idx1-ubyte
data/t10k-images-idx3-ubyte
data/t10k-labels-idx1-ubyte
```

Train the classifier first. This writes the learned parameters to
`mnist.ctw` in the current directory:

```sh
make example EXAMPLE=mnist
```

Then build and run the predictor. Its optional argument is the test-image
index; it defaults to `0`:

```sh
make build/examples/predict
./build/examples/predict 0
```

The default Makefile build uses GCC with C11, links `libm`, and enables
AddressSanitizer and UndefinedBehaviorSanitizer.
