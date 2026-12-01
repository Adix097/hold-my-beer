# hold-my-beer

Ambitious C projects with questionable cost-benefit
calculations. The plan is simple: pick an idea that probably does not need to
exist, then take it seriously enough to make it work.

## CTorch

A small deep-learning framework written from scratch in C11. It has tensors,
automatic differentiation, neural-network layers, and optimizers—and it can
train an MNIST classifier. Because apparently using an existing framework
would have been too sensible.

Refer to [CTorch README](./ctorch/README.md) for features, build
instructions, and technical details.

```sh
cd ctorch
make test
```

The [examples guide](./ctorch/examples/README.md) covers XOR and MNIST training
and prediction. The [benchmarks guide](./ctorch/benchmarks/README.md) explains
how to run the C and PyTorch comparisons.
