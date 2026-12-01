import sys, time, statistics
import torch

threads = int(sys.argv[1]) if len(sys.argv) > 1 else 1
torch.set_num_threads(threads)
print(f"torch {torch.__version__}, threads = {threads}")

def bench(M, K, N):
    A = torch.randn(M, K)
    B = torch.randn(K, N)
    flops = 2.0 * M * K * N

    for _ in range(3):
        A @ B

    t0 = time.perf_counter(); A @ B; one = time.perf_counter() - t0
    iters = int(0.05 / max(one, 1e-9)) + 1
    samples = []

    for _ in range(7):
        t = time.perf_counter()
        for _ in range(iters):
            A @ B
        samples.append((time.perf_counter() - t) / iters)
    
    samples.sort()
    print(f"matmul {M:4d}x{K:4d}x{N:4d}: median {flops / samples[3] * 1e-9:8.3f} GFLOP/s "f"(best {flops / samples[0] * 1e-9:8.3f})")

for shape in [(64, 784, 128), (64, 128, 10), (256, 256, 256), (512, 512, 512)]:
    bench(*shape)