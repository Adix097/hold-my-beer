import sys, time, struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

threads = int(sys.argv[1]) if len(sys.argv) > 1 else 1
torch.set_num_threads(threads)
torch.manual_seed(1)
BATCH, EPOCHS = 64, 5

def load(images_path, labels_path):
    with open(images_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 0x803
        x = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows * cols)
    with open(labels_path, "rb") as f:
        magic, n2 = struct.unpack(">II", f.read(8))
        assert magic == 0x801 and n2 == n
        y = np.frombuffer(f.read(), dtype=np.uint8)
    return (torch.from_numpy(x.astype(np.float32) / 255.0),
            torch.from_numpy(y.astype(np.int64)))

xtr, ytr = load("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte")
xte, yte = load("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte")

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(model.parameters(), lr=0.001)

def evaluate():
    with torch.no_grad():
        return (model(xte).argmax(1) == yte).float().mean().item()

total, acc = 0.0, 0.0
for epoch in range(1, EPOCHS + 1):
    t0 = time.perf_counter()
    perm = torch.randperm(xtr.shape[0])
    loss_sum, batches = 0.0, xtr.shape[0] // BATCH
    for b in range(batches):
        idx = perm[b * BATCH:(b + 1) * BATCH]
        x, y = xtr[idx], ytr[idx] # batch building is timed
        loss = F.cross_entropy(model(x), y)
        loss_sum += loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    train_s = time.perf_counter() - t0
    total += train_s
    acc = evaluate()
    print(f"epoch {epoch}: avg loss {loss_sum / batches:.4f}, "
          f"test accuracy {100 * acc:.2f}%, train {train_s:.3f}s")
print(f"RESULT train_s={total:.3f} acc={100 * acc:.2f}")