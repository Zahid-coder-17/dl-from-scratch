import numpy as np
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════════════════
# PART A — NumPy implementations (Exp 9a scratch)
# ══════════════════════════════════════════════════════════════════════════════

def conv2d_numpy(X, K, stride=1, padding=0):
    """
    X : (H, W)        — single-channel input
    K : (kH, kW)      — single kernel
    Returns feature map (H_out, W_out)
    """
    if padding > 0:
        X = np.pad(X, padding, mode="constant", constant_values=0)
    H, W   = X.shape
    kH, kW = K.shape
    H_out  = (H - kH) // stride + 1
    W_out  = (W - kW) // stride + 1
    out    = np.zeros((H_out, W_out))
    for i in range(H_out):
        for j in range(W_out):
            r, c      = i * stride, j * stride
            out[i, j] = np.sum(X[r:r+kH, c:c+kW] * K)
    return out

def max_pool2d_numpy(X, pool_size=2, stride=2):
    """
    X : (H, W)  — single-channel feature map
    Returns down-sampled (H_out, W_out)
    """
    H, W   = X.shape
    H_out  = (H - pool_size) // stride + 1
    W_out  = (W - pool_size) // stride + 1
    out    = np.zeros((H_out, W_out))
    for i in range(H_out):
        for j in range(W_out):
            r, c      = i * stride, j * stride
            out[i, j] = np.max(X[r:r+pool_size, c:c+pool_size])
    return out

# ── Quick sanity check on a 6×6 toy input ────────────────────────────────────
toy   = np.array([[1,2,3,0,1,2],
                  [4,5,6,1,0,1],
                  [7,8,9,2,1,0],
                  [1,2,3,3,2,1],
                  [0,1,2,4,5,6],
                  [3,2,1,7,8,9]], dtype=float)

edge_k = np.array([[-1,-1,-1],
                   [ 0, 0, 0],
                   [ 1, 1, 1]], dtype=float)   # horizontal edge detector

conv_out = conv2d_numpy(toy, edge_k, stride=1, padding=1)
pool_out = max_pool2d_numpy(conv_out, pool_size=2, stride=2)

print("NumPy conv2d  output shape :", conv_out.shape)   # (6,6) with padding=1
print("NumPy maxpool output shape :", pool_out.shape)   # (3,3)
print()

# ══════════════════════════════════════════════════════════════════════════════
# PART B — PyTorch CNN on MNIST (Exp 9b)
# ══════════════════════════════════════════════════════════════════════════════
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS     = 5
LR         = 1e-3

print(f"Device : {DEVICE}")

# ── Data ──────────────────────────────────────────────────────────────────────
tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))   # MNIST mean / std
])

train_ds = datasets.MNIST("./data", train=True,  download=True, transform=tf)
test_ds  = datasets.MNIST("./data", train=False, download=True, transform=tf)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ── Model : 2 conv layers + 2 FC layers ──────────────────────────────────────
class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Block 1: 1→32 feature maps, 3×3 kernel, same padding
        self.conv1 = nn.Conv2d(1,  32, kernel_size=3, padding=1)   # 28×28→28×28
        self.bn1   = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)                             # 28×28→14×14

        # Block 2: 32→64 feature maps
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)   # 14×14→14×14
        self.bn2   = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)                             # 14×14→7×7

        self.relu  = nn.ReLU(inplace=True)
        self.drop  = nn.Dropout(0.25)

        # FC layers: 64×7×7 = 3136 → 256 → 10
        self.fc1   = nn.Linear(64 * 7 * 7, 256)
        self.fc2   = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.drop(x.view(x.size(0), -1))   # flatten
        x = self.relu(self.fc1(x))
        return self.fc2(x)                       # raw logits (CrossEntropyLoss)

model = MnistCNN().to(DEVICE)
print(f"\nModel parameters : {sum(p.numel() for p in model.parameters()):,}")
print(model, "\n")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

# ── Training & evaluation helpers ────────────────────────────────────────────
def train_epoch(model, dl, opt, crit):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for X, y in dl:
        X, y = X.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        out  = model(X)
        loss = crit(out, y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * len(y)
        correct    += (out.argmax(1) == y).sum().item()
        n          += len(y)
    return total_loss / n, correct / n * 100

def evaluate(model, dl, crit):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for X, y in dl:
            X, y = X.to(DEVICE), y.to(DEVICE)
            out  = model(X)
            total_loss += crit(out, y).item() * len(y)
            correct    += (out.argmax(1) == y).sum().item()
            n          += len(y)
    return total_loss / n, correct / n * 100

# ── Training loop ─────────────────────────────────────────────────────────────
history = {"tr_loss":[], "tr_acc":[], "val_loss":[], "val_acc":[]}
print(f"{'Epoch':<7}{'Train Loss':>11}{'Train Acc':>11}{'Val Loss':>10}{'Val Acc':>10}")
print("=" * 50)

for ep in range(1, EPOCHS + 1):
    tr_loss, tr_acc   = train_epoch(model, train_dl, optimizer, criterion)
    val_loss, val_acc = evaluate(model, test_dl, criterion)
    scheduler.step()

    history["tr_loss"].append(tr_loss)
    history["tr_acc"].append(tr_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    print(f"{ep:<7}{tr_loss:>11.4f}{tr_acc:>10.2f}%"
          f"{val_loss:>10.4f}{val_acc:>9.2f}%")

final_acc = history["val_acc"][-1]
print(f"\nFinal test accuracy : {final_acc:.2f}%  "
      f"{'✓ ≥97%' if final_acc >= 97 else '✗ below 97%'}")

# ══════════════════════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Exp 9 — CNN from Scratch  |  NumPy ops + PyTorch MNIST",
             fontsize=14, fontweight="bold")

ep_x = np.arange(1, EPOCHS + 1)

# --- (0,0) Conv feature map visualisation ---
ax = axes[0, 0]
im = ax.imshow(conv_out, cmap="RdBu_r")
ax.set_title("NumPy conv2d  (edge kernel, padding=1)")
ax.set_xlabel("Width"); ax.set_ylabel("Height")
plt.colorbar(im, ax=ax, fraction=0.046)

# --- (0,1) Max-pool output ---
ax = axes[0, 1]
im2 = ax.imshow(pool_out, cmap="viridis")
ax.set_title("NumPy max_pool2d  (2×2, stride 2)")
ax.set_xlabel("Width"); ax.set_ylabel("Height")
plt.colorbar(im2, ax=ax, fraction=0.046)

# --- (0,2) Sample MNIST predictions ---
ax = axes[0, 2]
model.eval()
sample_imgs, sample_labels = next(iter(test_dl))
with torch.no_grad():
    preds = model(sample_imgs[:8].to(DEVICE)).argmax(1).cpu()
grid = sample_imgs[:8, 0].numpy()
combined = np.concatenate([grid[i] for i in range(8)], axis=1)
ax.imshow(combined, cmap="gray")
ax.set_title("Sample predictions  (pred | true)")
ax.set_xlabel("  |  ".join([f"{preds[i].item()}|{sample_labels[i].item()}"
                             for i in range(8)]), fontsize=8)
ax.set_yticks([])

# --- (1,0) Training & val loss ---
ax = axes[1, 0]
ax.plot(ep_x, history["tr_loss"],  color="#2196F3", linewidth=2,   label="Train loss")
ax.plot(ep_x, history["val_loss"], color="#F44336", linewidth=1.8, label="Val loss",
        linestyle="--")
ax.set_title("Loss curves"); ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy")
ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)

# --- (1,1) Accuracy curves ---
ax = axes[1, 1]
ax.plot(ep_x, history["tr_acc"],  color="#2196F3", linewidth=2,   label="Train acc")
ax.plot(ep_x, history["val_acc"], color="#F44336", linewidth=1.8, label="Val acc",
        linestyle="--")
ax.axhline(97, color="#4CAF50", linestyle=":", linewidth=1.5, label="97% target")
ax.set_title("Accuracy curves"); ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy %")
ax.set_ylim(95, 100); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)

# --- (1,2) Conv1 filter visualisation ---
ax = axes[1, 2]
filters = model.conv1.weight.data.cpu().numpy()   # (32, 1, 3, 3)
grid_f  = np.concatenate(
    [np.concatenate([filters[i+j*8, 0] for i in range(8)], axis=1)
     for j in range(4)], axis=0)
ax.imshow(grid_f, cmap="gray", interpolation="nearest")
ax.set_title("Learned conv1 filters  (32 × 3×3)")
ax.set_xticks([]); ax.set_yticks([])

plt.tight_layout()
plt.savefig("cnn_mnist.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → cnn_mnist.png")

# ── Observations ──────────────────────────────────────────────────────────────
print(f"""
Observations
─────────────────────────────────────────────────────────
NumPy conv2d  Slide kernel over input; element-wise
              multiply + sum at each position.
              padding=1 keeps spatial size identical.
              stride>1 downsamples without pooling.

NumPy maxpool Take max over each pool_size×pool_size
              window. Provides translation invariance
              and halves spatial dimensions.

PyTorch CNN   Conv→BN→ReLU→Pool repeated twice.
              BN stabilises training; Dropout(0.25)
              prevents FC-layer overfitting.

Accuracy      {final_acc:.2f}% — {'above' if final_acc>=97 else 'below'} 97% target.
              5 epochs sufficient due to Adam + LR decay.

Filters       Conv1 learns oriented edge detectors
              (horizontal, vertical, diagonal) in epoch 1;
              deeper layers combine these into shapes.
─────────────────────────────────────────────────────────
""")

    

    