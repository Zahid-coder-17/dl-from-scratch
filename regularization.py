import numpy as np
import matplotlib.pyplot as plt

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(42)

# ── Dataset: binary classification, intentionally small → easy to overfit ─────
N, D = 300, 20          # 300 samples, 20 features (only 5 are informative)
X = np.random.randn(N, D)
true_w = np.array([1.5, -2.0, 1.0, 0.8, -1.2] + [0.0] * 15)
logits = X @ true_w
y = (logits + np.random.randn(N) * 0.5 > 0).astype(float).reshape(-1, 1)

# Train / val split
split = int(0.7 * N)
X_tr, X_val = X[:split], X[split:]
y_tr, y_val = y[:split], y[split:]

# ── Network architecture: D → 64 → 32 → 1  (sigmoid output) ─────────────────
def init_params():
    np.random.seed(0)
    return {
        "W1": np.random.randn(D,  64) * 0.01,
        "b1": np.zeros((1, 64)),
        "W2": np.random.randn(64, 32) * 0.01,
        "b2": np.zeros((1, 32)),
        "W3": np.random.randn(32,  1) * 0.01,
        "b3": np.zeros((1,  1)),
    }

def relu(z):      return np.maximum(0, z)
def drelu(z):     return (z > 0).astype(float)
def sigmoid(z):   return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def bce(y, yhat):
    yhat = np.clip(yhat, 1e-7, 1 - 1e-7)
    return -np.mean(y * np.log(yhat) + (1 - y) * np.log(1 - yhat))

# ── Forward pass (dropout-aware) ──────────────────────────────────────────────
def forward(p, X, training=True, drop_p=0.0):
    """Returns activations + masks needed for backprop."""
    Z1 = X  @ p["W1"] + p["b1"];  A1 = relu(Z1)
    M1 = None
    if training and drop_p > 0:
        M1 = (np.random.rand(*A1.shape) > drop_p) / (1 - drop_p)
        A1 = A1 * M1

    Z2 = A1 @ p["W2"] + p["b2"];  A2 = relu(Z2)
    M2 = None
    if training and drop_p > 0:
        M2 = (np.random.rand(*A2.shape) > drop_p) / (1 - drop_p)
        A2 = A2 * M2

    Z3 = A2 @ p["W3"] + p["b3"];  A3 = sigmoid(Z3)
    return Z1, A1, M1, Z2, A2, M2, Z3, A3

# ── Backward pass ─────────────────────────────────────────────────────────────
def backward(p, X, y, fwd, lam, mode, drop_p):
    Z1, A1, M1, Z2, A2, M2, Z3, A3 = fwd
    m = X.shape[0]

    dZ3 = (A3 - y) / m
    dW3 = A2.T @ dZ3
    db3 = dZ3.sum(axis=0, keepdims=True)

    dA2 = dZ3 @ p["W3"].T
    if drop_p > 0 and M2 is not None:
        dA2 = dA2 * M2
    dZ2 = dA2 * drelu(Z2)
    dW2 = A1.T @ dZ2
    db2 = dZ2.sum(axis=0, keepdims=True)

    dA1 = dZ2 @ p["W2"].T
    if drop_p > 0 and M1 is not None:
        dA1 = dA1 * M1
    dZ1 = dA1 * drelu(Z1)
    dW1 = X.T  @ dZ1
    db1 = dZ1.sum(axis=0, keepdims=True)

    # ── Regularization gradient additions ────────────────────────────────────
    if mode == "l2":
        dW1 += 2 * lam * p["W1"]
        dW2 += 2 * lam * p["W2"]
        dW3 += 2 * lam * p["W3"]
    elif mode == "l1":
        dW1 += lam * np.sign(p["W1"])
        dW2 += lam * np.sign(p["W2"])
        dW3 += lam * np.sign(p["W3"])

    return {"W1":dW1,"b1":db1,"W2":dW2,"b2":db2,"W3":dW3,"b3":db3}

# ── Training loop ─────────────────────────────────────────────────────────────
def train(mode="none", lam=0.001, drop_p=0.0, lr=0.01, epochs=300):
    """
    mode   : 'none' | 'l1' | 'l2' | 'dropout'
    lam    : regularization strength (L1/L2 only)
    drop_p : dropout probability (dropout only)
    """
    p = init_params()
    tr_hist, val_hist = [], []

    for ep in range(epochs):
        # ── forward + loss (train) ────────────────────────────────────────────
        fwd  = forward(p, X_tr, training=True, drop_p=drop_p)
        A3   = fwd[-1]
        loss = bce(y_tr, A3)

        # regularization penalty on loss
        if mode == "l2":
            loss += lam * (np.sum(p["W1"]**2) +
                           np.sum(p["W2"]**2) +
                           np.sum(p["W3"]**2))
        elif mode == "l1":
            loss += lam * (np.sum(np.abs(p["W1"])) +
                           np.sum(np.abs(p["W2"])) +
                           np.sum(np.abs(p["W3"])))

        # ── backward ─────────────────────────────────────────────────────────
        grads = backward(p, X_tr, y_tr, fwd, lam, mode, drop_p)
        for key in p:
            p[key] -= lr * grads[key]

        # ── validation (no dropout, no penalty) ───────────────────────────────
        _, _, _, _, _, _, _, A3_val = forward(p, X_val, training=False)
        val_loss = bce(y_val, A3_val)

        tr_hist.append(loss)
        val_hist.append(val_loss)

    return tr_hist, val_hist, p

# ── Run all experiments ───────────────────────────────────────────────────────
EPOCHS = 300
LAM    = 0.005
DROP_P = 0.4

print("Training … (4 runs)")
none_tr,    none_val,    _ = train("none",    lam=0,     drop_p=0,      epochs=EPOCHS)
l1_tr,      l1_val,      p_l1 = train("l1",  lam=LAM,   drop_p=0,      epochs=EPOCHS)
l2_tr,      l2_val,      p_l2 = train("l2",  lam=LAM,   drop_p=0,      epochs=EPOCHS)
drop_tr,    drop_val,    _    = train("dropout", lam=0,  drop_p=DROP_P, epochs=EPOCHS)
print("Done.\n")

# ── Final gap summary ─────────────────────────────────────────────────────────
print(f"{'Mode':<12} {'Train Loss':>11} {'Val Loss':>10} {'Gap':>8}")
print("=" * 45)
for name, tr, val in [
    ("No Reg",   none_tr,  none_val),
    ("L1",       l1_tr,    l1_val),
    ("L2",       l2_tr,    l2_val),
    ("Dropout",  drop_tr,  drop_val),
]:
    print(f"{name:<12} {tr[-1]:>11.4f} {val[-1]:>10.4f} {val[-1]-tr[-1]:>8.4f}")

# ── L1 sparsity check ─────────────────────────────────────────────────────────
w1_flat = p_l1["W1"].flatten()
print(f"\nL1  W1 sparsity: {(np.abs(w1_flat) < 1e-3).mean()*100:.1f}% near-zero weights")
w1_flat = p_l2["W1"].flatten()
print(f"L2  W1 sparsity: {(np.abs(w1_flat) < 1e-3).mean()*100:.1f}% near-zero weights")

# ── Plot ──────────────────────────────────────────────────────────────────────
epochs_x = np.arange(1, EPOCHS + 1)
configs = [
    ("No Regularization", none_tr,  none_val,  "#888888"),
    ("L1  (λ=0.005)",     l1_tr,    l1_val,    "#F44336"),
    ("L2  (λ=0.005)",     l2_tr,    l2_val,    "#2196F3"),
    (f"Dropout (p={DROP_P})", drop_tr, drop_val, "#4CAF50"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Regularization Comparison — Train vs Validation Loss",
             fontsize=14, fontweight="bold")
axes = axes.flatten()

for ax, (title, tr, val, color) in zip(axes, configs):
    ax.plot(epochs_x, tr,  label="Train", color=color, linewidth=2)
    ax.plot(epochs_x, val, label="Val",   color=color, linewidth=1.5,
            linestyle="--", alpha=0.75)
    gap = val[-1] - tr[-1]
    ax.set_title(f"{title}  |  gap = {gap:+.4f}", fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_ylim(0, max(max(tr), max(val)) * 1.15)

plt.tight_layout()
plt.savefig("regularization_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved → regularization_comparison.png")

# ── Observations ──────────────────────────────────────────────────────────────
print("""
Observations
─────────────────────────────────────────────────────────
No Reg    : Largest train/val gap — clear overfitting.
            Val loss diverges from train loss mid-training.

L1        : Pushes weights to exact zero → sparse W.
            Acts as implicit feature selection.
            Good when most inputs are irrelevant.

L2        : Shrinks all weights smoothly, none to zero.
            Smaller gap than no-reg, weights stay dense.
            Most common default regularizer.

Dropout   : Stochastic — train loss appears noisier.
            Inverted scaling keeps expected activations
            identical at inference. Strong regularizer
            for deep nets; less interpretable than L1/L2.
─────────────────────────────────────────────────────────
""")