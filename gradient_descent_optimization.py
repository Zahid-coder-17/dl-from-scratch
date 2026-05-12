import numpy as np
import matplotlib.pyplot as plt
import time

# ── Data generation ──────────────────────────────────────────────────────────
np.random.seed(42)
N = 1000
X_raw = np.random.randn(N, 2)
true_w = np.array([2.5, -1.3])
true_b = 0.5
y = X_raw @ true_w + true_b + np.random.randn(N) * 0.3  # y = Xw + b + noise

# Add bias column: shape (N, 3)
X = np.hstack([X_raw, np.ones((N, 1))])
n_features = X.shape[1]

# ── Helpers ───────────────────────────────────────────────────────────────────
def mse(X, y, w):
    return np.mean((X @ w - y) ** 2)

def grad(X_batch, y_batch, w):
    """MSE gradient: (2/B) * X^T(Xw - y)"""
    err = X_batch @ w - y_batch
    return (2 / len(y_batch)) * X_batch.T @ err

# ── Exp 4a: Batch Gradient Descent ───────────────────────────────────────────
def batch_gd(X, y, lr=0.01, epochs=200):
    w = np.zeros(n_features)
    losses, times = [], []
    for _ in range(epochs):
        t0 = time.perf_counter()
        w -= lr * grad(X, y, w)
        times.append(time.perf_counter() - t0)
        losses.append(mse(X, y, w))
    return losses, times, w

# ── Exp 4b: Stochastic Gradient Descent ──────────────────────────────────────
def sgd(X, y, lr=0.01, epochs=200):
    w = np.zeros(n_features)
    losses, times = [], []
    for _ in range(epochs):
        t0 = time.perf_counter()
        idx = np.random.randint(N)
        w -= lr * grad(X[idx:idx+1], y[idx:idx+1], w)
        times.append(time.perf_counter() - t0)
        losses.append(mse(X, y, w))
    return losses, times, w

# ── Exp 4c: Mini-Batch Gradient Descent (B=32) ───────────────────────────────
def mini_batch_gd(X, y, lr=0.01, epochs=200, B=32):
    w = np.zeros(n_features)
    losses, times = [], []
    for _ in range(epochs):
        t0 = time.perf_counter()
        idx = np.random.choice(N, B, replace=False)
        w -= lr * grad(X[idx], y[idx], w)
        times.append(time.perf_counter() - t0)
        losses.append(mse(X, y, w))
    return losses, times, w

# ── Run all three ─────────────────────────────────────────────────────────────
EPOCHS = 200
LR     = 0.05

batch_losses, batch_times, w_batch = batch_gd(X, y, lr=LR, epochs=EPOCHS)
sgd_losses,   sgd_times,   w_sgd   = sgd(X, y, lr=LR, epochs=EPOCHS)
mb_losses,    mb_times,    w_mb    = mini_batch_gd(X, y, lr=LR, epochs=EPOCHS)

# ── Print timing summary ──────────────────────────────────────────────────────
print("=" * 50)
print(f"{'Method':<18} {'Final Loss':>12} {'Avg ms/epoch':>14}")
print("=" * 50)
print(f"{'Batch GD':<18} {batch_losses[-1]:>12.5f} {np.mean(batch_times)*1e3:>13.4f}")
print(f"{'SGD':<18} {sgd_losses[-1]:>12.5f} {np.mean(sgd_times)*1e3:>13.4f}")
print(f"{'Mini-Batch (B=32)':<18} {mb_losses[-1]:>12.5f} {np.mean(mb_times)*1e3:>13.4f}")
print("=" * 50)

# ── Plot ──────────────────────────────────────────────────────────────────────
epochs_range = np.arange(1, EPOCHS + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Gradient Descent Comparison — Regression Task", fontsize=14, fontweight="bold")

# --- Loss curves ---
ax = axes[0]
ax.plot(epochs_range, batch_losses, label="Batch GD",        color="#2196F3", linewidth=2)
ax.plot(epochs_range, sgd_losses,   label="SGD",             color="#F44336", linewidth=1.2,
        linestyle="--", alpha=0.85)
ax.plot(epochs_range, mb_losses,    label="Mini-Batch B=32", color="#4CAF50", linewidth=1.5,
        linestyle="-.")
ax.set_title("Loss Curves (MSE)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Mean Squared Error")
ax.legend()
ax.grid(True, linestyle=":", alpha=0.5)
ax.set_yscale("log")

# --- Per-epoch time ---
ax2 = axes[1]
methods = ["Batch GD", "SGD", "Mini-Batch\n(B=32)"]
avg_ms  = [np.mean(batch_times)*1e3, np.mean(sgd_times)*1e3, np.mean(mb_times)*1e3]
colors  = ["#2196F3", "#F44336", "#4CAF50"]
bars    = ax2.bar(methods, avg_ms, color=colors, width=0.4, edgecolor="black", linewidth=0.6)
for bar, val in zip(bars, avg_ms):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0002,
             f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.set_title("Per-Epoch Computation Time (ms)")
ax2.set_ylabel("Time (ms)")
ax2.set_ylim(0, max(avg_ms) * 1.4)
ax2.grid(axis="y", linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("gradient_descent_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → gradient_descent_comparison.png")

# ── Observations ──────────────────────────────────────────────────────────────
print("""
Observations
─────────────────────────────────────────────────────────
Batch GD     : Smooth, monotonically decreasing loss.
               Slowest per epoch (full dataset scan).
               Most stable gradient estimate.

SGD          : Noisy loss curve; high variance updates.
               Fastest per epoch (single sample).
               Can escape shallow local minima due to noise.

Mini-Batch   : Best trade-off — lower variance than SGD,
               faster than Batch, GPU-friendly parallelism.
               B=32 is the industry-standard default.
─────────────────────────────────────────────────────────
""")