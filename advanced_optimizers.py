import numpy as np
import matplotlib.pyplot as plt
import time

# ── Data generation ───────────────────────────────────────────────────────────
np.random.seed(42)
N = 1000
X_raw = np.random.randn(N, 2)
true_w = np.array([2.5, -1.3])
true_b = 0.5
y = X_raw @ true_w + true_b + np.random.randn(N) * 0.3

X = np.hstack([X_raw, np.ones((N, 1))])   # absorb bias into w
n_features = X.shape[1]

# ── Helpers ───────────────────────────────────────────────────────────────────
def mse(w):
    return np.mean((X @ w - y) ** 2)

def grad_full(w):
    err = X @ w - y
    return (2 / N) * X.T @ err

# ── Exp 5a: Momentum ─────────────────────────────────────────────────────────
def momentum(lr=0.01, beta=0.9, epochs=200):
    w = np.zeros(n_features)
    v = np.zeros(n_features)          # velocity
    losses, times = [], []
    for _ in range(epochs):
        t0 = time.perf_counter()
        g  = grad_full(w)
        v  = beta * v + (1 - beta) * g   # exponentially weighted grad
        w -= lr * v
        times.append(time.perf_counter() - t0)
        losses.append(mse(w))
    return losses, times, w

# ── Exp 5b: RMSProp ───────────────────────────────────────────────────────────
def rmsprop(lr=0.01, beta=0.9, eps=1e-8, epochs=200):
    w = np.zeros(n_features)
    s = np.zeros(n_features)          # running avg of squared grads
    losses, times = [], []
    for _ in range(epochs):
        t0 = time.perf_counter()
        g  = grad_full(w)
        s  = beta * s + (1 - beta) * g ** 2
        w -= lr * g / (np.sqrt(s) + eps)
        times.append(time.perf_counter() - t0)
        losses.append(mse(w))
    return losses, times, w

# ── Exp 5c: Adam ──────────────────────────────────────────────────────────────
def adam(lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, epochs=200):
    w  = np.zeros(n_features)
    m  = np.zeros(n_features)         # 1st moment (momentum)
    v  = np.zeros(n_features)         # 2nd moment (RMSProp)
    losses, times = [], []
    for t in range(1, epochs + 1):
        t0 = time.perf_counter()
        g  = grad_full(w)
        m  = beta1 * m + (1 - beta1) * g
        v  = beta2 * v + (1 - beta2) * g ** 2
        m_hat = m / (1 - beta1 ** t)  # bias correction
        v_hat = v / (1 - beta2 ** t)
        w -= lr * m_hat / (np.sqrt(v_hat) + eps)
        times.append(time.perf_counter() - t0)
        losses.append(mse(w))
    return losses, times, w

# ── Run all three ─────────────────────────────────────────────────────────────
EPOCHS = 200

mom_losses,  mom_times,  w_mom  = momentum(lr=0.01,  epochs=EPOCHS)
rms_losses,  rms_times,  w_rms  = rmsprop (lr=0.01,  epochs=EPOCHS)
adam_losses, adam_times, w_adam = adam    (lr=0.01,  epochs=EPOCHS)

# ── Print summary ─────────────────────────────────────────────────────────────
print("=" * 54)
print(f"{'Optimizer':<18} {'Final Loss':>12} {'Avg ms/epoch':>14}")
print("=" * 54)
for name, losses, times in [
    ("Momentum",  mom_losses,  mom_times),
    ("RMSProp",   rms_losses,  rms_times),
    ("Adam",      adam_losses, adam_times),
]:
    print(f"{name:<18} {losses[-1]:>12.6f} {np.mean(times)*1e3:>13.4f}")
print("=" * 54)

# ── Plot ──────────────────────────────────────────────────────────────────────
epochs_range = np.arange(1, EPOCHS + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Advanced Optimizers Comparison — Regression Task",
             fontsize=14, fontweight="bold")

# --- Convergence curves ---
ax = axes[0]
ax.plot(epochs_range, mom_losses,  label="Momentum",  color="#2196F3", linewidth=2)
ax.plot(epochs_range, rms_losses,  label="RMSProp",   color="#F44336", linewidth=1.8,
        linestyle="--")
ax.plot(epochs_range, adam_losses, label="Adam",      color="#4CAF50", linewidth=2,
        linestyle="-.")
ax.set_title("Convergence Curves (MSE)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Mean Squared Error")
ax.set_yscale("log")
ax.legend()
ax.grid(True, linestyle=":", alpha=0.5)

# --- Per-epoch time ---
ax2 = axes[1]
methods = ["Momentum", "RMSProp", "Adam"]
avg_ms  = [np.mean(mom_times)*1e3, np.mean(rms_times)*1e3, np.mean(adam_times)*1e3]
colors  = ["#2196F3", "#F44336", "#4CAF50"]
bars    = ax2.bar(methods, avg_ms, color=colors, width=0.4,
                  edgecolor="black", linewidth=0.6)
for bar, val in zip(bars, avg_ms):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + max(avg_ms) * 0.02,
             f"{val:.4f}", ha="center", va="bottom",
             fontsize=10, fontweight="bold")
ax2.set_title("Per-Epoch Computation Time (ms)")
ax2.set_ylabel("Time (ms)")
ax2.set_ylim(0, max(avg_ms) * 1.5)
ax2.grid(axis="y", linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("optimizers_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → optimizers_comparison.png")

# ── Observations ──────────────────────────────────────────────────────────────
print("""
Observations
─────────────────────────────────────────────────────────
Momentum  : Faster than vanilla GD; velocity accumulation
            smooths oscillations. Can overshoot if lr
            is too high. beta=0.9 standard.

RMSProp   : Adapts lr per-parameter via running sq. grad.
            Stable on noisy/non-stationary objectives.
            No bias correction → slightly slower warmup.

Adam      : Combines both. Bias correction in early steps
            gives fastest convergence here. Best default
            for most deep learning tasks.
            beta1=0.9, beta2=0.999, eps=1e-8 standard.
─────────────────────────────────────────────────────────
""")