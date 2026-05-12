import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
# 0. A small but complete neural net (2-layer MLP)
#    forward + manual backward — exactly what gradient check verifies
# ══════════════════════════════════════════════════════════════════════════════
np.random.seed(0)

# Architecture: 3 → 4 → 1   (ReLU hidden, sigmoid output, BCE loss)
INPUT_DIM  = 3
HIDDEN_DIM = 4
OUTPUT_DIM = 1

def init_params():
    return {
        "W1": np.random.randn(HIDDEN_DIM, INPUT_DIM)  * 0.1,   # (4, 3)
        "b1": np.zeros((HIDDEN_DIM, 1)),                         # (4, 1)
        "W2": np.random.randn(OUTPUT_DIM, HIDDEN_DIM) * 0.1,   # (1, 4)
        "b2": np.zeros((OUTPUT_DIM, 1)),                         # (1, 1)
    }

# ── Activations ───────────────────────────────────────────────────────────────
def relu(z):    return np.maximum(0, z)
def drelu(z):   return (z > 0).astype(float)
def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# ══════════════════════════════════════════════════════════════════════════════
# 1. Forward pass — returns loss scalar
# ══════════════════════════════════════════════════════════════════════════════
def forward(params, X, y):
    """
    X : (INPUT_DIM, m)
    y : (1, m)
    Returns loss (scalar), cache
    """
    W1, b1 = params["W1"], params["b1"]
    W2, b2 = params["W2"], params["b2"]

    Z1 = W1 @ X + b1              # (4, m)
    A1 = relu(Z1)                 # (4, m)
    Z2 = W2 @ A1 + b2             # (1, m)
    A2 = sigmoid(Z2)              # (1, m)  — predicted probability

    # Binary cross-entropy
    m    = y.shape[1]
    A2c  = np.clip(A2, 1e-8, 1 - 1e-8)
    loss = -np.mean(y * np.log(A2c) + (1 - y) * np.log(1 - A2c))

    cache = (X, Z1, A1, Z2, A2)
    return loss, cache

# ══════════════════════════════════════════════════════════════════════════════
# 2. Backward pass — analytical gradients
# ══════════════════════════════════════════════════════════════════════════════
def backward(params, cache, y):
    X, Z1, A1, Z2, A2 = cache
    W2 = params["W2"]
    m  = y.shape[1]

    dZ2 = (A2 - y) / m            # sigmoid + BCE → clean derivative
    dW2 = dZ2 @ A1.T
    db2 = np.sum(dZ2, axis=1, keepdims=True)

    dA1 = W2.T @ dZ2
    dZ1 = dA1 * drelu(Z1)
    dW1 = dZ1 @ X.T
    db1 = np.sum(dZ1, axis=1, keepdims=True)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

# ══════════════════════════════════════════════════════════════════════════════
# 3. Parameter flattening utilities
# ══════════════════════════════════════════════════════════════════════════════
PARAM_KEYS = ["W1", "b1", "W2", "b2"]

def flatten(params):
    """Dict of arrays → 1-D numpy vector."""
    return np.concatenate([params[k].ravel() for k in PARAM_KEYS])

def unflatten(vec, params):
    """1-D vector → dict of arrays (same shapes as params)."""
    out, idx = {}, 0
    for k in PARAM_KEYS:
        size      = params[k].size
        out[k]    = vec[idx : idx + size].reshape(params[k].shape)
        idx      += size
    return out

def flatten_grads(grads):
    return np.concatenate([grads[k].ravel() for k in PARAM_KEYS])

# ══════════════════════════════════════════════════════════════════════════════
# 4. Numerical gradient — two-sided finite difference
#    df/dθ_i ≈ [ f(θ + ε e_i) − f(θ − ε e_i) ] / (2ε)
# ══════════════════════════════════════════════════════════════════════════════
def numerical_gradient(params, X, y, eps=1e-5):
    theta     = flatten(params)
    n         = theta.size
    num_grads = np.zeros(n)

    for i in range(n):
        # +ε
        theta_plus      = theta.copy(); theta_plus[i]  += eps
        loss_plus, _    = forward(unflatten(theta_plus,  params), X, y)
        # -ε
        theta_minus     = theta.copy(); theta_minus[i] -= eps
        loss_minus, _   = forward(unflatten(theta_minus, params), X, y)

        num_grads[i] = (loss_plus - loss_minus) / (2 * eps)

    return num_grads

# ══════════════════════════════════════════════════════════════════════════════
# 5. Relative error metric
#    rel_err = ||grad_analytical - grad_numerical|| /
#              (||grad_analytical|| + ||grad_numerical|| + 1e-8)
# ══════════════════════════════════════════════════════════════════════════════
def relative_error(a, n):
    return np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n) + 1e-8)

# ══════════════════════════════════════════════════════════════════════════════
# 6. Run gradient check
# ══════════════════════════════════════════════════════════════════════════════
# Tiny dataset: 3 features, 5 samples
m = 5
X = np.random.randn(INPUT_DIM, m)
y = (np.random.rand(1, m) > 0.5).astype(float)

params = init_params()

# Analytical gradients
loss, cache       = forward(params, X, y)
analytic_grads    = backward(params, cache, y)
analytic_vec      = flatten_grads(analytic_grads)

# Numerical gradients
numeric_vec       = numerical_gradient(params, X, y, eps=1e-5)

# Global relative error
global_err        = relative_error(analytic_vec, numeric_vec)

# Per-parameter relative errors
print("=" * 64)
print(f"{'Parameter':<8} {'Analytic norm':>15} {'Numeric norm':>14} {'Rel error':>12}")
print("=" * 64)

per_param_results = {}
idx = 0
for k in PARAM_KEYS:
    size  = params[k].size
    a_seg = analytic_vec[idx : idx + size]
    n_seg = numeric_vec [idx : idx + size]
    err   = relative_error(a_seg, n_seg)
    per_param_results[k] = err
    status = "✓" if err < 1e-5 else "✗"
    print(f"{k:<8} {np.linalg.norm(a_seg):>15.6e} "
          f"{np.linalg.norm(n_seg):>14.6e} "
          f"{err:>11.2e}  {status}")
    idx += size

print("=" * 64)
print(f"{'GLOBAL':<8} {np.linalg.norm(analytic_vec):>15.6e} "
      f"{np.linalg.norm(numeric_vec):>14.6e} "
      f"{global_err:>11.2e}  {'✓' if global_err < 1e-5 else '✗'}")
print("=" * 64)
print(f"\nGradient check {'PASSED ✓' if global_err < 1e-5 else 'FAILED ✗'}  "
      f"(threshold = 1e-5, got {global_err:.2e})\n")

# ══════════════════════════════════════════════════════════════════════════════
# 7. Element-wise comparison (first 20 params)
# ══════════════════════════════════════════════════════════════════════════════
print(f"{'Idx':<6} {'Analytical':>14} {'Numerical':>14} {'Abs diff':>13} {'Rel err':>11}")
print("-" * 62)
for i in range(min(20, len(analytic_vec))):
    a   = analytic_vec[i]
    n   = numeric_vec[i]
    err = abs(a - n) / (abs(a) + abs(n) + 1e-8)
    print(f"{i:<6} {a:>14.8f} {n:>14.8f} {abs(a-n):>13.2e} {err:>11.2e}")

# ══════════════════════════════════════════════════════════════════════════════
# 8. Deliberately break backward → show check catches it
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Injecting bug: dZ2 sign flipped (wrong gradient direction) ──\n")

def backward_buggy(params, cache, y):
    X, Z1, A1, Z2, A2 = cache
    W2 = params["W2"]
    m  = y.shape[1]
    dZ2 = -(A2 - y) / m          # ← BUG: sign flipped
    dW2 = dZ2 @ A1.T
    db2 = np.sum(dZ2, axis=1, keepdims=True)
    dA1 = W2.T @ dZ2
    dZ1 = dA1 * drelu(Z1)
    dW1 = dZ1 @ X.T
    db1 = np.sum(dZ1, axis=1, keepdims=True)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

buggy_grads  = backward_buggy(params, cache, y)
buggy_vec    = flatten_grads(buggy_grads)
buggy_err    = relative_error(buggy_vec, numeric_vec)
print(f"Relative error with buggy backward : {buggy_err:.2e}  "
      f"{'✓' if buggy_err < 1e-5 else '✗ BUG DETECTED'}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 9. Plot
# ══════════════════════════════════════════════════════════════════════════════
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Gradient Check — Analytical vs Numerical (Two-sided Finite Difference)",
             fontsize=14, fontweight="bold")

n_show = len(analytic_vec)
idx_x  = np.arange(n_show)

# --- (0) Overlay: analytical vs numerical ---
ax = axes[0]
ax.plot(idx_x, analytic_vec, color="#2196F3", linewidth=1.5,
        label="Analytical", alpha=0.9)
ax.plot(idx_x, numeric_vec,  color="#F44336", linewidth=1.2,
        label="Numerical",  linestyle="--", alpha=0.85)
ax.set_title("Gradient Values (all parameters)")
ax.set_xlabel("Flattened parameter index")
ax.set_ylabel("Gradient value")
ax.legend(fontsize=9); ax.grid(True, linestyle=":", alpha=0.5)

# --- (1) Absolute difference per element ---
ax = axes[1]
abs_diff = np.abs(analytic_vec - numeric_vec)
ax.semilogy(idx_x, abs_diff + 1e-16, color="#FF9800", linewidth=1.5)
ax.axhline(1e-5, color="#4CAF50", linestyle="--", linewidth=1.2, label="1e-5 threshold")
ax.set_title("Absolute Difference per Parameter")
ax.set_xlabel("Flattened parameter index")
ax.set_ylabel("|analytical − numerical|  (log scale)")
ax.legend(fontsize=9); ax.grid(True, linestyle=":", alpha=0.5)

# --- (2) Per-parameter relative error bar chart ---
ax = axes[2]
keys   = list(per_param_results.keys())
errors = [per_param_results[k] for k in keys]
colors = ["#4CAF50" if e < 1e-5 else "#F44336" for e in errors]
bars   = ax.bar(keys, errors, color=colors, edgecolor="black", linewidth=0.6)
ax.axhline(1e-5, color="#F44336", linestyle="--", linewidth=1.2, label="1e-5 threshold")
for bar, val in zip(bars, errors):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() * 1.3,
            f"{val:.1e}", ha="center", va="bottom", fontsize=9)
ax.set_yscale("log")
ax.set_title("Per-parameter Relative Error")
ax.set_ylabel("Relative error (log scale)")
ax.legend(fontsize=9); ax.grid(axis="y", linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("gradient_check.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → gradient_check.png")

# ══════════════════════════════════════════════════════════════════════════════
# 10. Observations
# ══════════════════════════════════════════════════════════════════════════════
print(f"""
Observations
─────────────────────────────────────────────────────────
Two-sided FD  f(θ+ε) - f(θ-ε) / 2ε cancels the O(ε)
              error term; error is O(ε²) ≈ 1e-10.
              One-sided f(θ+ε)-f(θ) / ε has O(ε) error
              — always use two-sided.

Threshold     rel_err < 1e-5  → backprop correct.
              1e-5 to 1e-3    → suspect; check activations.
              > 1e-3          → definite bug.

ε choice      Too small (< 1e-7): float32 cancellation
              dominates. Too large (> 1e-3): FD truncation
              error dominates. 1e-5 is the sweet spot.

Bug demo      Flipping dZ2 sign → rel_err = {buggy_err:.2e}
              Gradient check caught it immediately.

Cost          O(P) forward passes for P parameters.
              Only used for debugging — never in training.
              Disable dropout / BN before running check.
─────────────────────────────────────────────────────────
Global relative error : {global_err:.2e}  |  {'PASSED ✓' if global_err < 1e-5 else 'FAILED ✗'}
─────────────────────────────────────────────────────────
""")