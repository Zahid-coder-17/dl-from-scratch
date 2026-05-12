import numpy as np
import matplotlib.pyplot as plt

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(42)

# ══════════════════════════════════════════════════════════════════════════════
# 1. Dataset — sine wave
# ══════════════════════════════════════════════════════════════════════════════
T_total  = 800          # total time steps
seq_len  = 25           # BPTT truncation length
pred_len = 1            # predict 1 step ahead

t    = np.linspace(0, 8 * np.pi, T_total)
data = np.sin(t)        # shape (T_total,)

# Sliding-window sequences: X[i] → Y[i]
def make_sequences(data, seq_len):
    X, Y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        Y.append(data[i + seq_len])      # next-step target
    return np.array(X), np.array(Y)

X_all, Y_all = make_sequences(data, seq_len)   # (N, T), (N,)
N = X_all.shape[0]

split        = int(0.8 * N)
X_tr, Y_tr  = X_all[:split], Y_all[:split]
X_val, Y_val = X_all[split:], Y_all[split:]

# ══════════════════════════════════════════════════════════════════════════════
# 2. Vanilla RNN — parameters
# ══════════════════════════════════════════════════════════════════════════════
input_size  = 1
hidden_size = 64
output_size = 1

def init_params(scale=0.01):
    return {
        # RNN cell: h_t = tanh(Wxh @ x_t + Whh @ h_{t-1} + bh)
        "Wxh": np.random.randn(hidden_size, input_size)  * scale,
        "Whh": np.random.randn(hidden_size, hidden_size) * scale,
        "bh":  np.zeros((hidden_size, 1)),
        # Output layer: y_hat = Why @ h_T + by
        "Why": np.random.randn(output_size, hidden_size) * scale,
        "by":  np.zeros((output_size, 1)),
    }

p = init_params()

# ══════════════════════════════════════════════════════════════════════════════
# 3. Forward pass over T steps
# ══════════════════════════════════════════════════════════════════════════════
def forward(p, x_seq, h0=None):
    """
    x_seq : (T, input_size)  — one sequence
    returns y_hat scalar, hidden states list, pre-activations list
    """
    T = x_seq.shape[0]
    h = np.zeros((hidden_size, 1)) if h0 is None else h0.copy()

    hs   = {}           # h[t] for t = 0..T
    zs   = {}           # pre-tanh activations
    hs[-1] = h

    for t in range(T):
        x_t   = x_seq[t].reshape(input_size, 1)
        z_t   = p["Wxh"] @ x_t + p["Whh"] @ hs[t-1] + p["bh"]
        h_t   = np.tanh(z_t)
        hs[t] = h_t
        zs[t] = z_t

    y_hat = (p["Why"] @ hs[T-1] + p["by"]).item()
    return y_hat, hs, zs

# ══════════════════════════════════════════════════════════════════════════════
# 4. BPTT with gradient clipping
# ══════════════════════════════════════════════════════════════════════════════
def bptt(p, x_seq, y_target, clip=5.0):
    T     = x_seq.shape[0]
    y_hat, hs, zs = forward(p, x_seq)

    loss = 0.5 * (y_hat - y_target) ** 2      # MSE on single step

    # ── zero gradient accumulators ────────────────────────────────────────────
    dWxh = np.zeros_like(p["Wxh"])
    dWhh = np.zeros_like(p["Whh"])
    dbh  = np.zeros_like(p["bh"])
    dWhy = np.zeros_like(p["Why"])
    dby  = np.zeros_like(p["by"])

    # ── output layer gradients ────────────────────────────────────────────────
    dy      = (y_hat - y_target)               # scalar
    dWhy   += dy * hs[T-1].T
    dby    += dy
    dh_next = p["Why"].T * dy                  # (hidden_size, 1)

    # ── backprop through time ─────────────────────────────────────────────────
    for t in reversed(range(T)):
        dh   = dh_next
        dz   = dh * (1 - hs[t] ** 2)          # tanh derivative
        dbh += dz
        dWxh += dz @ x_seq[t].reshape(1, input_size)
        dWhh += dz @ hs[t-1].T
        dh_next = p["Whh"].T @ dz             # pass gradient to previous step

    # ── gradient clipping (by global norm) ───────────────────────────────────
    grads = [dWxh, dWhh, dbh, dWhy, dby]
    total_norm = np.sqrt(sum(np.sum(g**2) for g in grads))
    if total_norm > clip:
        factor = clip / total_norm
        grads  = [g * factor for g in grads]
    dWxh, dWhh, dbh, dWhy, dby = grads

    return loss, {"Wxh":dWxh,"Whh":dWhh,"bh":dbh,"Why":dWhy,"by":dby}

# ══════════════════════════════════════════════════════════════════════════════
# 5. Training loop (Adam for stability)
# ══════════════════════════════════════════════════════════════════════════════
lr      = 1e-3
epochs  = 50
beta1, beta2, eps = 0.9, 0.999, 1e-8

# Adam state
m_state = {k: np.zeros_like(v) for k, v in p.items()}
v_state = {k: np.zeros_like(v) for k, v in p.items()}
step    = 0

tr_losses, val_losses = [], []

for epoch in range(epochs):
    idx = np.random.permutation(len(X_tr))
    epoch_loss = 0.0

    for i in idx:
        step += 1
        loss, grads = bptt(p, X_tr[i].reshape(-1, 1), Y_tr[i])
        epoch_loss += loss

        # Adam update
        for k in p:
            m_state[k] = beta1 * m_state[k] + (1 - beta1) * grads[k]
            v_state[k] = beta2 * v_state[k] + (1 - beta2) * grads[k]**2
            m_hat = m_state[k] / (1 - beta1**step)
            v_hat = v_state[k] / (1 - beta2**step)
            p[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # validation loss
    val_loss = np.mean([
        bptt(p, X_val[i].reshape(-1, 1), Y_val[i])[0]
        for i in range(len(X_val))
    ])

    tr_losses.append(epoch_loss / len(X_tr))
    val_losses.append(val_loss)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d}/{epochs} | "
              f"Train Loss: {tr_losses[-1]:.6f} | "
              f"Val Loss:   {val_losses[-1]:.6f}")

# ══════════════════════════════════════════════════════════════════════════════
# 6. Inference — roll predictions over the test window
# ══════════════════════════════════════════════════════════════════════════════
# Use the last seq_len points of training data as the seed, then predict forward
seed      = data[split : split + seq_len].copy()
n_predict = len(X_val)

preds   = []
current = seed.copy()

for i in range(n_predict):
    y_hat, _, _ = forward(p, current.reshape(-1, 1))
    preds.append(y_hat)
    current = np.roll(current, -1)
    current[-1] = y_hat          # auto-regressive: feed prediction back in

preds   = np.array(preds)
targets = Y_val

# ══════════════════════════════════════════════════════════════════════════════
# 7. Plots
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(13, 9))
fig.suptitle("Vanilla RNN — Sine-Wave Prediction (NumPy / BPTT)",
             fontsize=14, fontweight="bold")

# --- Loss curves ---
ax = axes[0]
ax.plot(range(1, epochs+1), tr_losses,  label="Train Loss", color="#2196F3", linewidth=2)
ax.plot(range(1, epochs+1), val_losses, label="Val Loss",   color="#F44336",
        linewidth=1.8, linestyle="--")
ax.set_title("Training & Validation Loss (MSE)")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.legend()
ax.grid(True, linestyle=":", alpha=0.5)
ax.set_yscale("log")

# --- Predictions vs targets ---
ax2 = axes[1]
x_axis = np.arange(n_predict)
ax2.plot(x_axis, targets, label="Ground Truth",   color="#2196F3", linewidth=2)
ax2.plot(x_axis, preds,   label="RNN Prediction", color="#F44336",
         linewidth=1.8, linestyle="--", alpha=0.85)
ax2.set_title("Predictions vs Ground Truth (Test Window — Auto-regressive)")
ax2.set_xlabel("Time Step")
ax2.set_ylabel("sin(t)")
ax2.legend()
ax2.grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("rnn_sine_prediction.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → rnn_sine_prediction.png")

# ── Observations ──────────────────────────────────────────────────────────────
print(f"""
Observations
─────────────────────────────────────────────────────────
Cell eq.  : h_t = tanh(Wxh @ x_t + Whh @ h_(t-1) + bh)
            tanh keeps hidden state in [-1, 1].

BPTT      : Gradients flow back through all T=25 steps.
            Clipping by global norm (clip=5.0) prevents
            exploding gradients — essential for vanilla RNN.

Vanishing : Even at T=25, early-step gradients shrink.
            LSTM/GRU solve this via gating; vanilla RNN
            struggles with dependencies > ~10 steps.

Auto-reg  : Prediction errors compound over long horizons.
            First ~50 steps track well; later steps drift
            — expected behavior of vanilla RNN.
─────────────────────────────────────────────────────────
Final Val MSE : {val_losses[-1]:.6f}
─────────────────────────────────────────────────────────
""")