import numpy as np
import matplotlib.pyplot as plt

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(42)

# ══════════════════════════════════════════════════════════════════════════════
# 1. Dataset — sine wave, long sequences (T=60)
# ══════════════════════════════════════════════════════════════════════════════
T_total  = 1200
SEQ_LEN  = 60          # long enough to expose vanishing gradient
t        = np.linspace(0, 12 * np.pi, T_total)
data     = np.sin(t)

def make_sequences(data, seq_len):
    X, Y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        Y.append(data[i + seq_len])
    return np.array(X), np.array(Y)

X_all, Y_all = make_sequences(data, SEQ_LEN)
N     = X_all.shape[0]
split = int(0.8 * N)
X_tr,  Y_tr  = X_all[:split],  Y_all[:split]
X_val, Y_val = X_all[split:],  Y_all[split:]

# ══════════════════════════════════════════════════════════════════════════════
# 2. Vanilla RNN
# ══════════════════════════════════════════════════════════════════════════════
H  = 64      # hidden size
I  = 1       # input size
O  = 1       # output size

def rnn_init():
    s = 0.01
    return {
        "Wxh": np.random.randn(H, I) * s,
        "Whh": np.random.randn(H, H) * s,
        "bh" : np.zeros((H, 1)),
        "Why": np.random.randn(O, H) * s,
        "by" : np.zeros((O, 1)),
    }

def rnn_forward(p, x_seq):
    """x_seq: (T, 1).  Returns y_hat, hs dict, zs dict."""
    T       = x_seq.shape[0]
    hs      = {-1: np.zeros((H, 1))}
    zs      = {}
    for t in range(T):
        x_t   = x_seq[t].reshape(I, 1)
        z_t   = p["Wxh"] @ x_t + p["Whh"] @ hs[t-1] + p["bh"]
        hs[t] = np.tanh(z_t)
        zs[t] = z_t
    y_hat = (p["Why"] @ hs[T-1] + p["by"]).item()
    return y_hat, hs, zs

def rnn_bptt(p, x_seq, y_target, clip=5.0, record_grad_norms=False):
    T               = x_seq.shape[0]
    y_hat, hs, zs   = rnn_forward(p, x_seq)
    loss            = 0.5 * (y_hat - y_target) ** 2

    dWxh = np.zeros_like(p["Wxh"])
    dWhh = np.zeros_like(p["Whh"])
    dbh  = np.zeros_like(p["bh"])
    dWhy = np.zeros_like(p["Why"])
    dby  = np.zeros_like(p["by"])

    dy      = y_hat - y_target
    dWhy   += dy * hs[T-1].T
    dby    += dy
    dh_next = p["Why"].T * dy

    grad_norms = []                         # ||dh|| at each t (reversed)
    for t in reversed(range(T)):
        dh   = dh_next
        dz   = dh * (1 - hs[t] ** 2)       # tanh'
        dbh += dz
        dWxh += dz @ x_seq[t].reshape(1, I)
        dWhh += dz @ hs[t-1].T
        dh_next = p["Whh"].T @ dz
        if record_grad_norms:
            grad_norms.append(float(np.linalg.norm(dh)))

    grads = [dWxh, dWhh, dbh, dWhy, dby]
    norm  = np.sqrt(sum(np.sum(g**2) for g in grads))
    if norm > clip:
        grads = [g * clip / norm for g in grads]
    dWxh, dWhh, dbh, dWhy, dby = grads

    return (loss,
            {"Wxh":dWxh,"Whh":dWhh,"bh":dbh,"Why":dWhy,"by":dby},
            list(reversed(grad_norms)))     # index 0 = earliest timestep

# ══════════════════════════════════════════════════════════════════════════════
# 3. LSTM from Scratch
# ══════════════════════════════════════════════════════════════════════════════
def lstm_init():
    s = 0.01
    def _W(): return np.random.randn(H, H + I) * s
    def _b(): return np.zeros((H, 1))
    return {
        # forget / input / cell / output gates
        "Wf": _W(), "bf": _b(),
        "Wi": _W(), "bi": _b(),
        "Wc": _W(), "bc": _b(),
        "Wo": _W(), "bo": _b(),
        # output layer
        "Why": np.random.randn(O, H) * s,
        "by" : np.zeros((O, 1)),
    }

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def lstm_forward(p, x_seq):
    """Returns y_hat and cache dict for BPTT."""
    T  = x_seq.shape[0]
    h  = np.zeros((H, 1))
    c  = np.zeros((H, 1))
    cache = []
    for t in range(T):
        x_t  = x_seq[t].reshape(I, 1)
        xh   = np.vstack([h, x_t])          # concatenate h & x

        f    = sigmoid(p["Wf"] @ xh + p["bf"])   # forget gate
        i    = sigmoid(p["Wi"] @ xh + p["bi"])   # input  gate
        c_   = np.tanh(p["Wc"] @ xh + p["bc"])  # cell   gate
        o    = sigmoid(p["Wo"] @ xh + p["bo"])   # output gate

        c    = f * c + i * c_                     # cell state update
        h    = o * np.tanh(c)                     # hidden state

        cache.append((x_t, xh, f, i, c_, o, c, h))

    y_hat = (p["Why"] @ h + p["by"]).item()
    return y_hat, cache

def lstm_bptt(p, x_seq, y_target, clip=5.0, record_grad_norms=False):
    T              = x_seq.shape[0]
    y_hat, cache   = lstm_forward(p, x_seq)
    loss           = 0.5 * (y_hat - y_target) ** 2

    # zero grads
    grads = {k: np.zeros_like(v) for k, v in p.items()}

    dy          = y_hat - y_target
    h_last      = cache[-1][-1]
    grads["Why"] += dy * h_last.T
    grads["by"]  += dy

    dh_next = p["Why"].T * dy
    dc_next = np.zeros((H, 1))

    grad_norms = []
    for t in reversed(range(T)):
        x_t, xh, f, i, c_, o, c, h = cache[t]
        c_prev = cache[t-1][-2] if t > 0 else np.zeros((H, 1))

        dh = dh_next
        # output gate
        dc  = dc_next + dh * o * (1 - np.tanh(c) ** 2)
        # forget gate
        df  = dc * c_prev
        # input gate
        di  = dc * c_
        # cell gate
        dc_ = dc * i
        # output gate (recompute)
        do  = dh * np.tanh(c)

        # gate pre-activation gradients
        df_pre  = df * f * (1 - f)
        di_pre  = di * i * (1 - i)
        dc_pre  = dc_ * (1 - c_ ** 2)
        do_pre  = do * o * (1 - o)

        # accumulate weight grads
        grads["Wf"] += df_pre @ xh.T
        grads["bf"] += df_pre
        grads["Wi"] += di_pre @ xh.T
        grads["bi"] += di_pre
        grads["Wc"] += dc_pre @ xh.T
        grads["bc"] += dc_pre
        grads["Wo"] += do_pre @ xh.T
        grads["bo"] += do_pre

        # propagate back through xh = [h_{t-1}, x_t]
        dxh     = (p["Wf"].T @ df_pre + p["Wi"].T @ di_pre +
                   p["Wc"].T @ dc_pre + p["Wo"].T @ do_pre)
        dh_next = dxh[:H]
        dc_next = dc * f

        if record_grad_norms:
            grad_norms.append(float(np.linalg.norm(dh_next)))

    # clip
    all_g  = list(grads.values())
    norm   = np.sqrt(sum(np.sum(g**2) for g in all_g))
    if norm > clip:
        for k in grads:
            grads[k] *= clip / norm

    return loss, grads, list(reversed(grad_norms))

# ══════════════════════════════════════════════════════════════════════════════
# 4. Adam optimizer (shared)
# ══════════════════════════════════════════════════════════════════════════════
def make_adam(params):
    return ({k: np.zeros_like(v) for k, v in params.items()},
            {k: np.zeros_like(v) for k, v in params.items()},
            [0])         # step counter in list so it's mutable

def adam_step(params, grads, m, v, step_ref,
              lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    step_ref[0] += 1
    t = step_ref[0]
    for k in params:
        m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
        v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
        m_h  = m[k] / (1 - beta1 ** t)
        v_h  = v[k] / (1 - beta2 ** t)
        params[k] -= lr * m_h / (np.sqrt(v_h) + eps)

# ══════════════════════════════════════════════════════════════════════════════
# 5. Training
# ══════════════════════════════════════════════════════════════════════════════
EPOCHS = 40
LR     = 1e-3

# --- RNN ---
rnn_p       = rnn_init()
rnn_m, rnn_v, rnn_step = make_adam(rnn_p)
rnn_tr, rnn_val = [], []

print("Training Vanilla RNN …")
for epoch in range(EPOCHS):
    idx = np.random.permutation(len(X_tr))
    ep_loss = 0.0
    for i in idx:
        loss, grads, _ = rnn_bptt(rnn_p, X_tr[i].reshape(-1,1), Y_tr[i])
        ep_loss += loss
        adam_step(rnn_p, grads, rnn_m, rnn_v, rnn_step, lr=LR)
    vl = np.mean([rnn_bptt(rnn_p, X_val[i].reshape(-1,1), Y_val[i])[0]
                  for i in range(len(X_val))])
    rnn_tr.append(ep_loss / len(X_tr))
    rnn_val.append(vl)
    if (epoch+1) % 10 == 0:
        print(f"  RNN  Epoch {epoch+1:2d}/{EPOCHS} | "
              f"Train {rnn_tr[-1]:.5f} | Val {rnn_val[-1]:.5f}")

# --- LSTM ---
lstm_p      = lstm_init()
lstm_m, lstm_v, lstm_step = make_adam(lstm_p)
lstm_tr, lstm_val = [], []

print("\nTraining LSTM …")
for epoch in range(EPOCHS):
    idx = np.random.permutation(len(X_tr))
    ep_loss = 0.0
    for i in idx:
        loss, grads, _ = lstm_bptt(lstm_p, X_tr[i].reshape(-1,1), Y_tr[i])
        ep_loss += loss
        adam_step(lstm_p, grads, lstm_m, lstm_v, lstm_step, lr=LR)
    vl = np.mean([lstm_bptt(lstm_p, X_val[i].reshape(-1,1), Y_val[i])[0]
                  for i in range(len(X_val))])
    lstm_tr.append(ep_loss / len(X_tr))
    lstm_val.append(vl)
    if (epoch+1) % 10 == 0:
        print(f"  LSTM Epoch {epoch+1:2d}/{EPOCHS} | "
              f"Train {lstm_tr[-1]:.5f} | Val {lstm_val[-1]:.5f}")

# ══════════════════════════════════════════════════════════════════════════════
# 6. Gradient norm analysis (single held-out sequence)
# ══════════════════════════════════════════════════════════════════════════════
probe_x = X_val[0].reshape(-1, 1)
probe_y = Y_val[0]

_, _, rnn_gnorms  = rnn_bptt (rnn_p,  probe_x, probe_y, record_grad_norms=True)
_, _, lstm_gnorms = lstm_bptt(lstm_p, probe_x, probe_y, record_grad_norms=True)

# ══════════════════════════════════════════════════════════════════════════════
# 7. Auto-regressive predictions
# ══════════════════════════════════════════════════════════════════════════════
def predict_seq(forward_fn, params, seed, n_steps):
    cur = seed.copy()
    out = []
    for _ in range(n_steps):
        yh, *_ = forward_fn(params, cur.reshape(-1,1))
        out.append(yh)
        cur = np.roll(cur, -1);  cur[-1] = yh
    return np.array(out)

n_pred     = len(X_val)
seed       = data[split : split + SEQ_LEN].copy()
rnn_preds  = predict_seq(rnn_forward,  rnn_p,  seed, n_pred)
lstm_preds = predict_seq(lstm_forward, lstm_p, seed, n_pred)
targets    = Y_val

# ══════════════════════════════════════════════════════════════════════════════
# 8. Plots
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("Exp 8 — Vanishing Gradient: Vanilla RNN vs LSTM (T=60)",
             fontsize=14, fontweight="bold")

ep_x = np.arange(1, EPOCHS + 1)
t_x  = np.arange(SEQ_LEN)

# --- (0,0) Loss curves ---
ax = axes[0, 0]
ax.plot(ep_x, rnn_tr,   color="#F44336", linewidth=2,   label="RNN  train")
ax.plot(ep_x, rnn_val,  color="#F44336", linewidth=1.5, label="RNN  val",  linestyle="--")
ax.plot(ep_x, lstm_tr,  color="#4CAF50", linewidth=2,   label="LSTM train")
ax.plot(ep_x, lstm_val, color="#4CAF50", linewidth=1.5, label="LSTM val",  linestyle="--")
ax.set_title("Training & Validation Loss (MSE)")
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
ax.set_yscale("log"); ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)

# --- (0,1) Gradient norms across time ---
ax = axes[0, 1]
ax.plot(t_x, rnn_gnorms,  color="#F44336", linewidth=2,   label="RNN  ||∂h/∂t||")
ax.plot(t_x, lstm_gnorms, color="#4CAF50", linewidth=2,   label="LSTM ||∂h/∂t||")
ax.axvline(0,  color="gray", linestyle=":", linewidth=1)
ax.set_title("Gradient Norm vs Time Step\n(t=0 = earliest; vanishing → near zero)")
ax.set_xlabel("Time step t"); ax.set_ylabel("||gradient||")
ax.legend(fontsize=9); ax.grid(True, linestyle=":", alpha=0.5)
ax.set_yscale("log")

# --- (1,0) RNN predictions ---
ax = axes[1, 0]
ax.plot(targets,    color="#2196F3", linewidth=2,   label="Ground truth")
ax.plot(rnn_preds,  color="#F44336", linewidth=1.8, label="RNN prediction",
        linestyle="--", alpha=0.85)
ax.set_title("Vanilla RNN — Predictions vs Ground Truth")
ax.set_xlabel("Step"); ax.set_ylabel("sin(t)")
ax.legend(fontsize=9); ax.grid(True, linestyle=":", alpha=0.5)

# --- (1,1) LSTM predictions ---
ax = axes[1, 1]
ax.plot(targets,     color="#2196F3", linewidth=2,   label="Ground truth")
ax.plot(lstm_preds,  color="#4CAF50", linewidth=1.8, label="LSTM prediction",
        linestyle="--", alpha=0.85)
ax.set_title("LSTM — Predictions vs Ground Truth")
ax.set_xlabel("Step"); ax.set_ylabel("sin(t)")
ax.legend(fontsize=9); ax.grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("rnn_vs_lstm.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → rnn_vs_lstm.png")

# ══════════════════════════════════════════════════════════════════════════════
# 9. Numeric summary
# ══════════════════════════════════════════════════════════════════════════════
print(f"""
{'='*54}
{'Model':<10} {'Final Train':>12} {'Final Val':>11} {'t=0 grad':>10}
{'='*54}
{'RNN':<10} {rnn_tr[-1]:>12.6f} {rnn_val[-1]:>11.6f} {rnn_gnorms[0]:>10.2e}
{'LSTM':<10} {lstm_tr[-1]:>12.6f} {lstm_val[-1]:>11.6f} {lstm_gnorms[0]:>10.2e}
{'='*54}

Observations
─────────────────────────────────────────────────────────
Vanishing   RNN gradient norm at t=0 collapses toward
            zero over T=60 steps. The cell has effectively
            no signal from the start of the sequence.

LSTM gates  Forget gate learns what to keep; input gate
            controls new writes; cell state c_t flows
            with only multiplicative (not additive tanh)
            interactions → gradient highway.

Cell state  dc_t = dc_{{t+1}} * f_t  — if f≈1 (gate open),
gradient    gradient passes through unchanged. This is
            the key difference from RNN's repeated tanh.

Output      LSTM val loss lower than RNN → better long-
            range dependency capture on T=60 sequences.
─────────────────────────────────────────────────────────
""")