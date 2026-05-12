import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import math, sys

# ══════════════════════════════════════════════════════════════════════════════
# 0. Config
# ══════════════════════════════════════════════════════════════════════════════
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB     = 20          # tokens 0-19
SEQ_LEN   = 16          # sequence length
D_MODEL   = 64          # embedding dimension
N_HEADS   = 4           # attention heads  (D_MODEL // N_HEADS = 16)
D_FF      = 128         # feedforward inner dim
N_LAYERS  = 2           # transformer blocks
DROPOUT   = 0.1
BATCH     = 64
EPOCHS    = 100
LR        = 3e-4

print(f"Device : {DEVICE} | d_model={D_MODEL} | heads={N_HEADS} | layers={N_LAYERS}")

# ══════════════════════════════════════════════════════════════════════════════
# 1. Task — "copy" task: predict token[t+1] given token[0..t]
#    Input  : [a, b, c, d, …]   (SEQ_LEN tokens)
#    Target : [b, c, d, e, …]   (shifted by 1)
# ══════════════════════════════════════════════════════════════════════════════
def make_batch(batch_size=BATCH):
    seqs = torch.randint(0, VOCAB, (batch_size, SEQ_LEN + 1))
    x    = seqs[:, :-1]          # (B, SEQ_LEN)
    y    = seqs[:, 1:]           # (B, SEQ_LEN)  — next token at each position
    return x.to(DEVICE), y.to(DEVICE)

# ══════════════════════════════════════════════════════════════════════════════
# 2. Sinusoidal Positional Encoding
#    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
# ══════════════════════════════════════════════════════════════════════════════
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe  = torch.zeros(max_len, d_model)              # (max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)      # (max_len, 1)
        div = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )                                                 # (d_model/2,)
        pe[:, 0::2] = torch.sin(pos * div)               # even dims
        pe[:, 1::2] = torch.cos(pos * div)               # odd  dims
        pe = pe.unsqueeze(0)                              # (1, max_len, d_model)
        self.register_buffer("pe", pe)                   # not a parameter

    def forward(self, x):
        # x : (B, T, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

# ══════════════════════════════════════════════════════════════════════════════
# 3. Multi-Head Self-Attention
#    Q = XW_Q,  K = XW_K,  V = XW_V
#    head_i = softmax(QK^T / sqrt(d_k)) V
#    output  = concat(heads) W_O
# ══════════════════════════════════════════════════════════════════════════════
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k     = d_model // n_heads

        self.W_Q  = nn.Linear(d_model, d_model, bias=False)
        self.W_K  = nn.Linear(d_model, d_model, bias=False)
        self.W_V  = nn.Linear(d_model, d_model, bias=False)
        self.W_O  = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, _  = x.shape

        # Project and split into heads → (B, n_heads, T, d_k)
        Q = self.W_Q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B,H,T,T)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn   = self.drop(torch.softmax(scores, dim=-1))          # (B,H,T,T)

        # Weighted sum + concat heads
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, -1)  # (B,T,d)
        return self.W_O(out), attn

# ══════════════════════════════════════════════════════════════════════════════
# 4. Position-wise Feed-Forward
#    FFN(x) = ReLU(xW1 + b1)W2 + b2
# ══════════════════════════════════════════════════════════════════════════════
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)

# ══════════════════════════════════════════════════════════════════════════════
# 5. Transformer Block — Add & Norm (pre-norm variant for stability)
#    x = x + Attention(LayerNorm(x))
#    x = x + FFN(LayerNorm(x))
# ══════════════════════════════════════════════════════════════════════════════
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff   = FeedForward(d_model, d_ff, dropout)
        self.ln1  = nn.LayerNorm(d_model)
        self.ln2  = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention sublayer
        attn_out, attn_w = self.attn(self.ln1(x), mask)
        x = x + self.drop(attn_out)
        # Feed-forward sublayer
        x = x + self.drop(self.ff(self.ln2(x)))
        return x, attn_w

# ══════════════════════════════════════════════════════════════════════════════
# 6. Full Mini Transformer
# ══════════════════════════════════════════════════════════════════════════════
class MiniTransformer(nn.Module):
    def __init__(self, vocab, d_model, n_heads, d_ff, n_layers,
                 seq_len, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.pe    = PositionalEncoding(d_model, max_len=seq_len + 1,
                                        dropout=dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.ln_out = nn.LayerNorm(d_model)
        self.head   = nn.Linear(d_model, vocab)

        # Causal mask — upper triangle blocked so t can't see t+1
        mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
        self.register_buffer("causal_mask", mask)

        # Weight tying: embed ↔ output projection
        self.head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        # x : (B, T)
        T    = x.size(1)
        mask = self.causal_mask[:, :, :T, :T]
        emb  = self.pe(self.embed(x) * math.sqrt(D_MODEL))   # (B,T,d)

        attn_weights = []
        for block in self.blocks:
            emb, w = block(emb, mask)
            attn_weights.append(w)

        logits = self.head(self.ln_out(emb))                  # (B,T,vocab)
        return logits, attn_weights

# ══════════════════════════════════════════════════════════════════════════════
# 7. Training
# ══════════════════════════════════════════════════════════════════════════════
model = MiniTransformer(
    vocab=VOCAB, d_model=D_MODEL, n_heads=N_HEADS,
    d_ff=D_FF, n_layers=N_LAYERS, seq_len=SEQ_LEN,
    dropout=DROPOUT
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
print(f"Parameters : {n_params:,}\n")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)

# Warm-up + cosine decay scheduler
def lr_lambda(step):
    warmup = 400
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / max(1, EPOCHS * 10 - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))

scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

train_losses, val_losses = [], []
STEPS_PER_EPOCH = 10

print(f"{'Epoch':>6} {'Train Loss':>11} {'Val Loss':>10} {'LR':>10}")
print("=" * 42)

for epoch in range(1, EPOCHS + 1):
    # ── train ─────────────────────────────────────────────────────────────────
    model.train()
    ep_loss = 0.0
    for _ in range(STEPS_PER_EPOCH):
        x, y  = make_batch()
        logits, _ = model(x)                             # (B, T, vocab)
        loss  = criterion(logits.reshape(-1, VOCAB), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        ep_loss += loss.item()
    ep_loss /= STEPS_PER_EPOCH

    # ── val ───────────────────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        xv, yv   = make_batch(256)
        lv, _    = model(xv)
        val_loss = criterion(lv.reshape(-1, VOCAB), yv.reshape(-1)).item()

    train_losses.append(ep_loss)
    val_losses.append(val_loss)

    if epoch % 10 == 0:
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"{epoch:>6} {ep_loss:>11.4f} {val_loss:>10.4f} {cur_lr:>10.2e}")

goal_met = val_losses[-1] < 0.5
print(f"\nFinal val loss : {val_losses[-1]:.4f}  "
      f"{'✓ < 0.5 target met' if goal_met else '✗ above 0.5'}")

# ══════════════════════════════════════════════════════════════════════════════
# 8. Qualitative test — greedy next-token prediction
# ══════════════════════════════════════════════════════════════════════════════
model.eval()
test_seq = torch.randint(0, VOCAB, (1, SEQ_LEN)).to(DEVICE)
with torch.no_grad():
    logits, attn_w = model(test_seq)
    preds = logits.argmax(-1)[0]

print("\nSample sequence prediction")
print(f"  Input  : {test_seq[0].tolist()}")
print(f"  Target : {test_seq[0, 1:].tolist() + ['?']}")
print(f"  Pred   : {preds.tolist()}")

# ══════════════════════════════════════════════════════════════════════════════
# 9. Plots
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Exp 11 — Mini Transformer: Next-Token Prediction (Copy Task)",
             fontsize=14, fontweight="bold")

ep_x = np.arange(1, EPOCHS + 1)

# --- (0) Loss curves ---
ax = axes[0]
ax.plot(ep_x, train_losses, color="#2196F3", linewidth=2,   label="Train loss")
ax.plot(ep_x, val_losses,   color="#F44336", linewidth=1.8, label="Val loss",
        linestyle="--")
ax.axhline(0.5, color="#4CAF50", linestyle=":", linewidth=1.5, label="0.5 target")
ax.set_title("Training & Validation Loss")
ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss")
ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)

# --- (1) Attention map — last block, head 0, first sample ---
ax = axes[1]
attn_map = attn_w[-1][0, 0].cpu().numpy()    # last layer, head 0 (T, T)
im = ax.imshow(attn_map, cmap="Blues", aspect="auto", vmin=0, vmax=attn_map.max())
ax.set_title(f"Attention Map\n(layer {N_LAYERS}, head 1, test sample)")
ax.set_xlabel("Key position"); ax.set_ylabel("Query position")
plt.colorbar(im, ax=ax, fraction=0.046)

# --- (2) Positional encoding heatmap ---
ax = axes[2]
pe_module = model.pe
pe_vals   = pe_module.pe[0, :SEQ_LEN, :].cpu().numpy()   # (T, d_model)
im2 = ax.imshow(pe_vals.T, cmap="RdBu_r", aspect="auto")
ax.set_title("Sinusoidal Positional Encoding\n(d_model dims × sequence positions)")
ax.set_xlabel("Position"); ax.set_ylabel("Dimension")
plt.colorbar(im2, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig("mini_transformer.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → mini_transformer.png")

# ══════════════════════════════════════════════════════════════════════════════
# 10. Observations
# ══════════════════════════════════════════════════════════════════════════════
print(f"""
Architecture summary
─────────────────────────────────────────────────────────
Embedding    token → R^{D_MODEL} via nn.Embedding; scaled by
             sqrt(d_model) before adding PE (prevents PE
             from dominating at init).

Positional   sin/cos at geometrically spaced frequencies.
encoding     Dim 2i uses sin, dim 2i+1 uses cos.
             Allows model to compute relative positions
             via linear combinations.

Attention    Q,K,V projections split into {N_HEADS} heads of
             d_k={D_MODEL//N_HEADS}. Causal mask sets upper-triangle
             scores to -inf before softmax → zero attn
             weight on future tokens.

Add & Norm   Pre-norm (LN before sublayer) used here —
             more stable than post-norm at small scale.
             Residual stream preserves gradient flow.

FFN          Two linear layers with ReLU; d_ff={D_FF}=2×d.
             Operates position-wise (same weights each t).

Weight tie   head.weight == embed.weight — halves params,
             regularises output distribution.

Final loss   {val_losses[-1]:.4f}  |  target < 0.5  |  {'✓' if goal_met else '✗'}
─────────────────────────────────────────────────────────
""")

    
    
    