import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ---------------------------------------------------
# Device
# ---------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using:", device)

# ---------------------------------------------------
# Small Text Corpus
# ---------------------------------------------------
text = """
deep learning is transforming artificial intelligence.
transformers are powerful neural networks.
attention mechanisms improve sequence learning.
language models generate human like text.
machine learning enables intelligent systems.
"""

# ---------------------------------------------------
# Character Vocabulary
# ---------------------------------------------------
chars = sorted(list(set(text)))

vocab_size = len(chars)

print("Vocabulary Size:", vocab_size)

# mappings
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

# encode / decode
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# tokenized dataset
data = torch.tensor(encode(text), dtype=torch.long)

# ---------------------------------------------------
# Hyperparameters
# ---------------------------------------------------
batch_size = 16
block_size = 32
max_iters = 2000
eval_interval = 200
learning_rate = 3e-4

n_embd = 64
n_heads = 4
n_layers = 4
dropout = 0.2

# ---------------------------------------------------
# Batch Loader
# ---------------------------------------------------
def get_batch():

    ix = torch.randint(len(data) - block_size, (batch_size,))

    x = torch.stack([data[i:i+block_size] for i in ix])

    y = torch.stack([data[i+1:i+block_size+1] for i in ix])

    return x.to(device), y.to(device)

# ---------------------------------------------------
# Single Attention Head
# ---------------------------------------------------
class Head(nn.Module):

    def __init__(self, head_size):

        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)

        self.query = nn.Linear(n_embd, head_size, bias=False)

        self.value = nn.Linear(n_embd, head_size, bias=False)

        # causal mask
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        # attention scores
        wei = q @ k.transpose(-2, -1)

        wei = wei * (k.shape[-1] ** -0.5)

        # causal masking
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float('-inf')
        )

        wei = F.softmax(wei, dim=-1)

        wei = self.dropout(wei)

        v = self.value(x)

        out = wei @ v

        return out

# ---------------------------------------------------
# Multi-Head Attention
# ---------------------------------------------------
class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):

        super().__init__()

        self.heads = nn.ModuleList(
            [Head(head_size) for _ in range(num_heads)]
        )

        self.proj = nn.Linear(n_embd, n_embd)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        out = torch.cat(
            [h(x) for h in self.heads],
            dim=-1
        )

        out = self.proj(out)

        out = self.dropout(out)

        return out

# ---------------------------------------------------
# Feed Forward Network
# ---------------------------------------------------
class FeedForward(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),

            nn.Linear(4 * n_embd, n_embd),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.net(x)

# ---------------------------------------------------
# Decoder Block
# ---------------------------------------------------
class Block(nn.Module):

    def __init__(self):

        super().__init__()

        head_size = n_embd // n_heads

        self.sa = MultiHeadAttention(
            n_heads,
            head_size
        )

        self.ffwd = FeedForward()

        self.ln1 = nn.LayerNorm(n_embd)

        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        # residual connection
        x = x + self.sa(self.ln1(x))

        x = x + self.ffwd(self.ln2(x))

        return x

# ---------------------------------------------------
# Decoder-Only Transformer
# ---------------------------------------------------
class GPT(nn.Module):

    def __init__(self):

        super().__init__()

        # token embeddings
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        # positional embeddings
        self.position_embedding_table = nn.Embedding(
            block_size,
            n_embd
        )

        # stacked decoder blocks
        self.blocks = nn.Sequential(
            *[Block() for _ in range(n_layers)]
        )

        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):

        B, T = idx.shape

        # token embeddings
        tok_emb = self.token_embedding_table(idx)

        # positional embeddings
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )

        x = tok_emb + pos_emb

        x = self.blocks(x)

        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.view(B * T, C)

            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    # ------------------------------------------------
    # Autoregressive Generation
    # ------------------------------------------------
    def generate(
        self,
        idx,
        max_new_tokens,
        top_k=None
    ):

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]

            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]

            # Top-k sampling
            if top_k is not None:

                values, indices = torch.topk(
                    logits,
                    top_k
                )

                probs = F.softmax(values, dim=-1)

                next_token = indices.gather(
                    -1,
                    torch.multinomial(probs, 1)
                )

            # Greedy decoding
            else:

                probs = F.softmax(logits, dim=-1)

                next_token = torch.argmax(
                    probs,
                    dim=-1,
                    keepdim=True
                )

            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx

# ---------------------------------------------------
# Initialize Model
# ---------------------------------------------------
model = GPT().to(device)

print(model)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# ---------------------------------------------------
# Training Loop
# ---------------------------------------------------
for iter in range(max_iters):

    xb, yb = get_batch()

    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    if iter % eval_interval == 0:

        print(f"Iteration {iter} | Loss: {loss.item():.4f}")

# ---------------------------------------------------
# Text Generation
# ---------------------------------------------------

# start token
context = torch.zeros((1, 1), dtype=torch.long).to(device)

# Greedy decoding
generated = model.generate(
    context,
    max_new_tokens=300
)

print("\n" + "="*60)
print("GREEDY GENERATED TEXT")
print(decode(generated[0].tolist()))

# ---------------------------------------------------
# Top-k Decoding
# ---------------------------------------------------
generated_topk = model.generate(
    context,
    max_new_tokens=300,
    top_k=5
)

print("\n" + "="*60)
print("TOP-K GENERATED TEXT")
print(decode(generated_topk[0].tolist()))