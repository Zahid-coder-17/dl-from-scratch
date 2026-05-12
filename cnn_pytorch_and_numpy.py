import numpy as np
import torch
import torch.nn as nn
import time
import matplotlib.pyplot as plt
import platform, sys

# ══════════════════════════════════════════════════════════════════════════════
# 0. Environment info
# ══════════════════════════════════════════════════════════════════════════════
DEVICE_GPU = torch.device("cuda" if torch.cuda.is_available() else None)
DEVICE_CPU = torch.device("cpu")

print("=" * 60)
print(f"Python   : {sys.version.split()[0]}")
print(f"PyTorch  : {torch.__version__}")
print(f"NumPy    : {np.__version__}")
print(f"Platform : {platform.processor()}")
print(f"GPU      : {torch.cuda.get_device_name(0) if DEVICE_GPU else 'Not available'}")
print("=" * 60, "\n")

# ══════════════════════════════════════════════════════════════════════════════
# 1. Shared test configuration
# ══════════════════════════════════════════════════════════════════════════════
RUNS        = 100
IN_CHANNELS = 1
OUT_CHANNELS = 32
KERNEL_SIZE  = 3
PADDING      = 1
H, W         = 28, 28
BATCH        = 1           # NumPy impl is single-image; PyTorch uses batch=1

np.random.seed(0)
torch.manual_seed(0)

# Shared weights & input (identical values for fair comparison)
np_input   = np.random.randn(H, W).astype(np.float32)           # (28, 28)
np_kernels = np.random.randn(OUT_CHANNELS,
                              KERNEL_SIZE, KERNEL_SIZE).astype(np.float32)  # (32,3,3)
np_bias    = np.random.randn(OUT_CHANNELS).astype(np.float32)

# PyTorch tensors (CPU)
pt_input_cpu  = torch.from_numpy(np_input).unsqueeze(0).unsqueeze(0)  # (1,1,28,28)
pt_kernel_cpu = torch.from_numpy(np_kernels).unsqueeze(1)              # (32,1,3,3)
pt_bias_cpu   = torch.from_numpy(np_bias)

# PyTorch tensors (GPU, if available)
if DEVICE_GPU:
    pt_input_gpu  = pt_input_cpu.to(DEVICE_GPU)
    pt_kernel_gpu = pt_kernel_cpu.to(DEVICE_GPU)
    pt_bias_gpu   = pt_bias_cpu.to(DEVICE_GPU)

# ══════════════════════════════════════════════════════════════════════════════
# 2. Exp 10a — NumPy conv2d (pure Python loops)
# ══════════════════════════════════════════════════════════════════════════════
def conv2d_numpy(X, kernels, bias, stride=1, padding=1):
    """
    X       : (H, W)               — single-channel input
    kernels : (C_out, kH, kW)      — one kernel per output channel
    bias    : (C_out,)
    Returns : (C_out, H_out, W_out)
    """
    if padding > 0:
        X = np.pad(X, padding, mode="constant")
    H_p, W_p   = X.shape
    C_out, kH, kW = kernels.shape
    H_out = (H_p - kH) // stride + 1
    W_out = (W_p - kW) // stride + 1
    out   = np.zeros((C_out, H_out, W_out), dtype=np.float32)
    for c in range(C_out):
        K = kernels[c]
        for i in range(H_out):
            for j in range(W_out):
                r, col       = i * stride, j * stride
                out[c, i, j] = np.sum(X[r:r+kH, col:col+kW] * K) + bias[c]
    return out

# Warmup
_ = conv2d_numpy(np_input, np_kernels, np_bias)

np_times = []
for _ in range(RUNS):
    t0 = time.perf_counter()
    conv2d_numpy(np_input, np_kernels, np_bias)
    np_times.append((time.perf_counter() - t0) * 1e3)   # ms

np_mean = np.mean(np_times)
np_std  = np.std(np_times)
print(f"NumPy   conv2d : {np_mean:8.3f} ms  ± {np_std:.3f}  (mean over {RUNS} runs)")

# ══════════════════════════════════════════════════════════════════════════════
# 3. Exp 10b — PyTorch Conv2d (CPU)
# ══════════════════════════════════════════════════════════════════════════════
conv_cpu = nn.Conv2d(IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE, padding=PADDING, bias=True)
with torch.no_grad():
    conv_cpu.weight.copy_(pt_kernel_cpu)
    conv_cpu.bias.copy_(pt_bias_cpu)
conv_cpu.eval()

# Warmup
with torch.no_grad():
    _ = conv_cpu(pt_input_cpu)

pt_cpu_times = []
with torch.no_grad():
    for _ in range(RUNS):
        t0 = time.perf_counter()
        conv_cpu(pt_input_cpu)
        pt_cpu_times.append((time.perf_counter() - t0) * 1e3)

pt_cpu_mean = np.mean(pt_cpu_times)
pt_cpu_std  = np.std(pt_cpu_times)
print(f"PyTorch CPU    : {pt_cpu_mean:8.3f} ms  ± {pt_cpu_std:.3f}  (mean over {RUNS} runs)")

# ══════════════════════════════════════════════════════════════════════════════
# 4. Exp 10b — PyTorch Conv2d (GPU, if available)
# ══════════════════════════════════════════════════════════════════════════════
pt_gpu_mean = pt_gpu_std = None

if DEVICE_GPU:
    conv_gpu = nn.Conv2d(IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE,
                         padding=PADDING, bias=True).to(DEVICE_GPU)
    with torch.no_grad():
        conv_gpu.weight.copy_(pt_kernel_gpu)
        conv_gpu.bias.copy_(pt_bias_gpu)
    conv_gpu.eval()

    # GPU warmup (fills CUDA pipeline)
    for _ in range(10):
        with torch.no_grad():
            _ = conv_gpu(pt_input_gpu)
    torch.cuda.synchronize()

    pt_gpu_times = []
    with torch.no_grad():
        for _ in range(RUNS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            conv_gpu(pt_input_gpu)
            torch.cuda.synchronize()          # wait for GPU kernel to finish
            pt_gpu_times.append((time.perf_counter() - t0) * 1e3)

    pt_gpu_mean = np.mean(pt_gpu_times)
    pt_gpu_std  = np.std(pt_gpu_times)
    print(f"PyTorch GPU    : {pt_gpu_mean:8.4f} ms  ± {pt_gpu_std:.4f}  (mean over {RUNS} runs)")

# ══════════════════════════════════════════════════════════════════════════════
# 5. Speed-ratio table
# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 60)
print(f"{'Implementation':<22} {'Mean (ms)':>10} {'Std (ms)':>10} {'Speedup':>10}")
print("=" * 60)
print(f"{'NumPy (pure Python)':<22} {np_mean:>10.3f} {np_std:>10.3f} {'1.00×':>10}")
print(f"{'PyTorch CPU':<22} {pt_cpu_mean:>10.3f} {pt_cpu_std:>10.3f} "
      f"{np_mean/pt_cpu_mean:>9.1f}×")
if pt_gpu_mean:
    print(f"{'PyTorch GPU':<22} {pt_gpu_mean:>10.4f} {pt_gpu_std:>10.4f} "
          f"{np_mean/pt_gpu_mean:>9.1f}×")
print("=" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# 6. Correctness check — outputs must match
# ══════════════════════════════════════════════════════════════════════════════
np_out  = conv2d_numpy(np_input, np_kernels, np_bias)
with torch.no_grad():
    pt_out = conv_cpu(pt_input_cpu).squeeze(0).numpy()   # (32, 28, 28)

max_err = np.max(np.abs(np_out - pt_out))
print(f"\nMax absolute error (NumPy vs PyTorch CPU) : {max_err:.2e}  "
      f"{'✓ match' if max_err < 1e-4 else '✗ mismatch'}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 7. Plots
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Exp 10 — NumPy vs PyTorch Conv2d Timing Comparison",
             fontsize=14, fontweight="bold")

# --- (0) Run-by-run timing ---
ax = axes[0]
ax.plot(np_times,      color="#F44336", linewidth=1.2, label="NumPy",       alpha=0.8)
ax.plot(pt_cpu_times,  color="#2196F3", linewidth=1.2, label="PyTorch CPU", alpha=0.8)
if pt_gpu_mean:
    ax.plot(pt_gpu_times, color="#4CAF50", linewidth=1.2, label="PyTorch GPU", alpha=0.8)
ax.set_title("Per-run Wall-clock Time")
ax.set_xlabel("Run index")
ax.set_ylabel("Time (ms)")
ax.legend(fontsize=9)
ax.grid(True, linestyle=":", alpha=0.5)

# --- (1) Mean bar chart ---
ax = axes[1]
labels = ["NumPy", "PyTorch\nCPU"]
means  = [np_mean, pt_cpu_mean]
colors = ["#F44336", "#2196F3"]
if pt_gpu_mean:
    labels.append("PyTorch\nGPU")
    means.append(pt_gpu_mean)
    colors.append("#4CAF50")
bars = ax.bar(labels, means, color=colors, width=0.45,
              edgecolor="black", linewidth=0.6)
for bar, val in zip(bars, means):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + np_mean * 0.01,
            f"{val:.3f}", ha="center", va="bottom",
            fontsize=10, fontweight="bold")
ax.set_title("Mean Time per Run (ms)")
ax.set_ylabel("Time (ms)")
ax.set_yscale("log")
ax.grid(axis="y", linestyle=":", alpha=0.5)

# --- (2) Feature map sample (first 16 of 32 channels) ---
ax = axes[2]
feat  = np_out[:16]    # (16, 28, 28)
grid  = np.concatenate(
    [np.concatenate([feat[i + j*4] for i in range(4)], axis=1)
     for j in range(4)], axis=0)
im = ax.imshow(grid, cmap="RdBu_r")
ax.set_title("NumPy conv2d output\n(16 of 32 feature maps, 28×28 input)")
ax.set_xticks([]); ax.set_yticks([])
plt.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig("numpy_vs_pytorch_conv.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → numpy_vs_pytorch_conv.png")

# ══════════════════════════════════════════════════════════════════════════════
# 8. Explanation
# ══════════════════════════════════════════════════════════════════════════════
print(f"""
Why the gap exists
─────────────────────────────────────────────────────────
NumPy        Triple nested Python for-loop iterates
(pure loops)  C_out × H_out × W_out = 32 × 28 × 28
              = 25,088 iterations, each with Python
              interpreter overhead. np.sum inside the
              loop is fast but loop dispatch is not.

PyTorch CPU  Internally calls BLAS/MKL im2col + GEMM.
(BLAS/MKL)   im2col reshapes the sliding windows into
              a single 2-D matrix; convolution becomes
              one dense matrix multiply — fully SIMD-
              vectorised across all CPU cores.

PyTorch GPU  cuDNN selects the fastest algorithm
(cuDNN)      (Winograd / FFT-based / implicit GEMM)
             at runtime. Thousands of CUDA cores
             execute in parallel; memory bandwidth
             >> CPU cache bandwidth.

Speedup      NumPy loop : PyTorch CPU ≈ {np_mean/pt_cpu_mean:.0f}×
summary      NumPy loop : PyTorch GPU ≈ {f'{np_mean/pt_gpu_mean:.0f}×' if pt_gpu_mean else 'N/A'}
─────────────────────────────────────────────────────────
Correctness  Max error {max_err:.2e} — float32 rounding only;
             both implementations compute the same op.
─────────────────────────────────────────────────────────
""")