# 🧠 Deep Learning from Scratch: An Algorithmic Odyssey

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://GitHub.com/Naereen/StrapDown.js/graphs/commit-activity)

A comprehensive repository dedicated to implementing fundamental and advanced Deep Learning architectures from the ground up. This project focuses on clarity, mathematical rigor, and the transition from raw NumPy implementations to optimized PyTorch frameworks.

---

## 🚀 Research Contributions & Key Features

This repository isn't just code; it's a deep dive into the "why" and "how" of modern AI. Each experiment is designed to bridge the gap between theoretical equations and executable code.

### 1. 🏗️ Foundations from First Principles
- **ANN from Scratch**: Pure NumPy implementation of Multi-Layer Perceptrons (MLP). Features manual backpropagation, cross-entropy loss, and decision boundary visualization.
- **Vectorized Operations**: Optimized tensor manipulations that mimic the internal logic of high-performance libraries.

### 2. 👁️ Computer Vision (CV) Evolution
- **CNN NumPy Ops**: Hand-coded Convolution2D and MaxPool2D layers. See exactly how sliding kernels and stride mechanics affect feature maps.
- **Production-Grade CNNs**: Scalable PyTorch implementations on MNIST, reaching **99%+ accuracy** with Batch Normalization and Dropout regularization.

### 3. ⏳ Sequential & Temporal Modeling
- **BPTT Implementation**: Backpropagation Through Time implemented from scratch for Vanilla RNNs to solve the vanishing gradient problem.
- **RNN vs LSTM**: A comparative study on long-term dependency retention, visualized through sine-wave prediction and gated logic analysis.

### 4. ⚡ The Transformer Revolution
- **Mini-Transformer (GPT-style)**: A decoder-only architecture featuring Multi-Head Self-Attention, Sinusoidal Positional Encoding, and Causal Masking.
- **Attention Maps**: Qualitative visualization of how the model "attends" to specific tokens during next-token prediction.

### 5. 🛠️ Optimization & Regularization Lab
- **Advanced Optimizers**: Custom implementations of **Momentum, RMSprop, and Adam**. Comparative analysis of convergence speeds.
- **Gradient Checking**: A vital research tool that compares analytical gradients with numerical approximations to ensure implementation correctness.
- **Bayesian Deep Learning**: Exploration of uncertainty estimation in neural networks.

---

## 📊 Visual Insights

| CNN Feature Maps | RNN Sine Prediction | Transformer Attention |
| :---: | :---: | :---: |
| ![CNN](cnn_mnist.png) | ![RNN](rnn_sine_prediction.png) | ![Transformer](mini_transformer.png) |

---

## 🛠️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Zahid-coder-17/dl-from-scratch.git
   cd dl-from-scratch
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Ensure you have `torch`, `torchvision`, `numpy`, and `matplotlib` installed.)*

3. **Run an experiment:**
   ```bash
   python mini_transformer.py
   ```

---

## 📚 Educational Path

This repository is structured to follow a logical progression in Deep Learning research:
1. **Linear Algebra & Calculus** → `vectorized_nn_operations.py`, `gradient_checking.py`
2. **Standard Architectures** → `ann_from_scratch.py`, `cnn_from_scratch.py`
3. **Advanced Optimization** → `advanced_optimizers.py`, `regularization.py`
4. **State-of-the-Art** → `mini_transformer.py`, `decoder_gpt.py`

---

## 🤝 Contributing

Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

**Developed with ❤️ by [Yadki Zahid Ahmed](https://github.com/Zahid-coder-17)**
