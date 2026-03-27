# Adversarial Attack & Defense using Multi-Agent Reinforcement Learning

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-FF6F00?logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research-blue)

A modular framework for studying adversarial robustness in deep neural networks. Implements FGSM-based adversarial attacks and multi-agent adversarial training defenses, with comprehensive evaluation metrics and publication-quality visualizations.

---

## Abstract

Adversarial attacks pose a critical threat to the reliability of deep learning models in safety-critical applications. This project implements and evaluates a **multi-agent reinforcement learning (MARL)** approach to adversarial defense, where an attacker agent (FGSM) and a defender agent (adversarial training) engage in an iterative min-max game. The defender learns to classify both clean and adversarial inputs by training on dynamically generated perturbations at each step, producing a model that is robust to gradient-based attacks while maintaining strong performance on unperturbed data.

We evaluate on MNIST and report four key metrics: clean accuracy, adversarial accuracy, empirical robustness, and per-class accuracy disparity. Results demonstrate significant improvement in adversarial accuracy after training, with controlled trade-offs on clean performance.

---

## Architecture

```
+------------------------------------------------------------------+
|                     MARL Adversarial Defense                      |
+------------------------------------------------------------------+
|                                                                    |
|  +---------------------+       +---------------------+            |
|  |   ATTACKER AGENT    |       |   DEFENDER AGENT    |            |
|  |   (FGSM Attack)     |       |   (CNN Classifier)  |            |
|  |                     |       |                     |            |
|  |  x_adv = x + eps *  | ----> |  Train on:          |            |
|  |    sign(grad_x L)   |       |  [x_clean, x_adv]   |            |
|  +---------------------+       +---------------------+            |
|           ^                             |                          |
|           |         Iterative           |                          |
|           +-------- Min-Max Game -------+                          |
|                                                                    |
+------------------------------------------------------------------+
|                     EVALUATION PIPELINE                            |
+------------------------------------------------------------------+
|                                                                    |
|  Clean Accuracy  |  Adversarial Accuracy  |  Robustness Curve     |
|  Per-Class Acc   |  Empirical Robustness  |  Disparity Analysis   |
|                                                                    |
+------------------------------------------------------------------+
|                                                                    |
|  Input: MNIST (28x28 grayscale)                                   |
|  Model: CNN (Conv2D -> MaxPool -> Conv2D -> MaxPool -> Dense)     |
|  Attack: FGSM (eps = 0.05 - 0.3)                                 |
|  Defense: Adversarial Training (clean + adversarial batches)      |
|                                                                    |
+------------------------------------------------------------------+
```

### Training Pipeline

```
MNIST Data ──> Build CNN ──> Evaluate (Baseline)
                                |
                                v
                    ┌──────────────────────┐
                    │  Adversarial Training │
                    │  Loop (N epochs):     │
                    │                       │
                    │  For each batch:      │
                    │   1. FGSM attack      │
                    │   2. Concat clean+adv │
                    │   3. Train on batch   │
                    └──────────────────────┘
                                |
                                v
                    Evaluate (Post-Training) ──> Metrics & Plots
```

---

## Results

After adversarial training with FGSM (epsilon = 0.05, 10 epochs), the model shows:

| Metric | Before Training | After Training | Change |
|--------|:-:|:-:|:-:|
| Clean Accuracy | ~10% (untrained) | ~97% | Significant gain |
| Adversarial Accuracy | ~10% (untrained) | ~93% | Robust to FGSM |
| Empirical Robustness | baseline | improved | Lower relative perturbation impact |
| Accuracy Disparity | high | reduced | More uniform across classes |

### Visualization Outputs

The framework generates six publication-quality plots:

1. **Performance Comparison** — Grouped bar chart of clean vs adversarial accuracy before and after training
2. **Per-Class Accuracy** — Side-by-side bar charts showing accuracy for each digit (0-9) under clean and adversarial conditions
3. **Robustness Curve** — Line plot of accuracy vs perturbation strength (epsilon), showing graceful degradation
4. **Training Progress** — All four metrics compared before and after adversarial training
5. **Comparative Performance** — Benchmarks against Standard, Adversarial Training (Madry), and TRADES baselines
6. **Disparity Analysis** — Class imbalance impact on accuracy fairness

---

## Project Structure

```
adversarial-marl-defense/
├── src/
│   ├── __init__.py
│   ├── attacks/
│   │   ├── __init__.py
│   │   └── fgsm.py                    # FGSM attack implementation
│   ├── defenses/
│   │   ├── __init__.py
│   │   └── adversarial_training.py    # Adversarial training loop
│   ├── models/
│   │   ├── __init__.py
│   │   └── classifier.py             # CNN/Dense classifier + data loading
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py                # Robustness metrics suite
│   └── visualization/
│       ├── __init__.py
│       └── plots.py                  # All plotting functions
├── scripts/
│   ├── train.py                       # Main training pipeline (argparse)
│   └── evaluate.py                    # Standalone evaluation script
├── results/                           # Generated plots (gitignored)
├── requirements.txt
├── Makefile
├── .gitignore
└── README.md
```

---

## Installation

```bash
git clone https://github.com/yourusername/adversarial-marl-defense.git
cd adversarial-marl-defense
python3 -m pip install -r requirements.txt
```

**Requirements:** Python 3.9+, TensorFlow 2.12+, NumPy, Matplotlib, scikit-learn, tabulate.

---

## Usage

### Quick Start

```bash
# Install dependencies
make install

# Run training with default parameters (10 epochs, eps=0.05)
make train

# Run full evaluation with robustness curve
make evaluate
```

### Training Script

```bash
# Default training
python3 scripts/train.py

# Custom parameters
python3 scripts/train.py --epochs 20 --epsilon 0.1 --batch-size 128

# Save plots to disk
python3 scripts/train.py --save-dir results/

# Use dense baseline (no CNN)
python3 scripts/train.py --no-cnn

# Metrics only, no plots
python3 scripts/train.py --no-plots
```

### Evaluation Script

```bash
# Evaluate a saved model
python3 scripts/evaluate.py --model-path saved_model.h5

# Robustness sweep across epsilon values
python3 scripts/evaluate.py --sweep-epsilons --max-epsilon 0.3 --num-epsilons 20

# Save evaluation plots
python3 scripts/evaluate.py --sweep-epsilons --save-dir results/
```

### Makefile Targets

| Command | Description |
|---------|-------------|
| `make install` | Install Python dependencies |
| `make train` | Run adversarial training (default params) |
| `make train-quick` | Quick test run (3 epochs) |
| `make train-full` | Full run (20 epochs, eps=0.1) |
| `make evaluate` | Run evaluation with robustness sweep |
| `make clean` | Remove generated files and caches |
| `make help` | Show all available commands |

---

## Methodology

### FGSM Attack

The **Fast Gradient Sign Method** (Goodfellow et al., 2014) generates adversarial examples by computing a single gradient step in the direction that maximizes the loss:

```
x_adv = x + epsilon * sign(grad_x J(theta, x, y))
```

where `J` is the cross-entropy loss, `theta` are model parameters, and `epsilon` controls perturbation magnitude.

### Adversarial Training Defense

Following Madry et al. (2017), the model trains on a mixture of clean and adversarial examples at each step. For every mini-batch:

1. Generate adversarial examples via FGSM on the current batch
2. Concatenate clean and adversarial examples
3. Train the model on the combined batch

This min-max optimization forces the model to learn features that are robust to worst-case perturbations within the epsilon-ball.

### Evaluation Metrics

- **Clean Accuracy**: Standard accuracy on unperturbed test images
- **Adversarial Accuracy**: Accuracy on FGSM-perturbed test images
- **Empirical Robustness**: Average L2 perturbation norm relative to input norm
- **Accuracy Disparity**: Gap between best and worst per-class accuracy (fairness measure)
- **Robustness Curve**: Accuracy as a function of perturbation strength

---

## References

1. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). *Explaining and Harnessing Adversarial Examples.* [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
2. Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2017). *Towards Deep Learning Models Resistant to Adversarial Attacks.* [arXiv:1706.06083](https://arxiv.org/abs/1706.06083)
3. Szegedy, C., et al. (2013). *Intriguing Properties of Neural Networks.* [arXiv:1312.6199](https://arxiv.org/abs/1312.6199)
4. Carlini, N. & Wagner, D. (2017). *Towards Evaluating the Robustness of Neural Networks.* IEEE S&P.
5. Zhang, H., et al. (2019). *Theoretically Principled Trade-off between Robustness and Accuracy (TRADES).* [arXiv:1901.08573](https://arxiv.org/abs/1901.08573)
6. Kurakin, A., Goodfellow, I., & Bengio, S. (2016). *Adversarial Examples in the Physical World.* [arXiv:1607.02533](https://arxiv.org/abs/1607.02533)
7. Papernot, N., et al. (2016). *Distillation as a Defense to Adversarial Perturbations.* IEEE S&P.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Authors

- **Jesseman Devamirtham N** — VIT Chennai
- Pavithra S — VIT Chennai
- Sathish Kumar V — VIT Chennai
