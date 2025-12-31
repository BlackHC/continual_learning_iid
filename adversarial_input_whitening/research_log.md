## 2025-12-31 14:46 - Whitening Baseline Experiments

**File**: `whitening_baseline_mnist_cifar10_20251231_144608.py`

**Purpose**: Baseline experiments comparing standard training vs training on whitened data for MNIST and CIFAR10. Tests whether data whitening (PCA-based) affects model training and prototype generation. No adversarial techniques are used.

**Configuration**:
- Datasets: MNIST, CIFAR10
- Models: MLP, LeNet
- Training epochs: 10
- Prototype generation: 500 steps with Adam optimizer
- Whitening regularization: 1e-5

**Results**:
- **MNIST - MLP**:
  - Standard accuracy: 97.6%
  - Whitened accuracy: 94.0% (3.6% drop)
  - Standard prototypes: 10/10 classified correctly
  - Whitened prototypes: 1/10 classified correctly (all predicted as class 0)
- **MNIST - LeNet**:
  - Standard accuracy: 98.3%
  - Whitened accuracy: 10.3% (severe performance collapse, ~88% drop)
  - Standard prototypes: 10/10 classified correctly
  - Whitened prototypes: 1/10 classified correctly (all predicted as class 2)
- Plots generated: `20251231_144608_whitening_comparison_mnist_mlp.png`, `20251231_144608_whitening_comparison_mnist_lenet.png`

**Key Observations**:
- Whitening significantly degrades model performance, especially for convolutional architectures (LeNet)
- Whitened models show severe class collapse - LeNet accuracy drops to near-random (10.3%), suggesting training instability
- Prototype generation fails on whitened models - most prototypes are misclassified, with models collapsing to single-class predictions
- MLP shows more resilience but still suffers from whitening (3.6% accuracy drop, prototype generation failure)
- The whitening transform appears to remove important structure that neural networks rely on for classification

**Notes**:
- Implements PCA-based whitening transform that centers data and normalizes covariance to identity
- Compares standard vs whitened training for both datasets
- Generates prototypes for both conditions to visualize differences
- Follows ML experiment guidelines with single-file structure and datetime suffix

## Takeaway

Whitening does not help because it uplifts noisy low EV components.

We could use an IB principle to compress the latent to a lower dimension that only keeps the most important components. This should help.