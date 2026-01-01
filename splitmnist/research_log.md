# Split MNIST Experiments - Research Log

## 2026-01-01 21:27 - BCE vs CrossEntropy Loss for Continual Learning

**File**: `mnist_continual_bce_20260101_212752.py`

**Purpose**: Test whether training each class independently with BCE loss (binary classification per output neuron) reduces catastrophic forgetting compared to training all classes together with cross-entropy loss.

**Hypothesis**: BCE loss may reduce interference between classes because:
1. Each output neuron gets gradients only for detecting its own class
2. Gradients for different classes are more independent
3. Learning one class's detector shouldn't strongly affect other detectors

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.01
- Tasks: 5 (Split MNIST with 2 classes each)
- Seeds: 3

**Results**:
- **Single-head evaluation** (all methods ~19-20%): Complete catastrophic forgetting - only last task remembered
- **Multi-head evaluation**:
  - CE + SGD: 97.5% ± 0.3%
  - CE + Adam: 59.4% ± 5.5%
  - BCE + SGD: 94.0% ± 2.1%
  - BCE + Adam: 63.9% ± 5.7%
- **Joint training** (upper bound): ~96-97% single-head, ~99% multi-head for both losses

**Key Findings**:
1. **BCE does NOT reduce forgetting** compared to CE - both show complete catastrophic forgetting
2. **SGD maintains better within-task representations than Adam** in multi-head evaluation
3. The forgetting pattern is nearly identical between CE and BCE
4. Joint training works equally well for both loss functions

**Plots**: `mnist_continual_bce_20260101_212752_results.png`

**Notes**:
- The hypothesis was not supported - BCE loss does not reduce interference
- Interesting finding: Adam causes more severe representation damage than SGD
- The "independent classifiers" intuition doesn't hold because the shared backbone still experiences interference
- Follow-up: Consider output-layer-only BCE training, or modular architectures where each class has independent pathways

---

