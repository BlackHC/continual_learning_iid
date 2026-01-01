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

### Update: Added BCE Task-Only Mode

Added a "task-only" mode where BCE is only applied to the current task's 2 classes (no y=0 gradient for old classes at the output layer).

**Updated Results (Single-head):**
| Method | Avg Acc |
|--------|---------|
| CE + SGD | 19.3% |
| CE + Adam | 19.4% |
| BCE + SGD | 18.5% |
| BCE + Adam | 19.6% |
| **BCE Task-Only + SGD** | **59.5%** |
| BCE Task-Only + Adam | 22.8% |
| Joint CE | 96.4% |
| Joint BCE | 97.1% |

**Multi-head Results:**
| Method | Avg Acc |
|--------|---------|
| CE + SGD | 97.5% |
| CE + Adam | 59.4% |
| BCE + SGD | 94.0% |
| BCE + Adam | 63.9% |
| BCE Task-Only + SGD | 96.4% |
| BCE Task-Only + Adam | 80.6% |

**Key Findings:**
1. **BCE Task-Only + SGD achieves 59.5%** - 3x better than any other continual method (~19%)!
2. **Adam hurts BCE Task-Only (22.8% vs 59.5%)** - Adam's momentum causes backbone representation shift, causing interference even when output layer is protected
3. **SGD preserves representations** - Multi-head shows CE + SGD at 97.5% vs CE + Adam at 59.4%

**Insight - Two Sources of Forgetting:**
1. **Output layer interference**: Old class logits get pushed to extreme values
2. **Backbone representation shift**: Hidden layer weights change, destroying old representations

BCE Task-Only addresses #1, while SGD (vs Adam) mitigates #2 by making smaller, more stable updates.

**Comparison with Frozen Embeddings Experiment:**
- Frozen embeddings: Task-Only barely helped (74% vs 72%)
- Full network: Task-Only + SGD helps enormously (59.5% vs 19.3%)

This confirms that with frozen embeddings, the remaining forgetting is due to output layer calibration issues. But with a full network, protecting the output layer AND using SGD together provide significant protection against forgetting.

---

## 2026-01-01 22:00 - Frozen Embeddings + BCE with LR Adjustment

**File**: `frozen_embeddings_bce_20260101.py`

**Purpose**: Test the hypothesis that BCE pushes old class logits toward 0 (because they see only y=0 targets), and whether the exact LR formula from logistic regression can prevent this.

**Experimental Design**:
1. Pre-train MNIST network on all data → extract frozen embeddings
2. Train only the output layer (linear classifiers) with BCE loss
3. Compare constant LR vs adjusted LR per class using the formula:
   - For y=0 training: `η = (f(θ*) - f(θ_start)) / n` where `f(θ) = -θ + e^(-θ)`

**Configuration**:
- Pre-training: 10 epochs, Adam lr=0.01
- Continual training: 5 epochs per task, SGD lr=0.1
- Embedding dimension: 200

**Results**:
| Method | Single-head | Multi-head |
|--------|-------------|------------|
| BCE Constant LR | 69.3% | 99.0% |
| BCE Adjusted LR | **84.1%** | 99.3% |
| Joint BCE | 97.0% | 99.3% |

**Key Findings**:
1. **Hypothesis CONFIRMED**: With constant LR, old class logits drift from ~47 to ~10 as they see only y=0 targets
2. **Adjusted LR WORKS**: Old class logits stay at ~450-460 with adjusted LR (prevents collapse)
3. **15% improvement**: Adjusted LR goes from 69.3% → 84.1% single-head accuracy
4. **Remaining gap**: Still 13% below joint training (97.0%), likely due to relative ordering disruption

**Plots**: `frozen_embeddings_bce_20260101_results.png`

**Notes**:
- The logistic regression LR formula from `toy/toy_1d_logistic_continued_training.py` generalizes to this setting
- The adjusted logits become very large (400+), which may cause numerical issues
- Multi-head accuracy is near-perfect (99.3%) for all methods, confirming the problem is output interference
- Future: normalize logits, or use a more sophisticated target calculation

### Update: Added Task-Only Baseline

Added a simple baseline that only trains output neurons for current task classes (no y=0 gradient for old classes).

**Updated Results:**
| Method | Single-head | Multi-head |
|--------|-------------|------------|
| BCE Constant LR | 72.3% | 99.0% |
| BCE Task-Only | 74.0% | 99.3% |
| BCE Adjusted LR | **87.4%** | 99.3% |
| Joint BCE | 97.0% | 99.2% |

**Key Finding:** Task-Only is only marginally better than Constant LR (74.0% vs 72.3%)!

**Why?** While Task-Only prevents old class logits from going to 0, it creates **uncalibrated logits**:
- Class 1 ends up with logit 299, Class 4 at 142, Class 8 at 43
- This imbalance disrupts the relative ordering between classes

**Insight:** The problem is not just preventing logit collapse, but maintaining **calibration** across all classes. Adjusted LR (87.4%) works best because it accounts for the proper base rate each class should have.

---

