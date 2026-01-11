# Split MNIST Experiments - Research Log

## 2026-01-02 20:20 - Freeze After Task 1 Ablation Study

**File**: `freeze_after_task1_20260102.py`

**Purpose**: Test whether the adjusted LR formula works better when embeddings are frozen (matching the logistic regression assumptions), using embeddings trained only on Task 1 (not all data).

**Experimental Design**:
1. Train full network on Task 1 (classes 0,1)
2. Freeze backbone after Task 1
3. Continue training only output layer on Tasks 2-5
4. Compare CE, BCE, BCE Task-Only, BCE Adjusted LR

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.01
- Seeds: 3
- Architecture: SimpleMLP (400-200)

**Results (mean ± std)**:
| Method | Single-head | Multi-head |
|--------|-------------|------------|
| No Freeze CE | 19.3 ± 0.1% | 97.5 ± 0.3% |
| Freeze CE | 18.1 ± 0.3% | 94.2 ± 0.2% |
| Freeze BCE | 9.8 ± 0.0% | 75.5 ± 1.8% |
| **Freeze BCE Task-Only** | **25.2 ± 0.2%** | 84.0 ± 1.4% |
| Freeze BCE Adjusted LR | 16.5 ± 0.2% | **91.8 ± 0.6%** |
| Joint | 95.2 ± 0.1% | 99.3 ± 0.0% |

**Key Findings**:

1. **Freezing after Task 1 HURTS performance**
   - No Freeze CE: 19.3% → Freeze CE: 18.1% (-1.2%)
   - Reason: Task 1 embeddings are specialized for classes 0,1 only
   - They don't generalize well to other classes

2. **BCE is TERRIBLE with frozen Task-1 embeddings (9.8%)**
   - BCE pushes all class logits toward y=0 targets
   - With frozen backbone, this destroys calibration completely
   - Multi-head drops to 75.5% (worst of all methods)

3. **Task-Only wins again (25.2%)**
   - Best single-head accuracy among freeze methods
   - Simple freezing of old class outputs works better than computed LRs

4. **Adjusted LR helps but doesn't beat Task-Only**
   - Adjusted LR: 16.5% vs BCE: 9.8% (+6.7%)
   - But Task-Only: 25.2% beats Adjusted LR by 8.7%
   - **Adjusted LR has best multi-head (91.8%)** - preserves representations

5. **Huge gap to joint training (95.2%)**
   - All freeze methods are far from upper bound
   - Confirms embeddings need to see all classes to work well

**Why Task-Only beats Adjusted LR even with frozen backbone**:

The adjusted LR formula assumes:
- We WANT old class logits to move toward target theta
- Target theta is based on cumulative class balance

But the issue is:
- Task-1 embeddings don't produce good features for classes 2-9
- Moving old class logits toward "optimal" values doesn't help
- Task-Only simply freezes old outputs, which is safer

**Comparison with Pre-trained Embeddings Experiment**:
| Setting | BCE Constant | BCE Adjusted | BCE Task-Only |
|---------|--------------|--------------|---------------|
| Pre-trained on ALL data | 72.3% | 87.4% | 74.0% |
| Frozen after Task 1 | 9.8% | 16.5% | 25.2% |

The difference is dramatic:
- Pre-trained embeddings: Adjusted LR BEST (87.4%)
- Task-1 embeddings: Task-Only BEST (25.2%)

**Conclusion**:

The adjusted LR formula works when:
✅ Embeddings are trained on ALL classes (good representations)
✅ Embeddings are frozen (1D logistic dynamics)

But fails when:
❌ Embeddings only see Task 1 (poor representations for other classes)
❌ Full network training (backbone shift)

**The key insight**: The formula optimizes OUTPUT LAYER calibration, but this only helps when the EMBEDDINGS are already good. With poor embeddings, no amount of output layer tuning helps.

**Plots**: `freeze_after_task1_20260102_results.png`

---

## 2026-01-02 18:53 - LayerNorm MLP + BCE with Per-Class Adjusted LR (v3: Bug Fixes)

**File**: `layernorm_bce_adjusted_lr_20260102.py`

**Purpose**: Fix bugs in the adjusted LR formula and analyze why it doesn't help for full network training.

**Bugs Fixed**:

1. **n_steps calculation was wrong**:
   - Before: `n_steps = task_samples * epochs` (~24000)
   - After: `n_steps = len(train_loader) * epochs` (~200)
   - The buggy version made LRs ~128x smaller than intended

2. **Missing negative counts for current task classes**:
   - Task classes also see negatives from other classes in the same task
   - Fixed to properly track both positives and negatives

3. **Future classes shouldn't be trained**:
   - Classes not yet seen now get LR=0 (correctly frozen)

**Results After Bug Fixes (Single-head)**:
| Architecture | Method | Before Fixes | After Fixes |
|--------------|--------|--------------|-------------|
| Simple | BCE Adjusted LR | 21.7% | **19.3%** |
| LayerNorm | BCE Adjusted LR | 26.5% | **19.5%** |

**Key Finding: Bug fixes made results WORSE!**

The "correct" formula now performs the same as baseline CE (~19%). The buggy version accidentally worked better because:

1. **128x smaller LRs acted like partial freeze** - similar to Task-Only but not complete
2. **The "correct" LRs are too large** - they push old class logits toward target theta (which is negative), causing collapse

**Why Adjusted LR Doesn't Work for Full Network Training**:

The formula was derived for **frozen embeddings** where:
- Only output layer changes
- Logit dynamics follow 1D logistic regression
- θ = W·h + b can be approximated by just b

With full network training:
- **Backbone representations shift** - the main source of forgetting
- **Logit estimates are invalid** - θ changes due to both W and h
- **Coupled dynamics** - all parameters interact, not independent per-class

**Comparison with Task-Only**:

| Approach | Old Class LR | Single-head | Why it works/fails |
|----------|--------------|-------------|-------------------|
| Task-Only | 0 (frozen) | **58.4%** | Complete freeze preserves outputs |
| Adjusted LR (buggy) | ~0.0001 (tiny) | 21-27% | Accidental partial freeze |
| Adjusted LR (fixed) | ~0.01 (correct) | 19.3% | Correct LR causes collapse |
| Regular BCE | 0.01 | 18.5% | All classes collapse |

**Conclusion**:

The adjusted LR formula fundamentally cannot help for full network training because:
1. **Forgetting is in the backbone, not output calibration**
2. **Task-Only works by freezing outputs**, not by computing "optimal" LRs
3. **The formula's assumptions don't hold** when representations change

For single-head continual learning with full network training:
- **BCE Task-Only + SGD remains the best approach** (58.4%)
- Sophisticated output layer calibration doesn't address backbone shift
- The adjusted LR formula should only be used with frozen embeddings

**Plots**: `layernorm_bce_adjusted_lr_20260102_results.png`

---

## 2026-01-02 17:25 - LayerNorm MLP + BCE with Per-Class Adjusted LR (v2: Weighted Loss)

**File**: `layernorm_bce_adjusted_lr_20260102.py`

**Purpose**: Combine LayerNorm architecture with BCE loss and per-class adjusted LR. This version uses **weighted per-class losses** with standard backprop instead of manual gradient computation.

**Implementation Change (v2)**:
- v1: Manual gradient computation with separate classifier/backbone updates
- v2: Weight each class's BCE loss by its per-class LR, sum, and backprop normally

```python
# Per-class losses weighted by LR tensor, then standard backprop
per_class_losses = F.binary_cross_entropy_with_logits(logits, y_onehot, reduction='none').mean(dim=0)
weighted_loss = (per_class_losses * lr_tensor).sum()
weighted_loss.backward()
```

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.01
- Seeds: 3
- Architectures: SimpleMLP (no norm) vs MLPWithLayerNorm

**Results (Single-head, mean ± std)** - WITH BUGS:
| Architecture | Method | Avg Acc |
|--------------|--------|---------|
| Simple | CE | 19.3 ± 0.1% |
| Simple | BCE | 18.5 ± 0.1% |
| Simple | **BCE Task-Only** | **58.4 ± 1.1%** |
| Simple | BCE Adjusted LR | 21.7 ± 0.8% |
| LayerNorm | CE | 20.4 ± 0.5% |
| LayerNorm | BCE | 19.2 ± 0.0% |
| LayerNorm | BCE Task-Only | 49.9 ± 1.4% |
| LayerNorm | BCE Adjusted LR | 26.5 ± 0.1% |

**Results (Multi-head, mean ± std)**:
| Architecture | Method | Avg Acc |
|--------------|--------|---------|
| Simple | CE | 97.5 ± 0.3% |
| Simple | BCE | 94.7 ± 0.5% |
| Simple | BCE Task-Only | 96.6 ± 0.1% |
| Simple | BCE Adjusted LR | **97.2 ± 0.1%** |
| LayerNorm | CE | 97.7 ± 0.2% |
| LayerNorm | BCE | 96.7 ± 0.3% |
| LayerNorm | BCE Task-Only | 97.8 ± 0.2% |
| LayerNorm | BCE Adjusted LR | **98.1 ± 0.0%** |

**Joint Training Upper Bounds**:
- Simple CE: 95.2%
- Simple BCE: 88.0%
- LayerNorm CE: 97.7%
- LayerNorm BCE: 93.0%

**Key Findings**:

1. **BCE Task-Only still wins** for single-head: 58.4% (Simple) vs 49.9% (LayerNorm)
2. **Adjusted LR preserves representations best**: 97-98% multi-head accuracy (highest of all methods)
3. **LayerNorm helps Adjusted LR**: 26.5% vs 21.7% (+4.8%)
4. **Weighted loss approach gives lower single-head** than manual gradients (v1: 32%, v2: 26.5%)

**v1 vs v2 Comparison**:
| Method | v1 (manual grad) | v2 (weighted loss) | Multi-head v2 |
|--------|------------------|---------------------|---------------|
| Simple BCE Adj LR | 23.6% | 21.7% | 97.2% |
| LayerNorm BCE Adj LR | 32.0% | 26.5% | 98.1% |

**Why does v2 (weighted loss) give lower single-head but higher multi-head?**

- v2 properly propagates class-weighted gradients through the ENTIRE network
- This means backbone also gets class-weighted updates, not just classifier
- Better representation preservation (higher multi-head) but different output dynamics
- The v1 approach had inconsistent updates: per-class LR for classifier, base LR for backbone

**Conclusion**:
- **BCE Task-Only remains best for single-head** (no y=0 gradient for old classes)
- **BCE Adjusted LR (weighted loss) best for representation preservation** (98.1% multi-head)
- The adjusted LR formula, designed for frozen embeddings, doesn't directly translate to single-head accuracy for full network training

**Plots**: `layernorm_bce_adjusted_lr_20260102_results.png`

---

## 2026-01-02 14:19 - Full Network Continual Learning with ResNet

**File**: `mnist_continual_bce_resnet_20260102.py`

**Purpose**: Test ResNet with full network training (not frozen embeddings) to complete the architecture comparison.

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.01
- Seeds: 3
- Architecture: ResNet with 3 residual stages (16→32→64), BatchNorm

**Results (Single-head, mean ± std)**:
| Method | Avg Acc |
|--------|---------|
| CE + SGD | 19.8 ± 0.0% |
| CE + Adam | 17.4 ± 2.9% |
| BCE + SGD | 17.5 ± 0.3% |
| BCE + Adam | 18.7 ± 1.2% |
| BCE Task-Only + SGD | 22.4 ± 7.8% |
| BCE Task-Only + Adam | 24.2 ± 9.6% |
| Joint CE | 99.1 ± 0.1% |
| Joint BCE | 99.0 ± 0.2% |

**Results (Multi-head, mean ± std)**:
| Method | Avg Acc |
|--------|---------|
| CE + SGD | 73.7 ± 8.1% |
| CE + Adam | 53.8 ± 7.4% |
| **BCE + SGD** | **86.1 ± 2.6%** |
| BCE + Adam | 68.2 ± 6.4% |
| BCE Task-Only + SGD | 68.3 ± 4.2% |
| BCE Task-Only + Adam | 68.4 ± 3.0% |
| Joint CE | 99.9 ± 0.0% |
| Joint BCE | 99.9 ± 0.0% |

**Key Findings**:

1. **Complete catastrophic forgetting** (~17-24% single-head) - same as LeNet and MLP
2. **BCE Task-Only has HIGH variance** (±8-10%) - unstable method
3. **BCE + SGD preserves representations best** (86.1% multi-head)
4. All Task-Only methods perform WORSE on multi-head than BCE + SGD

**Comparison: Frozen vs Full Network (ResNet)**:

| Setting | Single-head (Constant LR) |
|---------|---------------------------|
| Frozen Embeddings | 71.6% |
| Full Network | **19.8%** |

**Full Architecture Comparison (Single-head, Full Network)**:
| Architecture | CE + SGD | BCE Task-Only + SGD | Joint |
|--------------|----------|---------------------|-------|
| MLP | 19.3% | 59.5% | 97.1% |
| LeNet | 18.7% | 41.8% | 98.5% |
| ResNet | 19.8% | 22.4% | 99.1% |

**Surprising Finding**: BCE Task-Only + SGD works BEST on MLP (59.5%), WORSE on LeNet (41.8%), and WORST on ResNet (22.4%)!

**Why does Task-Only fail MORE on deeper networks?**

1. **More parameters to shift**: ResNet has more layers that can change
2. **BatchNorm running stats**: ResNet uses BatchNorm which has task-specific statistics
3. **Deeper gradient flow**: Skip connections allow gradients to reach all layers
4. **Shared early features**: Early conv layers are heavily reused across tasks

**Implications**:

1. **Architecture doesn't prevent forgetting** - all show ~20% single-head
2. **Deeper networks may forget MORE** when using Task-Only protection
3. **The forgetting problem is in the backbone**, not the output layer
4. **BatchNorm may exacerbate forgetting** (hypothesis for future testing)

**Plots**: `mnist_continual_bce_resnet_20260102_results.png`

---

## 2026-01-02 14:10 - Full Network Continual Learning with LeNet

**File**: `mnist_continual_bce_lenet_20260102.py`

**Purpose**: Test LeNet with full network training (not frozen embeddings) to see if the architecture itself provides forgetting resistance, or if it was the frozen embeddings.

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.01
- Seeds: 3

**Results (Single-head, mean ± std)**:
| Method | Avg Acc |
|--------|---------|
| CE + SGD | 18.7 ± 0.3% |
| CE + Adam | 10.2 ± 0.0% |
| BCE + SGD | 12.1 ± 3.1% |
| BCE + Adam | 13.3 ± 4.4% |
| **BCE Task-Only + SGD** | **41.8 ± 10.4%** |
| BCE Task-Only + Adam | 19.3 ± 5.3% |
| Joint CE | 98.1 ± 0.3% |
| Joint BCE | 98.5 ± 0.0% |

**Results (Multi-head, mean ± std)**:
| Method | Avg Acc |
|--------|---------|
| CE + SGD | **91.9 ± 4.8%** |
| CE + Adam | 51.8 ± 0.1% |
| BCE + SGD | 68.5 ± 10.4% |
| BCE + Adam | 53.4 ± 4.1% |
| BCE Task-Only + SGD | **90.5 ± 8.3%** |
| BCE Task-Only + Adam | 66.7 ± 9.6% |
| Joint CE | 99.7 ± 0.1% |
| Joint BCE | 99.8 ± 0.1% |

**Key Findings**:

1. **LeNet shows COMPLETE catastrophic forgetting** with full network training (~10-19% single-head)
2. **BCE Task-Only + SGD is 2x better** (41.8%) but still far from joint training
3. **SGD >> Adam for representation preservation**: Multi-head shows CE+SGD at 91.9% vs CE+Adam at 51.8%
4. This is **identical pattern to MLP** - architecture doesn't help when training full network

**Critical Insight - Frozen vs Full Network**:

| Setting | LeNet Constant LR |
|---------|-------------------|
| Frozen Embeddings | **97.5%** |
| Full Network | **18.7%** |

**The frozen embedding experiment was MISLEADING!** LeNet's apparent robustness came entirely from:
1. Frozen embeddings (backbone doesn't change)
2. High-quality pre-trained features

When training the full network:
- The backbone changes, destroying old task representations
- LeNet shows the same catastrophic forgetting as MLP
- Architecture provides NO inherent protection

**Implications**:
- The calibration problem (output layer) is secondary
- The PRIMARY problem is backbone representation shift
- Frozen embeddings experiments only test output layer dynamics
- Full network training reveals the true forgetting problem

**Plots**: `mnist_continual_bce_lenet_20260102_results.png`

---

## 2026-01-02 13:48 - Frozen Embeddings with ResNet Architecture

**File**: `frozen_embeddings_resnet_20260102.py`

**Purpose**: Continue testing embedding architecture effects on continual learning. Compare ResNet embeddings (64-dim) vs LeNet (84-dim) and MLP (200-dim).

**Configuration**:
- Pre-training: 10 epochs, Adam lr=0.01
- Pre-training accuracy: **99.2%** (highest of all architectures)
- Continual training: 5 epochs per task, SGD lr=0.1
- Embedding dimension: 64 (after global average pooling)
- ResNet architecture: 3 residual stages (16→32→64 channels), BatchNorm

**Results**:
| Method | Single-head | Multi-head |
|--------|-------------|------------|
| BCE Constant LR | 71.6% | **100.0%** |
| BCE Task-Only | **98.3%** | 100.0% |
| BCE Adjusted LR | **98.4%** | 100.0% |
| Joint BCE | 99.4% | 100.0% |

**Key Findings**:
1. **Perfect multi-head accuracy (100%)** for ALL methods - embeddings are perfectly separable!
2. **Constant LR fails (71.6%)** - similar to MLP, despite perfect embeddings
3. **Task-Only and Adjusted LR both work (98.3-98.4%)** - nearly matching joint training
4. This is a **middle ground** between MLP (all fail) and LeNet (all succeed)

**Logit Evolution Analysis**:
- Constant LR: Logits decay toward small values (0-5 range), disrupting calibration
- Task-Only: Maintains stable logits (6-9 range) for all classes
- Adjusted LR: Similar to Task-Only, stable logit maintenance

**The ResNet Puzzle - Why Does Constant LR Fail Despite Perfect Embeddings?**

ResNet achieves 100% multi-head accuracy (perfect class separation), yet Constant LR only gets 71.6% single-head. This reveals:

1. **The problem is purely calibration**: When all classes see y=0 during later tasks, their logits decay
2. **Task-Only solves it**: Simply not training old class outputs maintains calibration
3. **Adjusted LR also solves it**: Carefully computed LRs achieve the same effect

**Architecture Comparison Summary**:
| Architecture | Embed Dim | Constant LR | Task-Only | Adjusted LR | Joint |
|--------------|-----------|-------------|-----------|-------------|-------|
| MLP | 200 | 72.3% | 74.0% | 87.4% | 97.0% |
| LeNet | 84 | **97.5%** | 96.4% | 97.4% | 98.5% |
| ResNet | 64 | 71.6% | **98.3%** | **98.4%** | 99.4% |

**Insights**:

1. **LeNet is special**: It doesn't suffer from the calibration problem at all - Constant LR works
2. **ResNet embeddings are "fragile"**: Despite 100% multi-head, they need output protection
3. **MLP is the worst**: Both embedding quality AND calibration issues
4. **Lower embedding dimension ≠ better**: 64-dim ResNet needs protection, 84-dim LeNet doesn't

**Hypothesis**: LeNet's fc2 layer (after two FC layers) may create more "spread out" representations that are robust to logit drift. ResNet's global average pooling creates compact but fragile representations where relative ordering matters more.

**Plots**: `frozen_embeddings_resnet_20260102_results.png`

---

## 2026-01-02 13:37 - Frozen Embeddings with LeNet Architecture

**File**: `frozen_embeddings_lenet_20260102.py`

**Purpose**: Test whether embedding architecture affects continual learning dynamics. Compare LeNet embeddings (84-dim) vs MLP embeddings (200-dim) from the original experiment.

**Configuration**:
- Pre-training: 10 epochs, Adam lr=0.01
- Continual training: 5 epochs per task, SGD lr=0.1
- Embedding dimension: 84 (LeNet fc2 layer)
- LeNet architecture: Conv 6→16 channels, FC 400→120→84→classifier

**Results**:
| Method | Single-head | Multi-head |
|--------|-------------|------------|
| BCE Constant LR | **97.5%** | 99.6% |
| BCE Task-Only | 96.4% | 99.6% |
| BCE Adjusted LR | 97.4% | 99.6% |
| Joint BCE | 98.5% | 99.7% |

**Key Findings**:
1. **LeNet embeddings show almost NO forgetting!** Constant LR achieves 97.5% vs 72.3% for MLP
2. **Task-Only performs WORSE** (96.4%) than Constant LR (97.5%) - opposite of MLP!
3. **Adjusted LR provides no benefit** (97.4% ≈ 97.5%) - the problem it solves doesn't exist here
4. All methods within 2% of joint training (98.5%)

**Logit Evolution Observations**:
- Constant LR: Logits evolve stably, ending at reasonable values (2-18 range)
- Task-Only: Creates extreme logit imbalance (Class 2 at 330, Class 5 at 161, etc.)
- Adjusted LR: Similar stable evolution to Constant LR

**Why LeNet Embeddings Don't Suffer from Forgetting**:

The key insight is that LeNet's convolutional features create **more separable embeddings**:
1. Conv layers learn spatial hierarchies that generalize across classes
2. 84-dim embeddings may be more compact/orthogonal than 200-dim MLP embeddings
3. LeNet achieves higher pre-training accuracy, suggesting better representations

**Comparison with MLP Embeddings**:
| Method | MLP (200-dim) | LeNet (84-dim) |
|--------|---------------|----------------|
| Constant LR | 72.3% | **97.5%** |
| Task-Only | 74.0% | 96.4% |
| Adjusted LR | 87.4% | 97.4% |
| Joint | 97.0% | 98.5% |

**Insight**: The forgetting problem observed with MLP embeddings may be due to **embedding quality**, not just output layer dynamics. LeNet's convolutional features are inherently more suitable for continual learning.

**Plots**: `frozen_embeddings_lenet_20260102_results.png`

**Notes**:
- This challenges the assumption that output layer calibration is the main issue
- With good embeddings, even naive constant LR works nearly optimally
- Follow-up: Test ResNet embeddings to see if this pattern continues

---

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

## 2026-01-01 21:00 - BCE Task-Only Mode Discovery

**File**: `mnist_continual_bce_20260101_212752.py` (updated)

**Purpose**: Added "task-only" mode to BCE training, where gradients only flow through the current task's 2 classes (no y=0 gradient for old classes at the output layer).

**Key Results (Single-head)**:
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

**Key Insight - Two Sources of Forgetting**:
1. **Output layer interference**: Old class logits get pushed to extreme values (y=0 targets)
2. **Backbone representation shift**: Hidden layer weights change, destroying old representations

BCE Task-Only addresses source #1, while SGD (vs Adam) mitigates source #2 by making smaller, more stable updates.

**Why Adam Hurts**: Adam's momentum causes backbone representation shift, causing interference even when output layer is protected.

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

## Earlier Experiments (Undated)

The following experiments were conducted earlier in the research timeline but weren't formally logged at the time. They are documented here for completeness.

---

## Continual Adam: Adam with Persistent Curvature Memory

**File**: `continual_adam.py`

**Purpose**: Test whether Adam with persistent second-moment accumulation across tasks can reduce forgetting. Standard Adam's second moment v decays, forgetting old task curvature. Continual Adam accumulates v across tasks, approximating (H_old + H_current)^(-1).

**Update Rule**:
```
m = β₁ m + (1 - β₁) g           # Standard momentum
v = β₂ v + (1 - β₂) g²          # Current task second moment
Δθ = -η m / √(v_old + v + ε)    # Use accumulated curvature
```
At task boundaries: `v_old += v`

**Accumulation Modes Tested**:
- **add**: v_old += v (sum of all task curvatures)
- **max**: v_old = max(v_old, v) (peak curvature)
- **weighted**: step-weighted average across tasks

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.001
- Seeds: 3

**Results (Mean ± Std)**:
| Method | Single-head | Multi-head |
|--------|-------------|------------|
| SGD | ~19% | ~97% |
| Adam | ~18% | ~60% |
| Continual Adam (add) | ~19% | ~75% |
| Continual Adam (max) | ~19% | ~70% |
| Continual Adam (weighted) | ~19% | ~72% |
| Joint Adam | ~96% | ~99% |

**Key Findings**:
1. **Single-head: No benefit** - all continual methods show complete catastrophic forgetting (~19%)
2. **Multi-head: Modest improvement** - Continual Adam preserves representations better than standard Adam (75% vs 60%)
3. **Best accumulation mode**: "add" performs slightly better than "max" or "weighted"
4. **SGD still wins for multi-head** (97% vs 75%) - simple SGD preserves representations better

**Insight**: Curvature accumulation helps preserve representations but doesn't solve the fundamental forgetting problem at the output layer. The backbone still shifts enough to cause complete single-head forgetting.

**Plots**: `continual_adam.png`

---

## Online Curvature Estimation for LR Selection

**File**: `mnist_continual.py`

**Purpose**: Use online curvature estimation to automatically determine the learning rate for continued training, based on the theory from `lr_decay_multiple_datasets.md`.

**Key Formula**:
```
η = (1 - w^(1/n)) / a
```
where:
- w = desired weight on old data (e.g., (k-1)/k for equal weighting of k tasks)
- n = number of training steps on new task
- a = effective curvature (estimated online during training)

**Approach**:
1. Train task 1 with base LR, estimate curvature online
2. Use smoothed curvature estimate to compute LR for task 2
3. Continue for subsequent tasks, updating curvature estimate each task

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Base learning rate: 0.01
- Architecture: SimpleMLP (400-200)

**Methods Compared**:
- Constant LR (baseline)
- Formula-based LR (using online curvature)
- Heuristic 0.7x decay (simple geometric decay)
- Joint training (upper bound)

**Results**:
| Method | Avg Acc | T1 Acc | T5 Acc |
|--------|---------|--------|--------|
| Constant LR | ~19% | ~0% | ~95% |
| Formula-based | ~38% | ~90% | ~0% |
| Heuristic 0.7x | ~32% | ~95% | ~0% |
| Joint | ~95% | ~97% | ~96% |

**Key Findings**:
1. **Formula-based LR provides significant improvement** (38% vs 19% constant)
2. **But creates the OPPOSITE problem** - preserves old tasks (90% T1) while completely failing on new tasks (0% T5)
3. **Heuristic decay shows similar pattern** - 95% T1 retention but 0% T5
4. **The LR decays too aggressively** - by Task 5, LR is ~10^-4 (formula) or 10^-5 (heuristic), making new learning impossible
5. **Curvature estimates increase over training** (a = 1.4 → 5.9 → 9.0 → 11.0 → 10.4), leading to progressively smaller LRs

**The Core Trade-off**: 
- Constant LR: Learns new tasks perfectly but forgets old tasks completely
- Formula-based LR: Preserves old tasks but can't learn new tasks at all
- Neither achieves the balanced learning of joint training (95%)

**Plots**: `mnist_continual.png`

**Notes**: The formula η = (1 - w^(1/n)) / a with increasing curvature causes LR to collapse exponentially. This reveals the fundamental tension: protecting old knowledge requires small LR, but learning new tasks requires large LR.

---

## Baseline Continual Learning Comparison

**File**: `mnist_continual_baseline.py`

**Purpose**: Establish baselines for continual learning by comparing constant SGD/Adam (exhibiting catastrophic forgetting) with joint training (upper bounds).

**Methods**:
1. **Constant SGD**: Standard SGD with fixed LR, trained sequentially
2. **Constant Adam**: Adam optimizer with fixed LR, trained sequentially
3. **Joint SGD**: Train on all tasks simultaneously (upper bound)
4. **Joint Adam**: Train on all tasks simultaneously (upper bound)

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.01
- Architecture: SimpleMLP (400-200, no output bias)

**Results**:
| Method | Single-head | Multi-head |
|--------|-------------|------------|
| Constant SGD | ~19% | ~97% |
| Constant Adam | ~18% | ~60% |
| Joint SGD | ~96% | ~99% |
| Joint Adam | ~96% | ~99% |

**Key Findings**:
1. **Complete catastrophic forgetting** for both continual methods (~19% single-head)
2. **SGD >> Adam for multi-head** (97% vs 60%) - SGD preserves representations much better
3. **Joint training works equally well** for both optimizers

**Insight**: The forgetting curves show that each task is completely forgotten as soon as the next task begins training. The problem is in the backbone representation shift, not just output layer calibration.

**Plots**: `mnist_continual_baseline.png`

---

## Improved Continual Learning with Confidence-Weighted Curvature

**File**: `mnist_continual_improved.py`

**Purpose**: Address the insight that for cross-entropy loss, curvature = p(1-p) varies with confidence. After task k, the model is confident on old classes → low curvature for old task outputs. The linear formula systematically underestimates the required LR.

**Improvements**:
1. Track confidence-weighted curvature (how confident is the model?)
2. Compare with Adam (which implicitly handles varying curvature via adaptive LR)
3. Add empirical LR search to find what actually works
4. Add diagnostic for prediction confidence at task boundaries

**Methods Compared**:
- constant: Fixed LR (SGD)
- linear_formula: LR based on linear curvature estimate
- corrected_formula: LR based on confidence-weighted curvature (accounts for p(1-p) varying)
- adam: Adam optimizer (adaptive LR)
- Joint: Upper bound

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Base learning rate: 0.01

**Results**:
| Method | Single-head | Multi-head |
|--------|-------------|------------|
| constant | 19.4% | 96.9% |
| linear_formula | 38.0% | 73.4% |
| corrected_formula | 42.5% | 78.9% |
| adam | 19.7% | 57.9% |
| Joint | 95.1% | 99.3% |

**Key Findings**:
1. **Formula-based LRs significantly improve single-head** (38-42% vs 19%)
2. **Corrected formula beats linear formula** (42.5% vs 38.0%) - confidence-weighted curvature helps
3. **BUT formula methods hurt multi-head** (73-79% vs 97%) - they damage representations
4. **Adam is worst for representations** (57.9% multi-head) despite adaptive LR
5. **Trade-off exposed**: Formula methods sacrifice representation quality for output calibration

**The Core Insight**:
- Constant LR: Learns good representations (97% multi-head) but wrong output calibration (19% single-head)
- Formula LRs: Better output calibration (38-42% single-head) but damaged representations (73-79% multi-head)
- The aggressive LR decay needed to preserve old task outputs prevents proper feature learning

**Curvature Behavior**:
- linear_formula: curvature increases monotonically (1→7→11→12→13)
- corrected_formula: curvature spikes then stabilizes (1→14→12→12→13)
- Different curvature estimates lead to different LR schedules

**Plots**: `mnist_continual_improved.png`

---

## BatchNorm vs LayerNorm for Continual Learning

**File**: `mnist_continual_batchnorm.py`

**Purpose**: Compare different normalization strategies (none, BatchNorm, LayerNorm) with constant and corrected LR formulas. Focus on single-head evaluation.

**Architectures**:
1. **SimpleMLP**: No normalization (baseline)
2. **MLPWithBatchNorm**: Standard batch normalization before each ReLU
3. **MLPWithLayerNorm**: Layer normalization (task-agnostic)

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.01

**Results (Single-head)**:
| Architecture | Constant LR | Corrected LR | Joint |
|--------------|-------------|--------------|-------|
| Simple | 19.4% | 48.4% | 95.2% |
| BatchNorm | 19.7% | 51.5% | 97.6% |
| LayerNorm | 19.6% | **57.9%** | - |

**Key Findings**:
1. **Corrected LR provides HUGE improvement** for all architectures (+29-38%)
2. **LayerNorm + Corrected is best** (57.9%) - outperforms Simple and BatchNorm
3. **All constant LR methods show complete forgetting** (~19-20%)
4. **BatchNorm + Corrected beats Simple + Corrected** (51.5% vs 48.4%)

**Curvature Behavior by Architecture**:
- Simple: Curvature is erratic (7→11→5→3→16), LR schedule unstable
- BatchNorm: Curvature more stable (7→12→10→6→8)
- LayerNorm: Curvature most stable (6-8 range, ends at ~2), enabling most aggressive LR decay

**LR Schedules**:
All corrected methods decay from 0.01 to ~10^-4 by Task 5, but:
- LayerNorm decays most aggressively (lowest final LR)
- This aggressive decay preserves old task knowledge better

**Why LayerNorm Wins**:
LayerNorm's stable curvature estimates lead to smoother LR decay. The forgetting curves (top row, dashed lines) show LayerNorm retains T1/T2 accuracy better throughout training, while still learning new tasks.

**Insight**: Architecture choice DOES matter for continual learning with LR correction - LayerNorm's task-agnostic normalization provides more stable optimization dynamics.

**Plots**: `mnist_continual_batchnorm.png`

---

## Empirical LR Search for Continual Learning

**File**: `mnist_continual_empirical_lr.py`

**Purpose**: Instead of using a formula-based LR correction (which has no closed form for multiclass), empirically search for the optimal LR at each task boundary.

**Approach**:
1. Hold out a small validation set from each task
2. Before training on task T+1, search over candidate LRs
3. For each candidate LR, do a short "probe" training run
4. Evaluate on validation data from all tasks seen so far
5. Pick the LR that best balances old and new task performance

**Configuration**:
- Epochs per task: 2
- Probe epochs: 1
- Candidate LRs: searched empirically
- Architectures: Simple, BatchNorm, LayerNorm
- Search modes: emp-avg (average validation acc), emp-weighted (weighted by task)

**Results (Single-head)**:
| Configuration | Avg Acc | T1 Acc | T5 Acc |
|---------------|---------|--------|--------|
| Simple (const) | ~19% | 0% | 19.3% |
| Simple (emp-avg) | ~46% | ~95% | 45.6% |
| Simple (emp-weighted) | ~51% | ~95% | 50.5% |
| BatchNorm (const) | ~19% | 0% | 19.6% |
| BatchNorm (emp-avg) | ~55% | ~95% | 14.5% |
| BatchNorm (emp-weighted) | ~51% | ~95% | 53.0% |
| LayerNorm (const) | ~21% | 0% | 20.6% |
| LayerNorm (emp-avg) | ~55% | ~95% | 34.1% |
| LayerNorm (emp-weighted) | ~51% | ~95% | 51.8% |

Joint baselines: Simple 94.7%, BN 97.6%, LN 97.6%

**Key Findings**:
1. **Empirical search provides HUGE improvement** (19% → 46-55%)
2. **Near-perfect T1 retention** (~95%) for all empirical methods
3. **emp-avg vs emp-weighted trade-off**:
   - emp-avg: Higher average (55%) but lower T5 (14-34%)
   - emp-weighted: More balanced (51%) with better T5 (50-53%)
4. **BatchNorm + emp-avg has worst T5** (14.5%) - over-protects old tasks

**LR Search Landscape (Task 2)**:
- All architectures show peak validation accuracy around LR = 10^-3
- Too small (10^-4): Can't learn new task
- Too large (10^-2): Destroys old task representations
- Sweet spot is architecture-dependent

**Selected LR Schedules**:
- emp-avg methods select moderate decay (10^-2 → 10^-3 → 10^-4)
- emp-weighted methods decay more aggressively
- LayerNorm (emp-weighted) decays most aggressively to ~10^-4

**Insight**: Empirical search finds the optimal trade-off between old and new task performance. The emp-weighted variant better balances learning new tasks vs retaining old ones, achieving ~51% average with good T5 performance.

**Plots**: `mnist_continual_empirical_lr.png`

---

## EWC and RWalk Baselines

**File**: `mnist_continual_ewc_rwalk.py`

**Purpose**: Implement standard continual learning baselines: EWC (Elastic Weight Consolidation) and RWalk (Riemannian Walk).

**Methods**:
- **EWC**: Penalize deviation from previous-task parameters using a diagonal Fisher approximation
- **RWalk**: Combine an EWC-like Fisher term with a Synaptic Intelligence-style path integral importance estimate

**Implementation Notes**:
- Uses **online consolidation**: after each task, update a single (theta_star, importance) pair rather than storing per-task constraints
- Fisher diagonal estimated from squared gradients of NLL on the task data
- RWalk path integral uses w += -Δθ ⊙ g during training; omega = w / (Δθ_total² + eps) at task end

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.01
- Lambda (regularization): 100
- Fisher batches: 10
- SI epsilon: 0.1

**Results (Single-head)**:
| Method | Avg Acc | T1 Final | T5 Final |
|--------|---------|----------|----------|
| Constant | 19.4% | 0% | ~96% |
| EWC | 19.3% | 0% | ~96% |
| RWalk | **39.4%** | ~98% | ~96% |
| Joint | 95.0% | ~98% | ~93% |

**Key Findings**:
1. **EWC provides NO improvement** (19.3% ≈ 19.4%) - complete failure!
2. **RWalk provides 2x improvement** (39.4% vs 19.4%)
3. **RWalk preserves T1 nearly perfectly** (~97-98% throughout all tasks)
4. **EWC shows complete catastrophic forgetting** - same pattern as constant LR

**Forgetting Behavior**:
- **Constant & EWC**: T1 drops from 100% → 0% immediately after Task 2 begins
- **RWalk**: T1 stays at ~97% throughout training (see top-right "Forgetting Proxy" plot)

**Why EWC Fails but RWalk Works**:
- EWC's Fisher diagonal may not capture the right importance structure for this task
- RWalk's path integral (Synaptic Intelligence component) provides better importance estimates
- The combination of Fisher + path integral in RWalk is crucial

**Per-Task Analysis (RWalk)**:
- T1: 98% (excellent retention)
- T2: ~0% (sacrificed)
- T3: ~4% (sacrificed)
- T4: ~16% (partial)
- T5: 96% (current task learned well)

RWalk achieves high average by strongly preserving T1 while learning T5, but middle tasks (T2-T4) are still forgotten.

**Insight**: RWalk's 39.4% shows regularization-based methods CAN help significantly, but the improvement comes from preserving T1 (first task bias) rather than balanced retention across all tasks.

**Plots**: `mnist_continual_ewc_rwalk.png`

---

