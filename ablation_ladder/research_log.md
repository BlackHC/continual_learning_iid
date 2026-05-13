# Ablation Ladder: Cumulative Impact of Each Design Decision

## Overview

This experiment systematically isolates the contribution of each design decision in our continual learning pipeline by building up from the worst reasonable baseline to the best known configuration, one change at a time. Each step adds exactly one modification on top of the previous step.

**Setup**: Split MNIST (5 tasks, 2 classes each: {0,1}, {2,3}, {4,5}, {6,7}, {8,9}), trained sequentially. Model is a SimpleMLP (784→400→200→10) with ReLU activations. All results averaged over 3 seeds.

**Evaluation**:
- **Single-head (SH)**: Model predicts across all 10 classes without knowing which task a sample belongs to. This is the hard, realistic metric.
- **Multi-head (MH)**: Model only predicts within the 2 classes of the correct task (oracle task identity). Measures representation quality independent of output calibration.

---

## Results

| Step | Description | Single-Head | Multi-Head | Δ SH | Δ MH |
|------|------------|-------------|------------|------|------|
| 0 | CE + Adam (worst baseline) | 19.6% ± 0.0 | 71.3% ± 5.8 | — | — |
| 1 | CE + SGD | 19.4% ± 0.0 | 97.5% ± 0.4 | −0.2pp | **+26.2pp** |
| 2 | BCE Task-Only (naive, unscaled) | 58.1% ± 0.9 | 96.6% ± 0.1 | **+38.8pp** | −0.9pp |
| 3 | BCE Task-Only (scaled — bug fix) | 51.2% ± 1.8 | 96.6% ± 0.1 | **−7.0pp** | +0.0pp |
| 4 | + BCE Proto-Reg (scaled) | 90.2% ± 0.2 | 98.2% ± 0.1 | **+39.0pp** | +1.6pp |
| 5 | + 4 epochs (instead of 2) | 91.1% ± 0.2 | 98.6% ± 0.0 | +0.9pp | +0.4pp |
| ↑ | Joint training (upper bound) | 95.2% ± 0.1 | 99.3% ± 0.0 | +4.1pp | +0.7pp |

**Plots**:

<img src="ablation_ladder_20260405_ladder.png" alt="Ablation ladder bar chart" style="max-width: 100%; height: auto;" />

<img src="ablation_ladder_20260405_sh_vs_mh.png" alt="Single-head vs multi-head comparison" style="max-width: 100%; height: auto;" />

<img src="ablation_ladder_20260405_per_task.png" alt="Per-task accuracy breakdown" style="max-width: 100%; height: auto;" />

---

## Step-by-Step Analysis

### Step 0 → Step 1: SGD instead of Adam (+26pp multi-head)

**Config change**: Optimizer from Adam (lr=0.001) to SGD (lr=0.01).

| | Single-Head | Multi-Head |
|---|---|---|
| CE + Adam | 19.6% | 71.3% |
| CE + SGD | 19.4% | **97.5%** |

Single-head is identical (~19%) — both suffer complete catastrophic forgetting. But multi-head reveals a dramatic difference: SGD preserves representations nearly perfectly (97.5%) while Adam destroys them (71.3%).

**Why**: Adam's per-parameter adaptive learning rates and momentum cause the backbone weights to drift far from their original values, even for parameters that were well-tuned on earlier tasks. SGD's uniform, non-adaptive updates are inherently more conservative, causing less representational drift.

**Insight**: Single-head accuracy alone hides the optimizer's impact. The representations are fine with SGD — the problem is entirely in the output layer (logit calibration across all 10 classes). This frames the rest of the ladder: Steps 2-5 are about fixing the output layer problem on top of SGD's already-good representations.

---

### Step 1 → Step 2: BCE Task-Only (+38.8pp single-head)

**Config change**: Loss from CE (softmax + cross-entropy over all 10 classes) to BCE (sigmoid + binary cross-entropy), computed only on the current task's 2 class outputs. Old class logits receive no gradient.

| | Single-Head | Multi-Head |
|---|---|---|
| CE + SGD | 19.4% | 97.5% |
| BCE Task-Only (naive) | **58.1%** | 96.6% |

This is the first big jump. By switching to BCE and only training the current task's outputs, old class logits are frozen in place. Since SGD already preserves representations well (97.5% MH), freezing the output layer is sufficient to prevent most forgetting.

**Why BCE, not CE?** CE Task-Only does *not* work (~19%, tested in v1 of this experiment). With CE, the softmax normalization creates competition between all 10 classes: even if you mask gradients to old class logits, the softmax still divides probability mass among all classes. When new class logits increase, old class probabilities decrease mechanically. BCE with sigmoid treats each class independently — freezing an old class logit truly freezes its output probability.

**Per-task pattern**: Task 1 accuracy is well preserved (~65-70%), but later tasks are still partially forgotten. The method only protects the output layer; the backbone still shifts somewhat as new tasks are learned, causing downstream changes in how frozen logits map to decisions.

**Limitation**: 58.1% is 3× better than baseline but still 37pp below joint training. The method only addresses output interference — backbone representation shift (the harder problem) is not addressed.

---

### Step 2 → Step 3: BCE Scaling Fix (−7.0pp single-head)

**Config change**: Multiply BCE loss by `len(task_classes)` (=2) to correct the gradient magnitude mismatch.

| | Single-Head | Multi-Head |
|---|---|---|
| BCE Task-Only (naive) | 58.1% | 96.6% |
| BCE Task-Only (scaled) | **51.2%** | 96.6% |

**This step intentionally makes things worse.** It exists as a pedagogical "pitfall warning."

**The bug**: `F.binary_cross_entropy_with_logits(logits, targets, reduction='mean')` averages over batch × num_classes_in_loss. With 2 classes in the loss, the mean divides by B×2 instead of just B. This makes BCE gradients 2× smaller than the CE equivalent. The "fix" is to multiply by the number of classes in the loss.

**Why it hurts here**: At a fixed `lr=0.01`, the ×2 scaling effectively doubles the learning rate. The original unscaled version accidentally benefited from having a smaller effective LR — slower, more conservative updates are better for continual learning. The "correct" gradients are too aggressive at this LR.

**Why it matters anyway**:
1. **Correctness**: Without scaling, BCE and CE at the same nominal LR produce different gradient magnitudes, making cross-method comparisons invalid.
2. **Scalability**: With 10 classes (full BCE in Step 4), the discrepancy is 10×, not 2× — large enough to require 8-16× more epochs to converge. This was a real bug in this codebase that took months to identify.
3. **Reproducibility**: If you fix the scaling, you must re-tune your learning rate.

**Multi-head is unaffected** (96.6% both ways), confirming this is purely an output-layer calibration issue.

---

### Step 3 → Step 4: Prototype Functional Regularization (+39.0pp single-head)

**Config change**: After each task, compute a PCA eigenspace for each learned class (top 10 components). Before training the next task, generate 100 prototype samples per class, capture the model's sigmoid output on them, and add a BCE regularization loss that penalizes deviations from those captured outputs.

| | Single-Head | Multi-Head |
|---|---|---|
| BCE Task-Only (scaled) | 51.2% | 96.6% |
| + BCE Proto-Reg (scaled) | **90.2%** | **98.2%** |

The second massive jump and the most important technique in the ladder. Prototype regularization nearly eliminates catastrophic forgetting, achieving 90.2% — only 5.0pp below joint training.

**How it works**:
1. After training on Task t, compute class mean and top-K eigenvectors for each class seen so far
2. Store these as compact "prototypes" (~10×784 floats per class)
3. Before training Task t+1, generate synthetic samples by sampling from N(mean, V·diag(λ)·V^T)
4. Run the model on these synthetic samples and record sigmoid probabilities
5. During training on Task t+1, add a regularization term: BCE between current and captured probabilities on the prototype samples
6. Weight regularization by Bayesian evidence ratio: `N_old / (N_old + N_new)`
7. For classes not yet seen when prototypes were captured, target probability = 0 (prevent new classes from activating on old samples)

**Why prototypes work better than stored real samples**: Previous experiments (prototype_ablations_20260112) showed that at N=10 samples per class, prototypes achieve 80.2% vs real samples' 27.2% (3× better). Prototypes are centered on the class mean and systematically cover the main modes of variation, making them more representative and less prone to outlier-driven overfitting.

**The BCE scaling fix matters here**: Both the training loss AND the regularization loss are scaled by `num_classes` (=10). Earlier experiments showed that scaling only the training loss breaks the training-regularization balance (90.4% → 71.7%). Both must be scaled together.

**Per-task pattern**: All 5 tasks are now well-preserved (80-95% per task), with Task 1 showing the highest accuracy and a gentle decline for later tasks.

---

### Step 4 → Step 5: More Epochs (+0.9pp single-head)

**Config change**: 4 epochs per task instead of 2.

| | Single-Head | Multi-Head |
|---|---|---|
| BCE Proto-Reg (2 epochs) | 90.2% | 98.2% |
| BCE Proto-Reg (4 epochs) | **91.1%** | **98.6%** |

Diminishing returns. The prototype regularization is already highly efficient at 2 epochs. More training helps slightly but risks overfitting to the current task at the expense of regularization. Prior experiments showed that 8 epochs gives 90.3% with CE Proto-Reg (actually slightly worse than 4 epochs at 90.6%), suggesting a sweet spot around 4 epochs.

---

### Upper Bound: Joint Training (95.2%)

Training a single model on all 5 tasks simultaneously for 10 epochs. This sees all data at once — no sequential learning, no forgetting.

The best continual method (Step 5: 91.1%) is **4.1pp below** the joint upper bound. This remaining gap represents the fundamental cost of sequential learning that our current methods cannot close without either:
- Full replay (storing all training data)
- Architectural solutions (separate capacity per task)

---

## Key Insights

### 1. Two Independent Sources of Forgetting

The ladder clearly separates two forgetting mechanisms:

| Source | Symptom | Fix | Impact |
|--------|---------|-----|--------|
| **Output layer interference** | Low SH, high MH | BCE Task-Only (Step 2) | +38.8pp SH |
| **Backbone representation shift** | Low MH | SGD over Adam (Step 1) | +26pp MH |

Step 1 (SGD) fixes the backbone. Step 2 (BCE Task-Only) fixes the output layer. Steps 3-5 (Proto-Reg) address both simultaneously through functional regularization.

### 2. CE vs BCE for Output Protection

CE Task-Only doesn't work because softmax creates implicit competition between classes. BCE with sigmoid outputs is essential for Task-Only strategies. This is a structural property of the loss function, not a tuning issue.

### 3. The Scaling "Fix" Isn't Always a Win

The BCE mean-reduction bug (averaging over batch × classes) produces gradients that are num_classes-times smaller than CE. Fixing this is important for:
- Cross-method comparability
- Large num_classes settings (10× discrepancy at 10 classes)
- Matching CE convergence speed

But at a fixed learning rate, the "correct" larger gradients can overshoot, requiring LR re-tuning. The lesson: **correctness fixes can hurt empirically if hyperparameters were implicitly tuned to the bug.**

### 4. Prototypes > Real Sample Replay

Prototype-based regularization achieves 90.2% with just 100 generated samples per class, while storing only ~10 eigenvectors per class (~31 KB total for 10 classes). This is both more storage-efficient and more effective than replay with stored real samples.

### 5. Diminishing Returns at the Top

The first three real improvements (SGD, Task-Only, Proto-Reg) account for ~96% of the total improvement from baseline to best. Additional tuning (epochs, BCE vs CE) adds only marginal gains. The 4.1pp gap to joint training appears to be a structural limitation.

---

## Configuration

```python
# Shared across all steps
Architecture:     SimpleMLP (784 → 400 → 200 → 10, ReLU)
Dataset:          Split MNIST (5 tasks × 2 classes)
Batch size:       128
Seeds:            3
Evaluation:       Single-head (argmax over all 10) and Multi-head (argmax within task classes)

# Step-specific
Steps 0-3:        lr=0.01 (SGD) or lr=0.001 (Adam), 2 epochs/task
Steps 4-5:        lr=0.01, K=10 PCA components, 100 prototype samples/class, Bayesian weighting
Step 5:           4 epochs/task (vs 2 for all others)
Joint:            lr=0.01, 10 epochs on all data simultaneously
```

---

## File

**Experiment script**: `ablation_ladder_20260405.py`

**Plots**:
- `ablation_ladder_20260405_ladder.png` — main bar chart with cumulative deltas
- `ablation_ladder_20260405_per_task.png` — per-task accuracy breakdown across all steps
- `ablation_ladder_20260405_sh_vs_mh.png` — single-head vs multi-head comparison
