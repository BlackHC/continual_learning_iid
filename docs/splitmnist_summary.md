# Split MNIST Experiments: Summary and Recommendations

This document summarizes the findings from experiments in the `splitmnist/` folder, focusing on what works, what doesn't, and where to focus future efforts.

## Experimental Setup

All experiments use the standard **Split MNIST** benchmark:
- 5 sequential tasks, each with 2 digit classes: T1=(0,1), T2=(2,3), T3=(4,5), T4=(6,7), T5=(8,9)
- ~12,000 training samples per task, ~2,000 test samples per task
- Simple MLP architecture: 784 → 400 → 200 → 10 (unless otherwise noted)
- 2 epochs per task, batch size 128, base LR 0.01

**Two evaluation modes:**
1. **Single-head**: Predict from all 10 classes (class-incremental; harder)
2. **Multi-head**: Predict only within task's 2 classes (task-aware oracle; easier)

---

## Results Overview

| Method | Single-head Avg | Multi-head Avg | Notes |
|:-------|:---------------:|:--------------:|:------|
| Constant SGD | 19.4% | 96.7% | Complete forgetting (baseline) |
| Constant Adam | 19.5% | 58.1% | Adam forgets more in multi-head |
| Joint Training | **95.1%** | **99.3%** | Upper bound (all data at once) |
| Formula LR (η=(1-w^(1/n))/a) | 38.2% | 73.4% | Original theory, too conservative |
| Corrected LR (logistic) | 42.5% | 78.9% | Better, still undershoots |
| LayerNorm + Corrected | **57.9%** | — | Best single-head so far |
| Empirical LR Search | ~46-56% | ~95-98% | Expensive but effective |
| EWC | 19.3% | — | No benefit in single-head |
| RWalk | 39.4% | — | Moderate improvement |
| Continual Adam | 17-19% | 53-58% | No clear benefit over SGD |

---

## Key Findings

### 1. The Single-Head vs Multi-Head Gap is Huge

**Observation**: Constant SGD achieves 96.7% multi-head but only 19.4% single-head.

**Implication**: Most of the forgetting in single-head is **output-layer interference**, not representation forgetting. The features learned for old tasks are largely preserved—the problem is that new task logits dominate old ones.

**Evidence from experiments**:
- After training on all 5 tasks, multi-head accuracy on T1 remains ~97%, but single-head drops to near 0%
- The model "remembers" the features but predicts the wrong class

### 2. Formula-Based LR Reduction Works, But Undershoots

The theoretical formula η = (1 - w^(1/n)) / a significantly reduces forgetting compared to constant LR, but still underperforms:

| Approach | Avg Accuracy | Problem |
|:---------|:------------|:--------|
| Constant | 19.4% | Catastrophic forgetting |
| Linear Formula | 38.2% | Too conservative (LR drops too fast) |
| Corrected Formula | 42.5% | Better, still not optimal |

**Why the linear formula undershoots**: The formula assumes constant curvature, but softmax has curvature p(1-p) which varies from 0.25 (uncertain) to ~0 (confident). After training on a task, the model is confident on old outputs, so their effective curvature is low—meaning the formula overestimates the required LR reduction.

**The corrected formula** applies a confidence-based correction factor, which helps but doesn't fully solve the problem because multi-class softmax dynamics don't have a closed-form solution.

### 3. Architecture Matters: LayerNorm > BatchNorm > Simple

| Architecture | Constant | + Corrected LR | Improvement |
|:-------------|:--------:|:--------------:|:-----------:|
| Simple MLP | 19.4% | 48.4% | +29.0% |
| BatchNorm | 19.7% | 51.5% | +31.8% |
| LayerNorm | 19.6% | **57.9%** | **+38.3%** |

**LayerNorm benefits most from corrected LR scheduling**. This may be because:
- LayerNorm statistics are per-sample (task-agnostic), unlike BatchNorm's running statistics
- LayerNorm has more stable curvature across tasks
- LayerNorm may encourage more stable feature representations

### 4. Empirical LR Search is Effective but Expensive

The empirical LR search approach:
1. Before each new task, probe multiple candidate LRs
2. For each LR, do a short training run and evaluate on validation sets
3. Pick the LR that best balances old and new task performance

**Results**:
- Achieves near-perfect T1 retention (~97-100%) while learning new tasks
- Average accuracy reaches ~46-56% depending on architecture
- The "weighted" objective (prioritizing old task retention) works best

**Downside**: Computational cost—probes 15 LRs × 200 steps per task boundary.

**Key insight from LR landscape**: Optimal LR varies significantly by architecture. Simple MLP prefers higher LRs; LayerNorm can use lower LRs without hurting new task learning.

### 5. Standard CL Methods (EWC, RWalk) Show Limited Benefit

| Method | Single-head | Change from Baseline |
|:-------|:-----------:|:--------------------:|
| Constant | 19.4% | — |
| EWC (λ=1000) | 19.3% | -0.1% |
| RWalk | 39.4% | +20.0% |

**EWC fails** because the Fisher diagonal doesn't capture the right importance for single-head evaluation—the Fisher is estimated on current task loss, which doesn't reflect inter-task interference.

**RWalk helps moderately** by combining Fisher with path-integral importance, but still far from joint training.

### 6. Continual Adam Doesn't Help (Surprisingly)

The hypothesis was that accumulating Adam's second moment (v) across tasks would preserve curvature information. Results:

| Optimizer | Single-head | Multi-head |
|:----------|:-----------:|:----------:|
| SGD | 19.3% | 97.1% |
| Adam | 17.6% | 57.9% |
| Continual Adam (add) | 19.4% | 58.5% |
| Continual Adam (max) | 17.6% | 54.1% |
| Continual Adam (weighted) | 13.1% | 53.2% |

**Key observation**: Adam performs *worse* than SGD in multi-head setting (57.9% vs 97.1%). This suggests Adam's adaptive learning rates cause more interference between task representations, not less.

---

## What Works Best

**For single-head (class-incremental):**
1. **LayerNorm + Corrected LR** (57.9%) — Best balance of simplicity and performance
2. **Empirical LR Search with weighted objective** (~54-56%) — Better retention, higher cost
3. **RWalk** (39.4%) — Standard CL baseline that actually helps

**For multi-head (task-aware):**
1. **SGD with any LR reduction** (~95-98%) — Multi-head is largely solved
2. The problem is almost entirely output-layer interference

---

## Recommendations: Where to Focus

### High Priority

1. **Address Output-Layer Interference Directly**
   
   The 77% gap between multi-head (96.7%) and single-head (19.4%) with constant SGD proves that representation forgetting is small—the problem is logit competition. Consider:
   - Separate output heads per task (but with task inference at test time)
   - Output layer regularization (freeze or slow-update old task logits)
   - Calibration-based approaches (post-hoc adjustment of old task logits)

2. **Per-Layer LR Scaling**
   
   The `per_param_curvature.py` analysis showed different layers have different forgetting rates. Implement per-layer LR scheduling based on estimated curvature.

3. **Hybrid Approach: LR Decay + Output Regularization**
   
   Combine the corrected LR formula (which helps representations) with explicit output-layer protection (EWC-style penalty only on output weights, or frozen output heads).

### Medium Priority

4. **Refine the Corrected Formula**
   
   The logistic correction helps but isn't exact for multiclass softmax. Consider:
   - Per-class curvature tracking
   - Adaptive correction based on measured forgetting
   - Online adjustment of the correction factor

5. **Improve Continual Adam**
   
   Current implementation shows no benefit. Investigate:
   - Why Adam hurts multi-head performance (feature interference?)
   - Per-parameter accumulation strategies
   - Combining curvature memory with LR scheduling

### Lower Priority (Diminishing Returns)

6. **EWC Improvements**: Standard EWC doesn't help in single-head. Would need task-aware Fisher estimation.

7. **More Sophisticated Normalization**: GN, Instance Norm, etc. LayerNorm already works well.

---

## Quantitative Targets

| Metric | Current Best | Target | Gap |
|:-------|:------------:|:------:|:---:|
| Single-head avg | 57.9% | 80%+ | 22% |
| Multi-head avg | 98%+ | 99% | ~1% (nearly solved) |
| T1 retention (single) | ~40% | 80%+ | 40% |
| Gap to Joint | 37% | <15% | 22% to close |

---

## Summary

The core insight from these experiments is that **catastrophic forgetting in Split MNIST is primarily an output-layer problem, not a representation problem**. The multi-head results prove that features are largely preserved; the single-head failure comes from new task logits overwhelming old ones.

**Best current approach**: LayerNorm + Corrected LR formula achieves 57.9%, nearly 3x the baseline (19.4%) and 60% of the way to joint training (95.1%).

**Next breakthrough** likely requires explicitly addressing output-layer competition—either through architectural changes (separate heads) or targeted regularization (output-only EWC, logit calibration).

The theoretical LR-decay framework is sound and helpful, but alone cannot solve the output-layer interference that dominates single-head evaluation.

