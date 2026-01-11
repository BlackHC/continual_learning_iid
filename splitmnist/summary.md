# Summary of Split MNIST Continual Learning Experiments

Based on extensive experiments documented in `research_log.md`, here's a synthesis of what works, what doesn't, and the key trade-offs.

## What Works

### 1. **BCE Task-Only + SGD** (Best for Full Network Training)
- **59.5% single-head accuracy** — 3× better than baseline (~19%)
- Simple approach: only train output neurons for current task classes (no y=0 gradient for old classes)
- Works because it prevents output layer interference while SGD preserves backbone representations

### 2. **RWalk (Riemannian Walk)**
- **39.4% single-head** — 2× improvement over baseline
- Combines Fisher information (EWC-style) with path integral importance (Synaptic Intelligence)
- Preserves Task 1 nearly perfectly (~98%), but middle tasks still forgotten

### 3. **Frozen Embeddings + Adjusted LR**
- **87.4% single-head** with pre-trained embeddings on all data
- The logistic regression LR formula works when embeddings are frozen and high-quality
- Maintains proper calibration across classes

### 4. **LayerNorm + Corrected LR**
- **57.9% single-head** — best among formula-based approaches
- LayerNorm provides stable curvature estimates → smoother LR decay
- More stable optimization dynamics than BatchNorm or no normalization

### 5. **Empirical LR Search**
- **46-55% single-head** depending on architecture and weighting scheme
- Finds sweet spot LR (~10⁻³) that balances old vs new task performance
- `emp-weighted` variant achieves more balanced performance across tasks

### 6. **SGD >> Adam for Representation Preservation**
- Multi-head: SGD 97% vs Adam 60%
- Adam's momentum causes backbone representation shift even when output layer is protected

---

## What Doesn't Work

### 1. **BCE vs CE Loss** (No Difference)
- Both show complete catastrophic forgetting (~19% single-head)
- The "independent classifiers" intuition doesn't hold — shared backbone still experiences interference

### 2. **EWC (Elastic Weight Consolidation)**
- **Complete failure**: 19.3% ≈ baseline 19.4%
- Fisher diagonal doesn't capture the right importance structure for this task

### 3. **Adam Optimizer for Continual Learning**
- Destroys representations (60% multi-head vs SGD's 97%)
- Even BCE Task-Only fails with Adam (22.8% vs 59.5% with SGD)

### 4. **Constant LR**
- Complete catastrophic forgetting for all architectures and losses
- Only last task remembered (~96% T5, 0% T1)

### 5. **Architecture Alone** (LeNet, ResNet)
- All architectures show ~18-20% single-head with full network training
- **LeNet's apparent robustness came entirely from frozen embeddings**, not the architecture itself

### 6. **Freezing After Task 1**
- Task-1 embeddings are specialized for classes 0,1 only
- All methods suffer — even BCE Adjusted LR only reaches 16.5%

---

## Key Trade-offs

### 1. Output Protection vs Representation Quality

| Approach | Single-head | Multi-head | Trade-off |
|----------|-------------|------------|-----------|
| Constant LR | 19% | **97%** | Good representations, wrong calibration |
| Formula LRs | 38-42% | 73-79% | Better calibration, damaged representations |
| BCE Task-Only + SGD | **59.5%** | 96% | Best balance |

### 2. Old Task Retention vs New Task Learning

The LR decay dilemma:
- **Aggressive decay** (formula-based): T1 ~90%, T5 ~0% — can't learn new tasks
- **No decay** (constant): T1 ~0%, T5 ~96% — forgets old tasks completely
- **Sweet spot**: ~10⁻³ LR found via empirical search

### 3. Embedding Quality Determines Method Effectiveness

| Embedding Source | Best Method | Best Single-head |
|------------------|-------------|------------------|
| Pre-trained on ALL data | Adjusted LR | 87.4% |
| Frozen after Task 1 | Task-Only | 25.2% |
| Full network training | Task-Only + SGD | 59.5% |

### 4. Architecture-Specific Behavior

BCE Task-Only + SGD performance:
- MLP: **59.5%** (best)
- LeNet: 41.8% 
- ResNet: 22.4% (worst)

Deeper networks with BatchNorm may forget *more* with Task-Only protection.

---

## Core Insights

### Two Sources of Forgetting
1. **Output layer interference**: Old class logits pushed toward y=0 targets
2. **Backbone representation shift**: Hidden layer weights change, destroying old representations

> *BCE Task-Only addresses #1, while SGD (vs Adam) mitigates #2.*

### The Frozen Embeddings Trap
- Frozen embeddings experiments **only test output layer dynamics**
- Full network training reveals the true forgetting problem is in the backbone
- Methods that work with frozen embeddings (Adjusted LR) may fail with full training

### The Calibration vs Representation Trade-off
- Formula-based LRs optimize **output layer calibration** but damage **representations**
- The adjusted LR formula fundamentally cannot help for full network training because forgetting is in the backbone, not output calibration

---

## Recommendations

**For practical single-head continual learning:**
1. Use **BCE Task-Only + SGD** as the baseline (59.5%)
2. Consider **LayerNorm** architecture for more stable optimization
3. Avoid Adam — use SGD for better representation preservation

**If you have access to pre-training data:**
1. Pre-train embeddings on representative data, then freeze
2. Use **Adjusted LR** for output layer training (87.4%)

**For regularization approaches:**
1. Skip EWC — it doesn't work here
2. **RWalk** provides modest improvement (39.4%) but biased toward first task

---

## The Fundamental Problem

> *Joint training achieves ~95% because it sees all tasks simultaneously. Sequential training fundamentally cannot match this without either replay (seeing old data) or architectural solutions (separate capacity per task).*

The best single-head method (BCE Task-Only + SGD at 59.5%) is still **36 percentage points below joint training** — highlighting the severity of the continual learning challenge.

