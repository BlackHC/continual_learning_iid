# Split MNIST Growth Experiments - Research Log

This directory explores model growth strategies for continual learning, where instead of fighting catastrophic forgetting, we train separate models for each task and combine them.

---

## 2026-01-11 - Separate Models per Task

**File**: `separate_models_bce_lenet_20260111.py`

**Purpose**: Establish baseline for "model growth" approach to continual learning. Instead of one model learning sequentially (and forgetting), train a fresh model for each task. This gives us 5 independent LeNet models, each expert in 2 classes.

**Hypothesis**: 
- Separate models should achieve near-optimal per-task performance (no forgetting by design)
- The trade-off is 5x the parameters vs a single model
- Ensemble methods (max-pooling across models) should work well for inference without task ID

**Configuration**:
- Model: LeNet (5 copies for separate models approach)
- Tasks: Split MNIST (5 tasks, 2 classes each)
- Loss: BCE (Binary Cross-Entropy)
- Optimizers: SGD and Adam
- Epochs per task: 2
- Seeds: 3

**Methods compared**:
1. **Separate Models (BCE)**: Fresh model per task, BCE on all 10 outputs
2. **Separate Models (BCE-Task)**: Fresh model per task, BCE only on task's 2 outputs
3. **Joint Training (BCE)**: One model trained on all data simultaneously (upper bound)
4. **Continual Learning (BCE)**: One model trained sequentially (comparison baseline)

**Evaluation modes**:
- Single-head: Model predicts from all 10 classes
- Multi-head: Model predicts only from task's 2 classes (task ID known)
- Max-pool ensemble: Take max logit across all 5 models for each class
- Oracle ensemble: Use correct model for each test sample (task ID known)

**Results**:

Per-task accuracy (multi-head, mean ± std over 3 seeds):
| Method | Avg Acc |
|--------|---------|
| Separate BCE + Adam | 99.7 ± 0.1% |
| Separate BCE-Task + Adam | 99.8 ± 0.0% |
| Joint BCE + Adam | 99.6 ± 0.1% |
| Continual BCE + Adam | 52.1 ± 1.5% (catastrophic forgetting!) |

Ensemble evaluation (separate models only):
| Method | Max-Pool Ensemble | Oracle |
|--------|-------------------|--------|
| sep_adam | 63.2% | 99.7% |
| sep_task_adam | 72.1% | 99.6% |

Model capacity:
- Single LeNet: 61,706 parameters
- Separate (5 models): 308,530 parameters (5x)

Plots: `separate_models_bce_lenet_20260111_results.png`

**Observations**:
1. Separate models achieve near-perfect per-task accuracy (99.8%) - no forgetting by design
2. Joint training is equally good (99.6%) with 5x fewer parameters
3. Continual learning suffers severe catastrophic forgetting (52.1%)
4. Without task ID, max-pool ensemble achieves only 63-72% - the models don't generalize well across tasks
5. BCE-Task (only training on task classes) works better for ensemble than full BCE

**Notes**:
- This experiment establishes the "upper bound" for what separate models can achieve
- Interesting to compare parameter efficiency: 5 small models vs 1 larger model
- Future work: Progressive neural networks, parameter sharing between task models

---

## TODO / Future Experiments

- [ ] Compare with progressive neural networks (shared base, task-specific heads)
- [ ] Knowledge distillation from separate models to single model
- [ ] Efficient ensembling strategies
- [ ] Parameter-efficient variants (shared conv layers, separate heads)

