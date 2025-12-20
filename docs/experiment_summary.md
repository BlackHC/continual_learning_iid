# Continual Learning: Experiment Summary and Contrast

This document summarizes and contrasts the experiments conducted in this repository as of December 2025. The research progresses from fundamental 1D theory to corrected algorithms for deep neural networks.

## 1. Fundamental Theory (1D Toy Experiments)
These experiments isolate the mechanics of forgetting in SGD using 1D quadratic or logistic losses.

- **`toy_1d_example.py`**: The foundational demonstration. Shows that SGD with constant learning rate ($\eta$) on a quadratic loss with curvature $a$ weights samples exponentially: $w_t \propto (1-\eta a)^{T-t}$.
- **`toy_1d_reweighted.py`**: Validates that an exponentially decaying learning rate $\eta_t = \eta_0 \gamma^t$ can perfectly counteract SGD's natural forgetting to achieve uniform sample weighting.
- **`toy_1d_continued_training.py`**: Focuses on dataset boundaries. Derives the core formula for balancing two tasks: $\eta_2 = (1 - w^{1/n_2}) / a$, where $w$ is the desired retention of the first task.
- **`toy_1d_multi_dataset_validation.py`**: Extends the boundary logic to $K$ datasets, proving that global decay handles both intra-chunk and inter-chunk balance automatically.
- **`toy_1d_logistic_continued_training.py`**: **Critical Turning Point.** Shows that linear approximations fail for logistic regression because curvature ($p(1-p)$) varies with confidence. Derives an exact solution using the "logistic potential" $f(\theta) = \theta + e^\theta$.

## 2. Curvature & Learning Rate Analysis
Bridging the gap between 1D theory and deep neural networks.

- **`curvature_analysis.py`**: Tracks Hessian-vector products (HVP) and the largest eigenvalue ($\lambda_{max}$) during MNIST training. Confirms that curvature is task-dependent and fluctuates significantly.
- **`curvature_online.py`**: Implements a "free" curvature estimator measuring the difference between expected and actual loss decrease: $a_{eff} = 2 (\eta||\nabla L||^2 - \Delta L) / (\eta^2 ||\nabla L||^2)$.
- **`per_param_curvature.py`**: Estimates diagonal Hessian entries per parameter. Reveals that different layers forget at different rates (high curvature = fast forgetting), suggesting per-layer LR scaling is required for optimal retention.

## 3. Continual Learning on Split MNIST
Applications to the standard benchmark.

- **`mnist_continual_baseline.py`**: Establishes upper and lower bounds: Sequential SGD/Adam (catastrophic forgetting) vs. Joint training (all data at once).
- **`mnist_continual.py`**: Initial attempt to apply the theoretical formula $\eta = (1 - w^{1/n})/a$ using online curvature estimation.
- **`mnist_continual_improved.py`**: **Current State-of-the-Art.** Incorporates "confidence-weighted" curvature corrections for Softmax/CE loss. It realizes that old, confident outputs have lower curvature and thus require less aggressive LR reduction than the raw training curvature suggests.
- **`mnist_continual_ewc_rwalk.py`**: Standard regularized CL baselines (Elastic Weight Consolidation and Riemannian Walk) for comparison with the project's LR-based approach.

## 4. Specialized Fitting & Optimizers
- **`continual_adam.py`**: A custom optimizer that prevents Adam from "forgetting" old task curvature by accumulating second moments ($v$) across tasks rather than letting them decay.
- **`polynomial_sgd_reweighted.py`**: Visualizes non-stationary polynomial fitting, showing how decaying LR allows an SGD model to approximate the uniform "Joint" least-squares solution.

---

## Comparison Matrix

| Category | Experiment | Key Insight | Math Basis |
| :--- | :--- | :--- | :--- |
| **Theory** | Toy 1D | Forgetting is $\approx (1-\eta a)^n$. | Quadratic approximation |
| **Theory** | Logistic Toy | $p(1-p)$ dictates retention; linear formula undershoots. | Logistic Potential |
| **Analysis** | Curvature Online | Curvature can be estimated "for free" during training steps. | 2nd Order Taylor |
| **Analysis** | Per-Param | Retention is non-uniform across network layers. | Diagonal Hessian |
| **Algorithm** | Improved MNIST | Confidence-aware corrections make LR-based CL viable. | Empirical + Heuristic |
| **Optimizer** | Continual Adam | Adam's $v$ state is a natural curvature memory. | Second Moment Accumulation |

---

## Critical Assessment
The project has successfully moved from an elegant 1D theory to a working MNIST implementation. The "Corrected Formula" in `mnist_continual_improved.py` bridges the gap where the initial linear theory was too conservative for deep models. The next frontier is formalizing the analytic bridge for multi-class softmax and integrating per-parameter curvature tracking directly into the `ContinualAdam` state.

