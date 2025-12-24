"""
Continued Training with Multiclass Classification: Adjusting LR at Dataset Boundaries

Scenario:
1. Train on Dataset 1 (all class 0) with constant LR η₁ for T₁ steps
2. Later, continue training on Dataset 2 (all class 1) with constant LR η₂ for T₂ steps
3. Want to choose η₂ to balance D1 and D2 contributions

Key differences from logistic regression:
- Multiple classes K, each with parameter θ_k
- Softmax output: p_k = exp(θ_k) / Σ_j exp(θ_j)
- Gradient for sample from class c: ∂L/∂θ_k = p_k - 1_{k=c}
- Parameters are COUPLED through softmax normalization
- Dynamics are more complex than binary case

The analog of "balanced mean" in multiclass:
- D1 with all class 0 → θ_0 → +∞, others → -∞ (p_0 → 1)
- D2 with all class 1 → θ_1 → +∞, others → -∞ (p_1 → 1)
- Balanced n₀:n₁:...:n_{K-1} → optimal p_k = n_k / Σ_j n_j

For identifiability, we often fix θ_{K-1} = 0 (reference class).
Then θ_k = log(p_k / p_{K-1}) for k < K-1.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple


def softmax(theta: np.ndarray) -> np.ndarray:
    """Softmax function, numerically stable."""
    theta_shifted = theta - np.max(theta)  # For numerical stability
    exp_theta = np.exp(theta_shifted)
    return exp_theta / np.sum(exp_theta)


def train_multiclass(theta_0: np.ndarray, targets: np.ndarray, eta: float, 
                     K: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Train multiclass classifier with constant LR on a single dataset.
    
    Model: p = softmax(theta)
    Loss: cross-entropy = -Σ_k y_k * log(p_k)
    Gradient: ∂L/∂θ_k = p_k - y_k (where y is one-hot)
    Update: θ ← θ - η * (softmax(θ) - y)
    
    Args:
        theta_0: Initial parameters [K]
        targets: Class labels [n_samples] (integers 0 to K-1)
        eta: Learning rate
        K: Number of classes
        
    Returns:
        thetas: Parameter trajectory [n_samples+1, K]
        probs: Probability trajectory [n_samples+1, K]
    """
    thetas = [theta_0.copy()]
    probs = [softmax(theta_0)]
    theta = theta_0.copy()
    
    for y in targets:
        p = softmax(theta)
        # One-hot encoding
        y_onehot = np.zeros(K)
        y_onehot[y] = 1
        
        grad = p - y_onehot
        theta = theta - eta * grad
        thetas.append(theta.copy())
        probs.append(softmax(theta))
    
    return np.array(thetas), np.array(probs)


def compute_target_theta(counts: np.ndarray) -> np.ndarray:
    """
    Compute the optimal theta for a dataset with given class counts.
    
    For MLE of multinomial logistic regression:
        p_k* = n_k / Σ_j n_j
        
    With θ_{K-1} = 0 as reference:
        θ_k = log(p_k / p_{K-1}) = log(n_k / n_{K-1})
    
    If we don't fix a reference (unconstrained), we can use:
        θ_k = log(n_k) + C  (any constant C works due to softmax invariance)
    
    We'll use θ centered (mean 0) for interpretability.
    """
    K = len(counts)
    if np.any(counts <= 0):
        raise ValueError("All counts must be positive")
    
    # Log-proportional to counts, then center
    theta = np.log(counts.astype(float))
    theta = theta - np.mean(theta)  # Center for interpretability
    return theta


def compute_target_probs(counts: np.ndarray) -> np.ndarray:
    """Compute target probabilities from counts."""
    return counts / np.sum(counts)


def f_potential_class_c(theta: np.ndarray, c: int) -> float:
    """
    Compute a potential function for training on class c.
    
    For binary logistic (K=2, training on class 1):
        f(θ) = θ + e^θ
        
    For multiclass, the dynamics are coupled. When training on class c:
        dθ_c/dt = η(1 - p_c)
        dθ_k/dt = -η·p_k  for k ≠ c
        
    Due to softmax coupling, there's no simple closed-form potential.
    We'll track the dynamics numerically instead.
    """
    # No simple closed form for multiclass - return sum of log-softmax for class c
    # This is related to the cross-entropy but not a simple potential
    p = softmax(theta)
    return -np.log(p[c])  # Cross-entropy for class c


def empirical_search_eta(theta_start: np.ndarray, theta_target: np.ndarray,
                        n_steps: int, train_class: int, K: int,
                        eta_range: Tuple[float, float] = (0.001, 1.0),
                        n_search: int = 200) -> Tuple[float, np.ndarray]:
    """
    Empirically search for the eta that brings theta closest to theta_target.
    
    Returns:
        best_eta: The learning rate that minimizes distance to target
        final_theta: The final theta achieved with best_eta
    """
    targets = np.full(n_steps, train_class)
    
    etas = np.linspace(eta_range[0], eta_range[1], n_search)
    distances = []
    final_thetas = []
    
    for eta in etas:
        thetas, _ = train_multiclass(theta_start, targets, eta, K)
        final_theta = thetas[-1]
        # Use probability distance (more meaningful than theta distance)
        p_final = softmax(final_theta)
        p_target = softmax(theta_target)
        dist = np.sum((p_final - p_target) ** 2)
        distances.append(dist)
        final_thetas.append(final_theta)
    
    best_idx = np.argmin(distances)
    return etas[best_idx], final_thetas[best_idx]


def compute_retention(theta_final: np.ndarray, theta_d1: np.ndarray, 
                      theta_d2: np.ndarray, class_d1: int) -> float:
    """
    Compute retention of D1 knowledge based on probability.
    
    Retention = how much probability mass is on the D1 class vs expected.
    """
    p_final = softmax(theta_final)
    p_d1_full = softmax(theta_d1)  # What D1 alone would give
    
    # Retention = p_final[class_d1] relative to p_d1_full[class_d1]
    # If p_final equals p_d1_full, retention = 1
    # If p_final has p[class_d1] = 0, retention = 0
    return p_final[class_d1] / p_d1_full[class_d1] if p_d1_full[class_d1] > 0 else 0


def main():
    # Setup
    K = 3  # Number of classes (can change this)
    eta_1 = 0.5   # LR for Dataset 1
    n_1 = 100     # Steps on D1 (all class 0)
    n_2 = 100     # Steps on D2 (all class 1)
    
    # Datasets: D1 all class 0, D2 all class 1
    D1 = np.zeros(n_1, dtype=int)  # All class 0
    D2 = np.ones(n_2, dtype=int)   # All class 1
    
    # Initial theta (uniform distribution)
    theta_init = np.zeros(K)
    
    # Target for balanced: equal parts D1 and D2
    # If n_1 = n_2, then we want p_0 = p_1 = n/(2n+0) = 0.5 for classes 0,1
    # and p_2 = 0... but wait, we never see class 2!
    # 
    # More realistic: if we have n_1 samples of class 0 and n_2 samples of class 1,
    # the MLE for unseen classes would put 0 probability on them.
    # But in practice with softmax, we never reach exactly 0.
    # 
    # For simplicity, let's say balanced = equal weight on observed classes.
    # With n_1 = n_2, target is p_0 = p_1 = 0.5, p_2 ≈ 0
    
    # Actually, let's be more careful: 
    # If we train on n_0 samples of class 0 and n_1 samples of class 1,
    # the MLE (if we could reach it) has p_0 = n_0/(n_0+n_1), p_1 = n_1/(n_0+n_1), p_2 = 0
    # But softmax can't give p_2 = 0 exactly.
    # 
    # In theta space, this would be θ_0 = θ_1 >> θ_2 (push θ_2 to -∞)
    # For n_0 = n_1, we'd have θ_0 = θ_1 (they're equal), θ_2 → -∞
    
    print("=" * 70)
    print("Continued Training with Multiclass Classification (K={})".format(K))
    print("=" * 70)
    print(f"Dataset 1: {n_1} steps, all class 0 (wants θ_0 >> others)")
    print(f"Dataset 2: {n_2} steps, all class 1 (wants θ_1 >> others)")
    print(f"Balanced (equal D1 and D2): wants θ_0 = θ_1 >> θ_2")
    print()
    
    # Train on D1 first
    thetas_D1, probs_D1 = train_multiclass(theta_init, D1, eta_1, K)
    theta_after_D1 = thetas_D1[-1]
    p_after_D1 = probs_D1[-1]
    
    print(f"After training on D1 with η={eta_1}:")
    print(f"  θ = {theta_after_D1}")
    print(f"  p = softmax(θ) = {p_after_D1}")
    print()
    
    # Method 1: Same LR for both (catastrophic forgetting)
    thetas_same, probs_same = train_multiclass(theta_after_D1, D2, eta_1, K)
    
    # Method 2: Very small LR (preserves D1 but doesn't learn D2)
    eta_2_tiny = 0.01
    thetas_tiny, probs_tiny = train_multiclass(theta_after_D1, D2, eta_2_tiny, K)
    
    # Method 3: Empirically search for balanced LR
    # Target: p_0 = p_1 = 0.5, p_2 ≈ 0
    # In theta space (centered): θ_0 = θ_1 = c, θ_2 = -2c for large c
    # Let's use a practical target that's achievable
    counts_balanced = np.array([n_1, n_2, 0.01])  # Small count for unobserved class
    theta_target_balanced = compute_target_theta(counts_balanced)
    p_target_balanced = compute_target_probs(counts_balanced)
    
    print(f"Target for balanced D1+D2:")
    print(f"  θ_target = {theta_target_balanced}")
    print(f"  p_target = {p_target_balanced}")
    print()
    
    eta_2_empirical, theta_empirical_final = empirical_search_eta(
        theta_after_D1, theta_target_balanced, n_2, train_class=1, K=K
    )
    thetas_empirical, probs_empirical = train_multiclass(
        theta_after_D1, D2, eta_2_empirical, K
    )
    
    # Method 4: Sweep of LRs
    etas_sweep = np.linspace(0.01, eta_1, 50)
    final_probs_sweep = []
    final_thetas_sweep = []
    for eta in etas_sweep:
        thetas, probs = train_multiclass(theta_after_D1, D2, eta, K)
        final_thetas_sweep.append(thetas[-1])
        final_probs_sweep.append(probs[-1])
    final_probs_sweep = np.array(final_probs_sweep)
    final_thetas_sweep = np.array(final_thetas_sweep)
    
    # Results table
    print("Results after continuing on D2:")
    print("-" * 90)
    header = f"{'Method':<30} {'η₂':>8} {'p_0':>8} {'p_1':>8} {'p_2':>8} {'D1 ret':>10}"
    print(header)
    print("-" * 90)
    
    ret_same = p_after_D1[0] / probs_same[-1][0] if probs_same[-1][0] > 0 else float('inf')
    ret_same = min(ret_same, 1.0)  # Cap at 1
    print(f"{'Same LR (forget D1)':<30} {eta_1:>8.4f} {probs_same[-1][0]:>8.4f} {probs_same[-1][1]:>8.4f} {probs_same[-1][2]:>8.4f} {1-probs_same[-1][0]:>10.4f}")
    
    print(f"{'Tiny LR (keep D1)':<30} {eta_2_tiny:>8.4f} {probs_tiny[-1][0]:>8.4f} {probs_tiny[-1][1]:>8.4f} {probs_tiny[-1][2]:>8.4f} {1-probs_tiny[-1][0]:>10.4f}")
    
    print(f"{'Empirical search (balanced)':<30} {eta_2_empirical:>8.4f} {probs_empirical[-1][0]:>8.4f} {probs_empirical[-1][1]:>8.4f} {probs_empirical[-1][2]:>8.4f} {1-probs_empirical[-1][0]:>10.4f}")
    
    print(f"{'Target (ideal)':<30} {'-':>8} {p_target_balanced[0]:>8.4f} {p_target_balanced[1]:>8.4f} {p_target_balanced[2]:>8.4f} {'0.5000':>10}")
    print()
    
    # ==========================================================================
    # Visualization
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    colors_class = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green for classes
    
    # Plot 1: Probability trajectories during D1 training
    ax = axes[0, 0]
    t1 = np.arange(n_1 + 1)
    for k in range(K):
        ax.plot(t1, probs_D1[:, k], color=colors_class[k], linewidth=2, 
                label=f'p_{k}')
    ax.axhline(y=1/K, color='gray', linestyle='--', alpha=0.5, label='Uniform')
    ax.set_xlabel('Step')
    ax.set_ylabel('Probability')
    ax.set_title(f'Training on D1 (all class 0), η={eta_1}')
    ax.legend(loc='best')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Probability trajectories during D2 training (different LRs)
    ax = axes[0, 1]
    t2 = np.arange(n_1, n_1 + n_2 + 1)
    
    # Same LR
    for k in range(K):
        style = '-' if k < 2 else ':'
        ax.plot(t2, probs_same[:, k], color=colors_class[k], linewidth=2, 
                linestyle=style, alpha=0.7)
    
    # Add markers for final points
    ax.scatter([t2[-1]], [probs_same[-1, 0]], color=colors_class[0], s=100, 
               marker='o', label=f'Same LR p_0={probs_same[-1, 0]:.3f}', zorder=5)
    ax.scatter([t2[-1]], [probs_same[-1, 1]], color=colors_class[1], s=100, 
               marker='o', zorder=5)
    
    # Empirical
    for k in range(K):
        style = '--' if k < 2 else ':'
        ax.plot(t2, probs_empirical[:, k], color=colors_class[k], linewidth=2,
                linestyle=style, alpha=0.7)
    ax.scatter([t2[-1]], [probs_empirical[-1, 0]], color=colors_class[0], s=100,
               marker='s', label=f'Balanced p_0={probs_empirical[-1, 0]:.3f}', zorder=5)
    ax.scatter([t2[-1]], [probs_empirical[-1, 1]], color=colors_class[1], s=100,
               marker='s', zorder=5)
    
    ax.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, alpha=0.5, 
               label='Target p=0.5')
    ax.axvline(x=n_1, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Step')
    ax.set_ylabel('Probability')
    ax.set_title(f'Training on D2: Same LR (solid) vs Balanced (dashed)')
    ax.legend(loc='best', fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: LR vs final probabilities
    ax = axes[0, 2]
    for k in range(K):
        ax.plot(etas_sweep, final_probs_sweep[:, k], color=colors_class[k], 
                linewidth=2, label=f'p_{k}')
    ax.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, label='Balanced p=0.5')
    ax.axvline(x=eta_2_empirical, color='purple', linestyle='-', linewidth=2, 
               label=f'Empirical η₂={eta_2_empirical:.4f}')
    ax.set_xlabel('η₂ (LR for D2)')
    ax.set_ylabel('Final probability')
    ax.set_title('Effect of D2 Learning Rate on Final Probabilities')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Theta trajectories
    ax = axes[1, 0]
    # Full trajectory
    t_full = np.arange(n_1 + n_2 + 1)
    
    # Combine D1 and D2 trajectories for same LR
    thetas_full_same = np.vstack([thetas_D1[:-1], thetas_same])
    for k in range(K):
        ax.plot(t_full, thetas_full_same[:, k], color=colors_class[k], 
                linewidth=2, label=f'θ_{k} (same LR)')
    
    # Empirical balanced
    thetas_full_emp = np.vstack([thetas_D1[:-1], thetas_empirical])
    for k in range(K):
        ax.plot(t_full, thetas_full_emp[:, k], color=colors_class[k], 
                linewidth=2, linestyle='--', alpha=0.7)
    
    ax.axvline(x=n_1, color='k', linestyle='--', alpha=0.3, label='D1→D2')
    ax.set_xlabel('Step')
    ax.set_ylabel('θ (log-odds)')
    ax.set_title('Parameter Trajectories: Same LR (solid) vs Balanced (dashed)')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 5: p_0 vs p_1 phase space
    ax = axes[1, 1]
    
    # D1 trajectory
    ax.plot(probs_D1[:, 0], probs_D1[:, 1], 'b-', linewidth=2, alpha=0.5, 
            label='D1 training')
    ax.scatter([probs_D1[0, 0]], [probs_D1[0, 1]], color='green', s=100, 
               marker='o', zorder=5, label='Start')
    ax.scatter([probs_D1[-1, 0]], [probs_D1[-1, 1]], color='blue', s=100, 
               marker='s', zorder=5, label='After D1')
    
    # D2 trajectories
    ax.plot(probs_same[:, 0], probs_same[:, 1], 'r-', linewidth=2, 
            label=f'D2 same LR')
    ax.scatter([probs_same[-1, 0]], [probs_same[-1, 1]], color='red', s=100, 
               marker='^', zorder=5, label='Final (same)')
    
    ax.plot(probs_empirical[:, 0], probs_empirical[:, 1], 'm--', linewidth=2,
            label=f'D2 balanced LR')
    ax.scatter([probs_empirical[-1, 0]], [probs_empirical[-1, 1]], color='purple', 
               s=100, marker='d', zorder=5, label='Final (balanced)')
    
    # Target
    ax.scatter([p_target_balanced[0]], [p_target_balanced[1]], color='orange', 
               s=150, marker='*', zorder=5, label='Target')
    
    # Simplex boundary (p_0 + p_1 <= 1)
    ax.plot([0, 1], [1, 0], 'k--', alpha=0.3, label='p_0 + p_1 = 1')
    ax.fill_between([0, 1], [1, 0], [0, 0], alpha=0.05, color='gray')
    
    ax.set_xlabel('p_0 (class 0 prob)')
    ax.set_ylabel('p_1 (class 1 prob)')
    ax.set_title('Phase Space: p_0 vs p_1')
    ax.legend(loc='upper right', fontsize=7)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Analysis text
    ax = axes[1, 2]
    ax.axis('off')
    
    analysis_text = f"""
    MULTICLASS CONTINUAL LEARNING DYNAMICS
    
    Model: p = softmax(θ), K = {K} classes
    
    Gradient for sample from class c:
        ∂L/∂θ_k = p_k - 1_{{k=c}}
    
    Dynamics when training on class c:
        dθ_c/dt = η(1 - p_c)    [increase]
        dθ_k/dt = -η·p_k        [decrease, k≠c]
    
    ─────────────────────────────────────────
    
    KEY DIFFERENCE FROM BINARY:
    • Parameters are COUPLED through softmax
    • No simple closed-form potential function
    • Must solve numerically or approximate
    
    ─────────────────────────────────────────
    
    RESULTS:
    • After D1: p = {probs_D1[-1]}
    • Same LR:  p = {probs_same[-1]}
    • Balanced: p = {probs_empirical[-1]}
    • Target:   p = {p_target_balanced}
    
    Empirical η₂ for balance: {eta_2_empirical:.4f}
    (vs η₁ = {eta_1})
    """
    
    ax.text(0.02, 0.5, analysis_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('toy/toy_multiclass_continued_training.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Visualization saved to toy/toy_multiclass_continued_training.png")
    
    # ==========================================================================
    # PART 2: Different dataset size ratios
    # ==========================================================================
    print()
    print("=" * 70)
    print("PART 2: Different Dataset Size Ratios")
    print("=" * 70)
    print()
    
    ratios = [
        (3, 1),   # 75% D1, 25% D2
        (2, 1),   # 67% D1, 33% D2
        (1, 1),   # 50% D1, 50% D2
        (1, 2),   # 33% D1, 67% D2
        (1, 3),   # 25% D1, 75% D2
    ]
    
    print(f"{'Ratio (n₀:n₁)':<15} {'p₀*':>8} {'p₁*':>8} {'η₂':>10} {'p₀_final':>10} {'p₁_final':>10}")
    print("-" * 75)
    
    ratio_results = []
    for n0_ratio, n1_ratio in ratios:
        # Target probabilities
        counts = np.array([n0_ratio, n1_ratio, 0.001])  # Small for unobserved
        theta_target = compute_target_theta(counts)
        p_target = compute_target_probs(counts)
        
        # Find eta
        eta_for_ratio, _ = empirical_search_eta(
            theta_after_D1, theta_target, n_2, train_class=1, K=K
        )
        
        # Train
        thetas_ratio, probs_ratio = train_multiclass(theta_after_D1, D2, eta_for_ratio, K)
        
        ratio_results.append({
            'ratio': f"{n0_ratio}:{n1_ratio}",
            'p_target': p_target,
            'eta': eta_for_ratio,
            'probs_final': probs_ratio[-1],
            'probs_trajectory': probs_ratio
        })
        
        print(f"{n0_ratio}:{n1_ratio:<14} {p_target[0]:>8.4f} {p_target[1]:>8.4f} {eta_for_ratio:>10.4f} {probs_ratio[-1, 0]:>10.4f} {probs_ratio[-1, 1]:>10.4f}")
    
    # ==========================================================================
    # Visualization for different ratios
    # ==========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    
    cmap = plt.get_cmap('viridis')
    colors_ratio = [cmap(x) for x in np.linspace(0, 1, len(ratios))]
    
    # Plot 1: p trajectories for different ratios
    ax = axes2[0, 0]
    t2 = np.arange(n_1, n_1 + n_2 + 1)
    
    for i, result in enumerate(ratio_results):
        ax.plot(t2, result['probs_trajectory'][:, 0], color=colors_ratio[i], 
                linewidth=2, linestyle='-', alpha=0.8,
                label=f"{result['ratio']} p₀")
        ax.plot(t2, result['probs_trajectory'][:, 1], color=colors_ratio[i], 
                linewidth=2, linestyle='--', alpha=0.8)
        # Target line
        ax.axhline(y=result['p_target'][0], color=colors_ratio[i], 
                   linestyle=':', alpha=0.3)
    
    ax.axvline(x=n_1, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Step')
    ax.set_ylabel('Probability')
    ax.set_title('Probability Trajectories for Different Target Ratios')
    ax.legend(loc='best', fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Required η vs target ratio
    ax = axes2[0, 1]
    ratios_continuous = np.linspace(0.1, 5, 50)
    etas_for_ratios = []
    
    for r in ratios_continuous:
        counts = np.array([r, 1.0, 0.001])
        theta_target = compute_target_theta(counts)
        eta, _ = empirical_search_eta(theta_after_D1, theta_target, n_2, train_class=1, K=K,
                                       n_search=50)
        etas_for_ratios.append(eta)
    
    ax.plot(ratios_continuous, etas_for_ratios, 'b-', linewidth=2)
    
    # Mark the tested ratios
    for i, result in enumerate(ratio_results):
        n0, n1 = map(int, result['ratio'].split(':'))
        ax.scatter([n0/n1], [result['eta']], color=colors_ratio[i], s=100, 
                   zorder=5, edgecolor='black')
        ax.annotate(result['ratio'], (n0/n1, result['eta']), 
                   fontsize=9, ha='center', va='bottom')
    
    ax.set_xlabel('n₀/n₁ ratio')
    ax.set_ylabel('Required η₂')
    ax.set_title('Required LR vs Dataset Size Ratio')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Phase space for different ratios
    ax = axes2[1, 0]
    
    # D1 trajectory
    ax.plot(probs_D1[:, 0], probs_D1[:, 1], 'gray', linewidth=1, alpha=0.5)
    ax.scatter([probs_D1[-1, 0]], [probs_D1[-1, 1]], color='blue', s=100, 
               marker='s', zorder=5, label='After D1')
    
    for i, result in enumerate(ratio_results):
        ax.plot(result['probs_trajectory'][:, 0], result['probs_trajectory'][:, 1], 
                color=colors_ratio[i], linewidth=2, alpha=0.7)
        ax.scatter([result['probs_final'][0]], [result['probs_final'][1]], 
                   color=colors_ratio[i], s=80, marker='o', zorder=5,
                   label=f"{result['ratio']}")
        ax.scatter([result['p_target'][0]], [result['p_target'][1]], 
                   color=colors_ratio[i], s=80, marker='*', zorder=5, alpha=0.5)
    
    ax.plot([0, 1], [1, 0], 'k--', alpha=0.3)
    ax.set_xlabel('p_0')
    ax.set_ylabel('p_1')
    ax.set_title('Phase Space: Trajectories for Different Ratios')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Analysis text
    ax = axes2[1, 1]
    ax.axis('off')
    
    analysis_text2 = """
    MULTICLASS WITH DIFFERENT RATIOS
    
    For n₀ samples of class 0, n₁ of class 1:
        p₀* = n₀ / (n₀ + n₁)
        p₁* = n₁ / (n₀ + n₁)
    
    ─────────────────────────────────────────
    
    KEY OBSERVATIONS:
    
    1. SAME PHENOMENON: Lower LR preserves
       more of D1 while learning less of D2
    
    2. NO CLOSED FORM: Unlike binary case,
       multiclass has coupled dynamics
       → Must search for η numerically
    
    3. THE SIMPLEX CONSTRAINT: p₀ + p₁ ≤ 1
       means we can't independently control
       each class probability
    
    4. UNOBSERVED CLASSES: Class 2 probability
       is pushed down during both D1 and D2
       training (since we never see it)
    
    ─────────────────────────────────────────
    
    PRACTICAL IMPLICATION:
    The "correct" LR for D2 depends on:
    • θ after D1 training
    • Desired ratio n₀:n₁
    • Number of D2 steps
    
    Must be computed empirically for
    multiclass (no simple formula).
    """
    
    ax.text(0.02, 0.5, analysis_text2, transform=ax.transAxes, fontsize=9,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('toy/toy_multiclass_different_ratios.png', dpi=150, bbox_inches='tight')
    plt.close()
    print()
    print("Visualization saved to toy/toy_multiclass_different_ratios.png")
    
    # ==========================================================================
    # PART 3: More classes (K > 3)
    # ==========================================================================
    print()
    print("=" * 70)
    print("PART 3: Scaling to More Classes (K=5)")
    print("=" * 70)
    print()
    
    K_large = 5
    theta_init_large = np.zeros(K_large)
    
    # Train on different classes sequentially
    n_per_task = 50
    
    # Task sequence: class 0, then class 1, then class 2
    # Each time, find the balanced LR
    
    print("Sequential training on classes 0, 1, 2...")
    print()
    
    # Task 1: Train on class 0
    D_task1 = np.zeros(n_per_task, dtype=int)
    thetas_t1, probs_t1 = train_multiclass(theta_init_large, D_task1, eta_1, K_large)
    theta_after_t1 = thetas_t1[-1]
    print(f"After Task 1 (class 0): p = {softmax(theta_after_t1)}")
    
    # Task 2: Train on class 1, balanced with task 1
    D_task2 = np.ones(n_per_task, dtype=int)
    counts_t2 = np.array([1, 1, 0.001, 0.001, 0.001])  # Equal weight on 0 and 1
    theta_target_t2 = compute_target_theta(counts_t2)
    eta_t2, _ = empirical_search_eta(theta_after_t1, theta_target_t2, n_per_task, 
                                      train_class=1, K=K_large, n_search=100)
    thetas_t2, probs_t2 = train_multiclass(theta_after_t1, D_task2, eta_t2, K_large)
    theta_after_t2 = thetas_t2[-1]
    print(f"After Task 2 (class 1): p = {softmax(theta_after_t2)}")
    print(f"  (used η = {eta_t2:.4f})")
    
    # Task 3: Train on class 2, balanced with tasks 1 and 2
    D_task3 = np.full(n_per_task, 2, dtype=int)
    counts_t3 = np.array([1, 1, 1, 0.001, 0.001])  # Equal weight on 0, 1, 2
    theta_target_t3 = compute_target_theta(counts_t3)
    eta_t3, _ = empirical_search_eta(theta_after_t2, theta_target_t3, n_per_task,
                                      train_class=2, K=K_large, n_search=100)
    thetas_t3, probs_t3 = train_multiclass(theta_after_t2, D_task3, eta_t3, K_large)
    theta_after_t3 = thetas_t3[-1]
    print(f"After Task 3 (class 2): p = {softmax(theta_after_t3)}")
    print(f"  (used η = {eta_t3:.4f})")
    
    # Compare with same LR throughout
    thetas_t2_same, probs_t2_same = train_multiclass(theta_after_t1, D_task2, eta_1, K_large)
    thetas_t3_same, probs_t3_same = train_multiclass(thetas_t2_same[-1], D_task3, eta_1, K_large)
    print()
    print(f"With same LR throughout (η={eta_1}):")
    print(f"  After Task 2: p = {softmax(thetas_t2_same[-1])}")
    print(f"  After Task 3: p = {softmax(thetas_t3_same[-1])}")
    
    # Visualization for K=5
    fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
    
    # Combined trajectory
    ax = axes3[0]
    colors_5 = plt.cm.tab10(np.linspace(0, 1, K_large))
    
    t_all = np.arange(3 * n_per_task + 1)
    
    # Balanced trajectory
    probs_all_balanced = np.vstack([probs_t1[:-1], probs_t2[:-1], probs_t3])
    for k in range(K_large):
        ax.plot(t_all, probs_all_balanced[:, k], color=colors_5[k], 
                linewidth=2, label=f'p_{k}')
    
    # Task boundaries
    for i, t in enumerate([n_per_task, 2*n_per_task]):
        ax.axvline(x=t, color='k', linestyle='--', alpha=0.3)
        ax.text(t, 1.02, f'Task {i+2}', ha='center', fontsize=10)
    
    ax.axhline(y=1/3, color='gray', linestyle=':', alpha=0.5, label='Target (1/3)')
    ax.set_xlabel('Step')
    ax.set_ylabel('Probability')
    ax.set_title(f'Sequential Training K={K_large}: Balanced LRs')
    ax.legend(loc='upper right', fontsize=8, ncol=2)
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    
    # Same LR comparison
    ax = axes3[1]
    probs_all_same = np.vstack([probs_t1[:-1], probs_t2_same[:-1], probs_t3_same])
    for k in range(K_large):
        ax.plot(t_all, probs_all_same[:, k], color=colors_5[k], 
                linewidth=2, label=f'p_{k}')
    
    for i, t in enumerate([n_per_task, 2*n_per_task]):
        ax.axvline(x=t, color='k', linestyle='--', alpha=0.3)
        ax.text(t, 1.02, f'Task {i+2}', ha='center', fontsize=10)
    
    ax.set_xlabel('Step')
    ax.set_ylabel('Probability')
    ax.set_title(f'Sequential Training K={K_large}: Same LR={eta_1}')
    ax.legend(loc='upper right', fontsize=8, ncol=2)
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('toy/toy_multiclass_sequential.png', dpi=150, bbox_inches='tight')
    plt.close()
    print()
    print("Visualization saved to toy/toy_multiclass_sequential.png")
    
    # ==========================================================================
    # Summary
    # ==========================================================================
    print()
    print("=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    print()
    print("1. MULTICLASS HAS SAME FORGETTING PHENOMENON:")
    print(f"   With same LR, later tasks dominate earlier tasks")
    print()
    print("2. COUPLED DYNAMICS (key difference from binary):")
    print("   - Binary: dθ/dt = η(y - σ(θ)), single parameter")
    print("   - Multiclass: dθ_k/dt = η(1_{k=c} - p_k), K coupled parameters")
    print("   - Softmax normalization couples all parameters")
    print()
    print("3. NO SIMPLE CLOSED-FORM SOLUTION:")
    print("   - Binary has f(θ) = θ + e^θ potential")
    print("   - Multiclass has no known closed form")
    print("   - Must use numerical search or approximations")
    print()
    print("4. THE SIMPLEX CONSTRAINT:")
    print("   - Probabilities must sum to 1")
    print("   - Increasing one class decreases others")
    print("   - This is fundamentally different from independent binary problems")
    print()
    print("5. PRACTICAL APPROACH:")
    print("   - Empirically search for balanced LR at each task boundary")
    print("   - Or use approximate formulas from linearization")
    print("   - The principle (lower LR = more retention) still holds!")


def train_multiclass_per_param_lr(theta_0: np.ndarray, targets: np.ndarray,
                                   etas: np.ndarray, K: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Train multiclass classifier with per-parameter learning rates.
    
    Each parameter θ_k has its own learning rate η_k.
    
    For a sample from class c:
        gradient_k = p_k - 1_{k=c}
        Δθ_k = -η_k * gradient_k
    
    This is DIFFERENT from loss weighting:
    - Loss weighting: weight depends on TARGET class (all params get same weight)
    - Per-param LR: weight depends on PARAMETER (each param has own LR)
    
    Key insight: This allows independent control of how fast each class 
    parameter changes, regardless of which class we're training on.
    """
    thetas = [theta_0.copy()]
    probs = [softmax(theta_0)]
    theta = theta_0.copy()
    
    for y in targets:
        p = softmax(theta)
        y_onehot = np.zeros(K)
        y_onehot[y] = 1
        
        grad = p - y_onehot
        # Per-parameter learning rates
        theta = theta - etas * grad
        thetas.append(theta.copy())
        probs.append(softmax(theta))
    
    return np.array(thetas), np.array(probs)


def analyze_per_param_lr_constraints(theta_start: np.ndarray, n_steps: int,
                                      train_class: int, target_probs: np.ndarray) -> dict:
    """
    Analyze what per-parameter LRs would achieve the target probabilities.
    
    The dynamics when training on class c:
        dθ_c/dt = η_c * (1 - p_c)      [increases]
        dθ_k/dt = -η_k * p_k           [decreases for k ≠ c]
    
    Key insight: Even if we set η_0 = 0 (freeze θ_0), the probability p_0 
    will STILL CHANGE because softmax normalizes across all θ values!
    
    p_0 = exp(θ_0) / Σ_j exp(θ_j)
    
    If θ_0 is fixed but θ_1 increases, p_0 decreases.
    
    So "freezing" a parameter doesn't preserve its probability!
    
    Returns analysis of the constraints and degrees of freedom.
    """
    p_start = softmax(theta_start)
    K = len(theta_start)
    
    # For target probabilities, the corresponding θ values are:
    # θ_k = log(p_k) + C (for any constant C, due to softmax invariance)
    # Let's center at 0 for interpretability
    theta_target = np.log(target_probs + 1e-10)
    theta_target = theta_target - np.mean(theta_target)
    
    # The required change in θ
    delta_theta = theta_target - theta_start
    
    return {
        'theta_start': theta_start,
        'theta_target': theta_target,
        'delta_theta': delta_theta,
        'p_start': p_start,
        'p_target': target_probs,
        'K': K,
        'train_class': train_class,
        'n_steps': n_steps
    }


def empirical_search_per_param_lr(theta_start: np.ndarray, target_probs: np.ndarray,
                                   n_steps: int, train_class: int, K: int,
                                   fixed_classes: list = None,
                                   n_search: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Search for per-parameter LRs that achieve target probabilities.
    
    If fixed_classes is provided, those parameters will have η=0 (frozen).
    """
    targets = np.full(n_steps, train_class)
    
    if fixed_classes is None:
        fixed_classes = []
    
    # Search over a grid of learning rates for non-frozen parameters
    free_params = [k for k in range(K) if k not in fixed_classes]
    
    if len(free_params) == 0:
        # All frozen - just return zeros
        return np.zeros(K), theta_start
    
    best_etas = np.zeros(K)
    best_distance = float('inf')
    best_final_probs = None
    
    # Grid search over free parameters
    eta_range = np.linspace(0.001, 0.5, n_search)
    
    if len(free_params) == 1:
        # 1D search
        for eta in eta_range:
            etas = np.zeros(K)
            etas[free_params[0]] = eta
            _, probs = train_multiclass_per_param_lr(theta_start, targets, etas, K)
            dist = np.sum((probs[-1] - target_probs) ** 2)
            if dist < best_distance:
                best_distance = dist
                best_etas = etas.copy()
                best_final_probs = probs[-1]
    
    elif len(free_params) == 2:
        # 2D search
        for eta1 in eta_range[::2]:  # Coarser for speed
            for eta2 in eta_range[::2]:
                etas = np.zeros(K)
                etas[free_params[0]] = eta1
                etas[free_params[1]] = eta2
                _, probs = train_multiclass_per_param_lr(theta_start, targets, etas, K)
                dist = np.sum((probs[-1] - target_probs) ** 2)
                if dist < best_distance:
                    best_distance = dist
                    best_etas = etas.copy()
                    best_final_probs = probs[-1]
    
    else:
        # For K > 3, just do random search
        for _ in range(n_search ** 2):
            etas = np.zeros(K)
            for k in free_params:
                etas[k] = np.random.uniform(0.001, 0.5)
            _, probs = train_multiclass_per_param_lr(theta_start, targets, etas, K)
            dist = np.sum((probs[-1] - target_probs) ** 2)
            if dist < best_distance:
                best_distance = dist
                best_etas = etas.copy()
                best_final_probs = probs[-1]
    
    return best_etas, best_final_probs


def run_per_param_lr_analysis():
    """
    Analyze per-parameter learning rates for continual learning.
    """
    print()
    print("=" * 70)
    print("PART 4: Per-Parameter Learning Rate Analysis")
    print("=" * 70)
    print()
    
    K = 3
    eta_base = 0.5
    n_1 = 100
    n_2 = 100
    
    # Initial training on D1
    theta_init = np.zeros(K)
    D1 = np.zeros(n_1, dtype=int)
    D2 = np.ones(n_2, dtype=int)
    
    # Train on D1 with uniform LR
    thetas_D1, probs_D1 = train_multiclass(theta_init, D1, eta_base, K)
    theta_after_D1 = thetas_D1[-1]
    p_after_D1 = probs_D1[-1]
    
    print("After D1 training (class 0):")
    print(f"  θ = {theta_after_D1}")
    print(f"  p = {p_after_D1}")
    print()
    
    # Target: balanced (p_0 = p_1 = 0.5, p_2 ≈ 0)
    target_probs = np.array([0.5, 0.5, 0.0001])
    target_probs = target_probs / target_probs.sum()  # Normalize
    
    print(f"Target probabilities: {target_probs}")
    print()
    
    # ===== KEY INSIGHT: Freezing θ doesn't preserve p =====
    print("=" * 70)
    print("KEY INSIGHT: Freezing θ_k ≠ Preserving p_k")
    print("=" * 70)
    print()
    print("If we freeze θ_0 (η_0 = 0) while training on class 1:")
    print("  - θ_0 stays constant")
    print("  - But θ_1 increases")
    print("  - Due to softmax: p_0 = exp(θ_0) / Σ exp(θ_j)")
    print("  - So p_0 DECREASES even though θ_0 is frozen!")
    print()
    
    # Demonstrate this
    etas_freeze_0 = np.array([0.0, 0.5, 0.5])
    thetas_freeze_0, probs_freeze_0 = train_multiclass_per_param_lr(
        theta_after_D1, D2, etas_freeze_0, K
    )
    
    print(f"With η = {etas_freeze_0} (freeze θ_0):")
    print(f"  θ_0: {theta_after_D1[0]:.4f} → {thetas_freeze_0[-1, 0]:.4f} (no change)")
    print(f"  p_0: {p_after_D1[0]:.4f} → {probs_freeze_0[-1, 0]:.4f} (DECREASED!)")
    print()
    
    # ===== Compare different strategies =====
    print("=" * 70)
    print("Comparing Per-Param LR Strategies")
    print("=" * 70)
    print()
    
    # Strategy 1: Uniform LR (baseline)
    etas_uniform = np.array([eta_base, eta_base, eta_base])
    thetas_uniform, probs_uniform = train_multiclass_per_param_lr(
        theta_after_D1, D2, etas_uniform, K
    )
    
    # Strategy 2: Freeze class 0 completely
    etas_freeze = np.array([0.0, eta_base, eta_base])
    thetas_freeze, probs_freeze = train_multiclass_per_param_lr(
        theta_after_D1, D2, etas_freeze, K
    )
    
    # Strategy 3: Lower LR for class 0 (partial preservation)
    etas_partial = np.array([0.1, eta_base, eta_base])
    thetas_partial, probs_partial = train_multiclass_per_param_lr(
        theta_after_D1, D2, etas_partial, K
    )
    
    # Strategy 4: Empirical search for optimal per-param LRs
    etas_optimal, probs_optimal = empirical_search_per_param_lr(
        theta_after_D1, target_probs, n_2, train_class=1, K=K, n_search=30
    )
    
    # Strategy 5: Only tune η_1, keep others at 0
    etas_only_1, probs_only_1 = empirical_search_per_param_lr(
        theta_after_D1, target_probs, n_2, train_class=1, K=K,
        fixed_classes=[0, 2], n_search=100
    )
    
    # Strategy 6: Global LR scaling (previous approach)
    counts_balanced = np.array([n_1, n_2, 0.01])
    theta_target_bal = compute_target_theta(counts_balanced)
    eta_global, _ = empirical_search_eta(theta_after_D1, theta_target_bal, n_2, 
                                          train_class=1, K=K, n_search=100)
    etas_global = np.array([eta_global, eta_global, eta_global])
    thetas_global, probs_global = train_multiclass_per_param_lr(
        theta_after_D1, D2, etas_global, K
    )
    
    print(f"{'Strategy':<35} {'η_0':>8} {'η_1':>8} {'η_2':>8} {'p_0':>8} {'p_1':>8} {'Error':>8}")
    print("-" * 90)
    print(f"{'Uniform (same LR)':<35} {etas_uniform[0]:>8.4f} {etas_uniform[1]:>8.4f} {etas_uniform[2]:>8.4f} {probs_uniform[-1, 0]:>8.4f} {probs_uniform[-1, 1]:>8.4f} {np.sum((probs_uniform[-1] - target_probs)**2):>8.4f}")
    print(f"{'Freeze θ_0 (η_0=0)':<35} {etas_freeze[0]:>8.4f} {etas_freeze[1]:>8.4f} {etas_freeze[2]:>8.4f} {probs_freeze[-1, 0]:>8.4f} {probs_freeze[-1, 1]:>8.4f} {np.sum((probs_freeze[-1] - target_probs)**2):>8.4f}")
    print(f"{'Partial (η_0=0.1)':<35} {etas_partial[0]:>8.4f} {etas_partial[1]:>8.4f} {etas_partial[2]:>8.4f} {probs_partial[-1, 0]:>8.4f} {probs_partial[-1, 1]:>8.4f} {np.sum((probs_partial[-1] - target_probs)**2):>8.4f}")
    print(f"{'Only tune η_1 (others=0)':<35} {etas_only_1[0]:>8.4f} {etas_only_1[1]:>8.4f} {etas_only_1[2]:>8.4f} {probs_only_1[0]:>8.4f} {probs_only_1[1]:>8.4f} {np.sum((probs_only_1 - target_probs)**2):>8.4f}")
    print(f"{'Global LR (prev approach)':<35} {etas_global[0]:>8.4f} {etas_global[1]:>8.4f} {etas_global[2]:>8.4f} {probs_global[-1, 0]:>8.4f} {probs_global[-1, 1]:>8.4f} {np.sum((probs_global[-1] - target_probs)**2):>8.4f}")
    print(f"{'Optimal per-param LRs':<35} {etas_optimal[0]:>8.4f} {etas_optimal[1]:>8.4f} {etas_optimal[2]:>8.4f} {probs_optimal[0]:>8.4f} {probs_optimal[1]:>8.4f} {np.sum((probs_optimal - target_probs)**2):>8.4f}")
    print(f"{'Target':<35} {'-':>8} {'-':>8} {'-':>8} {target_probs[0]:>8.4f} {target_probs[1]:>8.4f} {'0.0000':>8}")
    print()
    
    # ===== Analytical insight for per-param LR =====
    print("=" * 70)
    print("Analytical Insight: The Two-Class Subproblem")
    print("=" * 70)
    print()
    print("When training on class 1 with per-param LRs [η_0, η_1, η_2]:")
    print()
    print("  dθ_0/dt = -η_0 * p_0          (θ_0 decreases if η_0 > 0)")
    print("  dθ_1/dt = +η_1 * (1 - p_1)    (θ_1 increases)")
    print("  dθ_2/dt = -η_2 * p_2          (θ_2 decreases if η_2 > 0)")
    print()
    print("For the log-odds θ_1 - θ_0:")
    print("  d(θ_1 - θ_0)/dt = η_1*(1-p_1) + η_0*p_0")
    print()
    print("If we want θ_1 - θ_0 to reach 0 (for p_0 = p_1):")
    print("  Need the cumulative change = θ_start_0 - θ_start_1")
    print()
    
    delta_01 = theta_after_D1[0] - theta_after_D1[1]
    print(f"Current θ_0 - θ_1 = {delta_01:.4f}")
    print(f"Target θ_0 - θ_1 = 0 (for p_0 = p_1)")
    print()
    
    # ===== Can we derive analytical per-param LRs? =====
    print("=" * 70)
    print("Can We Derive Analytical Per-Param LRs?")
    print("=" * 70)
    print()
    
    # For p_0 = p_1 at end, we need θ_0 = θ_1 (modulo constant)
    # The dynamics are still coupled through softmax, but we have more knobs
    
    # Key observation: if we set η_0 = η_2 = 0 (freeze all except class 1),
    # then only θ_1 changes, and we get a simple 1D problem:
    #   dθ_1/dt = η_1 * (1 - p_1)
    # This is exactly the logistic case! We can use f(θ) = θ + e^θ
    
    print("SPECIAL CASE: η_0 = η_2 = 0 (only train θ_1)")
    print()
    print("This reduces to the binary logistic case!")
    print("The dynamics for θ_1 are:")
    print("  dθ_1/dt = η_1 * (1 - p_1)")
    print()
    print("With θ_0, θ_2 fixed, p_1 = exp(θ_1) / (exp(θ_0) + exp(θ_1) + exp(θ_2))")
    print()
    print("Let Z_fixed = exp(θ_0) + exp(θ_2) (constant)")
    print("Then p_1 = 1 / (1 + Z_fixed * exp(-θ_1))")
    print()
    print("This is a shifted sigmoid! The potential function generalizes:")
    print("  f(θ_1) = θ_1 + Z_fixed * exp(-θ_1)")
    print()
    
    # Compute the analytical LR for this case
    Z_fixed = np.exp(theta_after_D1[0]) + np.exp(theta_after_D1[2])
    theta_1_start = theta_after_D1[1]
    
    # For target p_1 = 0.5 with p_2 ≈ 0:
    # p_1 = exp(θ_1) / (exp(θ_0) + exp(θ_1) + exp(θ_2))
    # 0.5 = exp(θ_1) / (Z_fixed + exp(θ_1))
    # 0.5 * Z_fixed + 0.5 * exp(θ_1) = exp(θ_1)
    # 0.5 * Z_fixed = 0.5 * exp(θ_1)
    # θ_1_target = log(Z_fixed)
    
    theta_1_target = np.log(Z_fixed)
    
    # The potential: f(θ) = θ + Z_fixed * exp(-θ)
    # (analogous to f(θ) = θ + exp(θ) in binary case, but shifted)
    # Wait, let me re-derive...
    #
    # For training on class 1 with only θ_1 changing:
    # dθ_1/dt = η * (1 - p_1) where p_1 = σ(θ_1 - log(Z_fixed))
    # Let φ = θ_1 - log(Z_fixed), then p_1 = σ(φ)
    # dφ/dt = η * (1 - σ(φ))
    # This integrates to: φ + exp(φ) = η*t + C
    
    phi_start = theta_1_start - np.log(Z_fixed)
    phi_target = theta_1_target - np.log(Z_fixed)  # = 0 for p_1 = 0.5
    
    f_phi_start = phi_start + np.exp(phi_start)
    f_phi_target = phi_target + np.exp(phi_target)  # = 0 + 1 = 1
    
    eta_1_analytical = (f_phi_target - f_phi_start) / n_2
    
    print(f"Analytical solution (only tune η_1):")
    print(f"  Z_fixed = exp(θ_0) + exp(θ_2) = {Z_fixed:.4f}")
    print(f"  θ_1_start = {theta_1_start:.4f}")
    print(f"  θ_1_target = log(Z_fixed) = {theta_1_target:.4f}")
    print(f"  φ_start = θ_1_start - log(Z_fixed) = {phi_start:.4f}")
    print(f"  f(φ_start) = {f_phi_start:.4f}")
    print(f"  f(φ_target) = {f_phi_target:.4f}")
    print(f"  η_1 = (f(φ_target) - f(φ_start)) / n = {eta_1_analytical:.6f}")
    print()
    
    # Test this analytical solution
    etas_analytical = np.array([0.0, eta_1_analytical, 0.0])
    thetas_analytical, probs_analytical = train_multiclass_per_param_lr(
        theta_after_D1, D2, etas_analytical, K
    )
    
    print(f"Testing analytical η = {etas_analytical}:")
    print(f"  Final p = {probs_analytical[-1]}")
    print(f"  Target p ≈ [0.5, 0.5, ~0]")
    print(f"  Error = {np.sum((probs_analytical[-1] - target_probs)**2):.6f}")
    print()
    
    # ===== Visualization =====
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot 1: Show that freezing θ doesn't preserve p
    ax = axes[0, 0]
    t = np.arange(n_2 + 1)
    ax.plot(t, probs_freeze_0[:, 0], 'b-', linewidth=2, label='p_0 (θ_0 frozen!)')
    ax.plot(t, probs_freeze_0[:, 1], 'r-', linewidth=2, label='p_1')
    ax.axhline(y=p_after_D1[0], color='b', linestyle='--', alpha=0.5, label=f'p_0 start={p_after_D1[0]:.3f}')
    ax.set_xlabel('Step')
    ax.set_ylabel('Probability')
    ax.set_title('Freezing θ_0 Still Changes p_0!\n(Due to softmax normalization)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Compare strategies
    ax = axes[0, 1]
    strategies = ['Uniform', 'Freeze θ_0', 'Partial', 'Global', 'Analytical']
    p0_final = [probs_uniform[-1, 0], probs_freeze[-1, 0], probs_partial[-1, 0], 
                probs_global[-1, 0], probs_analytical[-1, 0]]
    p1_final = [probs_uniform[-1, 1], probs_freeze[-1, 1], probs_partial[-1, 1],
                probs_global[-1, 1], probs_analytical[-1, 1]]
    
    x = np.arange(len(strategies))
    width = 0.35
    ax.bar(x - width/2, p0_final, width, label='p_0', color='blue', alpha=0.7)
    ax.bar(x + width/2, p1_final, width, label='p_1', color='red', alpha=0.7)
    ax.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, label='Target 0.5')
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, rotation=15)
    ax.set_ylabel('Final Probability')
    ax.set_title('Comparing LR Strategies')
    ax.legend()
    ax.set_ylim(0, 1.1)
    
    # Plot 3: Trajectory comparison
    ax = axes[0, 2]
    ax.plot(t, probs_uniform[:, 1], 'r-', linewidth=2, alpha=0.5, label='Uniform')
    ax.plot(t, probs_global[:, 1], 'g-', linewidth=2, label='Global scaled')
    ax.plot(t, probs_analytical[:, 1], 'm--', linewidth=2, label='Analytical (only η_1)')
    ax.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, alpha=0.5)
    ax.set_xlabel('Step')
    ax.set_ylabel('p_1')
    ax.set_title('p_1 Trajectories Under Different Strategies')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: θ trajectories for analytical solution
    ax = axes[1, 0]
    ax.plot(t, thetas_analytical[:, 0], 'b-', linewidth=2, label='θ_0 (frozen)')
    ax.plot(t, thetas_analytical[:, 1], 'r-', linewidth=2, label='θ_1')
    ax.plot(t, thetas_analytical[:, 2], 'g-', linewidth=2, label='θ_2 (frozen)')
    ax.axhline(y=theta_1_target, color='r', linestyle='--', alpha=0.5, label=f'θ_1 target = {theta_1_target:.2f}')
    ax.set_xlabel('Step')
    ax.set_ylabel('θ')
    ax.set_title('θ Trajectories (Analytical Solution)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Phase space p_0 vs p_1
    ax = axes[1, 1]
    ax.plot(probs_uniform[:, 0], probs_uniform[:, 1], 'gray', linewidth=1, alpha=0.5, label='Uniform')
    ax.plot(probs_global[:, 0], probs_global[:, 1], 'g-', linewidth=2, label='Global scaled')
    ax.plot(probs_analytical[:, 0], probs_analytical[:, 1], 'm--', linewidth=2, label='Analytical')
    ax.scatter([p_after_D1[0]], [p_after_D1[1]], color='blue', s=100, marker='o', zorder=5, label='Start')
    ax.scatter([target_probs[0]], [target_probs[1]], color='orange', s=150, marker='*', zorder=5, label='Target')
    ax.plot([0, 1], [1, 0], 'k--', alpha=0.3)
    ax.set_xlabel('p_0')
    ax.set_ylabel('p_1')
    ax.set_title('Phase Space: Different Strategies')
    ax.legend(fontsize=8)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Explanation
    ax = axes[1, 2]
    ax.axis('off')
    
    explanation = f"""
    PER-PARAMETER LEARNING RATES
    
    Key Difference from Loss Weighting:
    • Loss weight: depends on TARGET class
    • Per-param LR: depends on PARAMETER
    
    ─────────────────────────────────────────
    
    CRITICAL INSIGHT: Freezing θ ≠ Preserving p
    
    If η_0 = 0 (θ_0 frozen), but η_1 > 0:
    • θ_0 stays constant
    • θ_1 increases
    • p_0 = exp(θ_0) / Σ exp(θ_j) DECREASES!
    
    ─────────────────────────────────────────
    
    ANALYTICAL SOLUTION (only tune η_1):
    
    With θ_0, θ_2 frozen, the problem becomes:
        dθ_1/dt = η_1 * (1 - p_1)
    
    This is a shifted logistic equation!
    
    Potential: f(φ) = φ + exp(φ)
    where φ = θ_1 - log(Z_fixed)
    
    η_1 = (f(0) - f(φ_start)) / n
        = {eta_1_analytical:.6f}
    
    Result: p_1 = {probs_analytical[-1, 1]:.4f} ≈ 0.5 ✓
    """
    
    ax.text(0.02, 0.5, explanation, transform=ax.transAxes, fontsize=9,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('toy/toy_multiclass_per_param_lr.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Visualization saved to toy/toy_multiclass_per_param_lr.png")
    
    # ===== Summary =====
    print()
    print("=" * 70)
    print("CONCLUSIONS: Per-Parameter LRs")
    print("=" * 70)
    print()
    print("1. PER-PARAM LR ≠ LOSS WEIGHTING:")
    print("   • Loss weighting: all params share the target-dependent weight")
    print("   • Per-param LR: each param has independent control")
    print()
    print("2. FREEZING θ DOESN'T PRESERVE p:")
    print("   • Softmax normalization couples everything")
    print("   • Even frozen params see probability changes")
    print()
    print("3. ANALYTICAL SOLUTION EXISTS (special case):")
    print("   • If we only tune η_1 and freeze others:")
    print("   • Reduces to shifted logistic equation")
    print("   • Can derive exact η_1 using potential f(φ) = φ + exp(φ)")
    print()
    print("4. PRACTICAL IMPLICATION:")
    print("   • Per-param LRs give more flexibility")
    print("   • But don't fundamentally solve the coupling problem")
    print("   • The 'only tune target class' strategy admits analytical solution!")


if __name__ == "__main__":
    main()
    run_per_param_lr_analysis()

