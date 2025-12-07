"""
Continued Training: Adjusting LR at Dataset Boundaries

Scenario:
1. Train on Dataset 1 with constant LR η₁ for T₁ steps
2. Later, continue training on Dataset 2 with constant LR η₂ for T₂-T₁ steps
3. Want to choose η₂ to balance D1 and D2 contributions

Key insight: With large batch size, within-chunk gradients are fine (i.i.d.).
We only need to balance BETWEEN chunks via LR scaling at the boundary.

The math:
- After D1: θ_{T₁} ≈ mean(D1) (if converged)
- After D2 with constant η₂: 
    θ_T ≈ γ₂^{n₂} * θ_{T₁} + (1 - γ₂^{n₂}) * mean(D2)
  where γ₂ = 1 - η₂*a, n₂ = steps on D2

- For equal weighting: want γ₂^{n₂} = 0.5 (half D1, half D2)
- So: η₂ = (1 - 0.5^{1/n₂}) / a
"""

import numpy as np
import matplotlib.pyplot as plt


def train_on_dataset(theta_0: float, targets: np.ndarray, a: float, eta: float) -> np.ndarray:
    """Train with constant LR on a single dataset."""
    thetas = [theta_0]
    theta = theta_0
    gamma = 1 - eta * a
    
    for b_t in targets:
        theta = gamma * theta + eta * a * b_t
        thetas.append(theta)
    
    return np.array(thetas)


def compute_balanced_lr(n_steps: int, a: float, target_weight: float = 0.5) -> float:
    """
    Compute the LR for D2 such that D1 retains target_weight fraction of influence.
    
    After n_steps with LR η, the decay is γ^n = (1-ηa)^n
    For D1 to retain fraction w: (1-ηa)^n = w
    So: η = (1 - w^{1/n}) / a
    """
    gamma = target_weight ** (1 / n_steps)
    eta = (1 - gamma) / a
    return eta


def main():
    # Setup
    a = 2.0
    eta_1 = 0.1  # LR for Dataset 1 (standard)
    n_1 = 50     # Steps on D1
    n_2 = 50     # Steps on D2
    
    # Datasets: D1 targets = 0, D2 targets = 10
    D1 = np.zeros(n_1)
    D2 = np.ones(n_2) * 10
    
    uniform_mean = (np.mean(D1) + np.mean(D2)) / 2  # = 5.0
    
    print("=" * 70)
    print("Continued Training: Adjusting LR at Dataset Boundaries")
    print("=" * 70)
    print(f"Dataset 1: {n_1} steps, target = {np.mean(D1)}")
    print(f"Dataset 2: {n_2} steps, target = {np.mean(D2)}")
    print(f"Uniform mean (ideal): {uniform_mean}")
    print()
    
    # Method 1: Same LR for both (catastrophic forgetting)
    theta_after_D1 = train_on_dataset(0.0, D1, a, eta_1)[-1]
    thetas_same = train_on_dataset(theta_after_D1, D2, a, eta_1)
    
    # Method 2: Compute balanced LR for D2
    # We want D1 to have 50% weight → D2's LR should cause 50% decay
    eta_2_balanced = compute_balanced_lr(n_2, a, target_weight=0.5)
    thetas_balanced = train_on_dataset(theta_after_D1, D2, a, eta_2_balanced)
    
    # Method 3: Very small LR (preserves D1 but doesn't learn D2)
    eta_2_tiny = 0.001
    thetas_tiny = train_on_dataset(theta_after_D1, D2, a, eta_2_tiny)
    
    # Method 4: Sweep of LRs
    etas_sweep = np.linspace(0.001, eta_1, 20)
    final_thetas = []
    for eta in etas_sweep:
        thetas = train_on_dataset(theta_after_D1, D2, a, eta)
        final_thetas.append(thetas[-1])
    
    print("Results:")
    print("-" * 70)
    print(f"After D1 (η={eta_1}): θ = {theta_after_D1:.4f}")
    print()
    print(f"{'Continued with':<30} {'η₂':>10} {'θ_final':>10} {'D1 retained':>12}")
    print("-" * 70)
    
    gamma_same = 1 - eta_1 * a
    gamma_balanced = 1 - eta_2_balanced * a
    gamma_tiny = 1 - eta_2_tiny * a
    
    print(f"{'Same LR (forget D1)':<30} {eta_1:>10.4f} {thetas_same[-1]:>10.2f} {gamma_same**n_2:>12.4f}")
    print(f"{'Balanced LR (50/50)':<30} {eta_2_balanced:>10.4f} {thetas_balanced[-1]:>10.2f} {gamma_balanced**n_2:>12.4f}")
    print(f"{'Tiny LR (keep D1, miss D2)':<30} {eta_2_tiny:>10.4f} {thetas_tiny[-1]:>10.2f} {gamma_tiny**n_2:>12.4f}")
    print(f"{'Uniform (ideal)':<30} {'-':>10} {uniform_mean:>10.2f} {'0.5000':>12}")
    print()
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Parameter trajectories
    ax = axes[0, 0]
    t1 = np.arange(n_1 + 1)
    t2 = np.arange(n_1, n_1 + n_2 + 1)
    
    theta_D1 = train_on_dataset(0.0, D1, a, eta_1)
    ax.plot(t1, theta_D1, 'b-', linewidth=2, label='Training on D1')
    ax.plot(t2, thetas_same, 'r-', linewidth=2, label=f'D2 same LR (η={eta_1})')
    ax.plot(t2, thetas_balanced, 'g-', linewidth=2, label=f'D2 balanced LR (η={eta_2_balanced:.4f})')
    ax.axhline(y=uniform_mean, color='orange', linestyle='--', linewidth=2, label=f'Uniform mean ({uniform_mean})')
    ax.axvline(x=n_1, color='k', linestyle='--', alpha=0.3)
    ax.text(n_1/2, -0.5, 'D1', ha='center', fontsize=12, fontweight='bold')
    ax.text(n_1 + n_2/2, -0.5, 'D2', ha='center', fontsize=12, fontweight='bold')
    ax.set_xlabel('Step')
    ax.set_ylabel('θ')
    ax.set_title('Parameter Trajectories')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: LR vs final theta
    ax = axes[0, 1]
    ax.plot(etas_sweep, final_thetas, 'b-', linewidth=2)
    ax.axhline(y=uniform_mean, color='orange', linestyle='--', linewidth=2, label=f'Uniform mean ({uniform_mean})')
    ax.axvline(x=eta_2_balanced, color='g', linestyle='--', linewidth=2, label=f'Balanced η₂={eta_2_balanced:.4f}')
    ax.scatter([eta_2_balanced], [thetas_balanced[-1]], color='g', s=100, zorder=5)
    ax.set_xlabel('η₂ (LR for D2)')
    ax.set_ylabel('Final θ')
    ax.set_title('Effect of D2 Learning Rate on Final θ')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: D1 retention vs LR
    ax = axes[1, 0]
    d1_retentions = [(1 - eta * a) ** n_2 for eta in etas_sweep]
    ax.plot(etas_sweep, d1_retentions, 'b-', linewidth=2)
    ax.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, label='50% retention')
    ax.axvline(x=eta_2_balanced, color='g', linestyle='--', linewidth=2, label=f'Balanced η₂={eta_2_balanced:.4f}')
    ax.scatter([eta_2_balanced], [0.5], color='g', s=100, zorder=5)
    ax.set_xlabel('η₂ (LR for D2)')
    ax.set_ylabel('D1 retention fraction')
    ax.set_title('How Much of D1 is Retained After D2 Training')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: The formula
    ax = axes[1, 1]
    ax.axis('off')
    formula_text = """
    FORMULA FOR BALANCED CONTINUED TRAINING
    
    After training on D1, we have θ ≈ mean(D1).
    
    When continuing on D2 with constant LR η₂:
    
        θ_final ≈ γ^n₂ · mean(D1) + (1 - γ^n₂) · mean(D2)
    
    where γ = 1 - η₂·a and n₂ = steps on D2.
    
    For 50/50 balance (equal weight to D1 and D2):
    
        γ^n₂ = 0.5
        
        η₂ = (1 - 0.5^(1/n₂)) / a
    
    For general weight w on D1:
    
        η₂ = (1 - w^(1/n₂)) / a
    
    ─────────────────────────────────────────
    Example: n₂ = 50 steps, a = 2
    
        η₂ = (1 - 0.5^0.02) / 2 = 0.0069
    
    This gives θ_final ≈ 5.0 (balanced!)
    """
    ax.text(0.1, 0.5, formula_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('toy_1d_continued_training.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Visualization saved to toy_1d_continued_training.png")
    
    print()
    print("=" * 70)
    print("KEY INSIGHT")
    print("=" * 70)
    print()
    print("When continuing training on a new dataset:")
    print()
    print("  1. DON'T use the same LR → catastrophic forgetting")
    print(f"     η₂ = {eta_1} → θ = {thetas_same[-1]:.1f} (forgot D1!)")
    print()
    print("  2. DO reduce the LR to balance old and new data:")
    print(f"     η₂ = (1 - 0.5^(1/n₂)) / a = {eta_2_balanced:.4f}")
    print(f"     → θ = {thetas_balanced[-1]:.1f} ≈ uniform mean ({uniform_mean})")
    print()
    print("  3. The formula: η₂ = (1 - w^(1/n₂)) / a")
    print("     where w = desired weight on old data (0.5 for 50/50)")


if __name__ == "__main__":
    main()

