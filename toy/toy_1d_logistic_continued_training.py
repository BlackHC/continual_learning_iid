"""
Continued Training with Logistic Regression: Adjusting LR at Dataset Boundaries

Scenario:
1. Train on Dataset 1 (all y=0) with constant LR η₁ for T₁ steps
2. Later, continue training on Dataset 2 (all y=1) with constant LR η₂ for T₂ steps
3. Want to choose η₂ to balance D1 and D2 contributions

Key difference from linear regression:
- Logistic regression is nonlinear: p = σ(θ) = 1/(1+exp(-θ))
- Gradient: ∂L/∂θ = p - y = σ(θ) - y
- The effective learning rate depends on θ through σ'(θ) = p(1-p)
- This means the retention dynamics are more complex

The analog of "balanced mean" in logistic regression:
- D1 with all 0s → optimal θ → -∞ (p → 0)
- D2 with all 1s → optimal θ → +∞ (p → 1)
- Balanced 50/50 → optimal θ = 0 (p = 0.5)
"""

import numpy as np
import matplotlib.pyplot as plt


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Sigmoid function, numerically stable."""
    return np.where(x >= 0, 
                    1 / (1 + np.exp(-x)), 
                    np.exp(x) / (1 + np.exp(x)))


def train_logistic(theta_0: float, targets: np.ndarray, eta: float) -> np.ndarray:
    """
    Train logistic regression with constant LR on a single dataset.
    
    Model: p = sigmoid(theta)
    Loss: cross-entropy = -y*log(p) - (1-y)*log(1-p)
    Gradient: dL/dθ = p - y = sigmoid(theta) - y
    Update: θ ← θ - η * (sigmoid(θ) - y)
    """
    thetas = [theta_0]
    theta = theta_0
    
    for y in targets:
        p = sigmoid(theta)
        grad = p - y
        theta = theta - eta * grad
        thetas.append(theta)
    
    return np.array(thetas)


def compute_balanced_lr_exact(theta_start: float, theta_target: float, n_steps: int) -> float:
    """
    Compute the exact LR for D2 to reach theta_target from theta_start.
    
    For training on y=1, the gradient update is:
        dθ/dt = η * (1 - σ(θ)) = η / (1 + e^θ)
    
    Integrating: ∫(1 + e^θ)dθ = η*t
    This gives: θ + e^θ = η*t + C
    
    Define f(θ) = θ + e^θ (the "logistic potential" for y=1 training).
    Then: f(θ_final) = f(θ_start) + η * n
    
    Solving for η:
        η = (f(θ_target) - f(θ_start)) / n
          = (θ_target + e^{θ_target} - θ_start - e^{θ_start}) / n
    
    For balanced (θ_target = 0):
        η = (0 + 1 - θ_start - e^{θ_start}) / n
          = (1 - θ_start - e^{θ_start}) / n
    
    Note: This is exact in continuous time; discrete SGD will be slightly different.
    """
    f_start = theta_start + np.exp(theta_start)
    f_target = theta_target + np.exp(theta_target)
    eta = (f_target - f_start) / n_steps
    return eta


def compute_balanced_lr_linear_approx(n_steps: int, curvature: float = 0.25) -> float:
    """
    Linear approximation using constant curvature (for comparison).
    
    This is the formula from the linear regression case, assuming constant a:
        η ≈ (1 - 0.5^{1/n}) / a
    
    With a = 0.25 (max curvature at p=0.5):
        η ≈ 4 * (1 - 0.5^{1/n})
    
    This is inaccurate because it ignores that:
    1. Curvature varies along the trajectory
    2. The dynamics are fundamentally nonlinear
    """
    gamma = 0.5 ** (1 / n_steps)
    eta = (1 - gamma) / curvature
    return eta


def compute_d1_retention_empirical(theta_0: float, theta_final: float, 
                                    d1_target: float, d2_target: float) -> float:
    """
    Compute how much of D1 is "retained" based on final theta.
    
    If θ_final = θ_D1 → retention = 1.0
    If θ_final = θ_D2 → retention = 0.0
    
    For logistic regression with D1=0, D2=1:
    - Fully on D1: θ → -∞
    - Fully on D2: θ → +∞
    - Balanced (50/50 data): θ = 0
    
    We measure retention as: 
        retention = (θ_D2 - θ_final) / (θ_D2 - θ_D1)
    
    But since θ_D1 → -∞ and θ_D2 → +∞, we use probability space:
        p = sigmoid(θ_final)
        If D1=0, D2=1: retention ≈ 1 - p (how close to D1's target of p=0)
    """
    p_final = sigmoid(theta_final)
    # D1 wants p=0, D2 wants p=1
    # retention = fraction that agrees with D1 = 1 - p
    return 1 - p_final


def main():
    # Setup
    eta_1 = 0.5   # LR for Dataset 1 (higher than linear case due to lower curvature)
    n_1 = 100     # Steps on D1
    n_2 = 100     # Steps on D2
    
    # Datasets: D1 all 0s, D2 all 1s
    D1 = np.zeros(n_1)
    D2 = np.ones(n_2)
    
    # "Balanced" in probability space means p = 0.5, i.e., θ = 0
    balanced_theta = 0.0
    balanced_prob = 0.5
    
    print("=" * 70)
    print("Continued Training with Logistic Regression")
    print("=" * 70)
    print(f"Dataset 1: {n_1} steps, all y = 0 (wants θ → -∞, p → 0)")
    print(f"Dataset 2: {n_2} steps, all y = 1 (wants θ → +∞, p → 1)")
    print(f"Balanced (50/50 mix): θ = 0 → p = 0.5")
    print()
    
    # Train on D1 first (starting from θ=0)
    theta_after_D1 = train_logistic(0.0, D1, eta_1)[-1]
    p_after_D1 = sigmoid(theta_after_D1)
    
    print(f"After training on D1 with η={eta_1}:")
    print(f"  θ = {theta_after_D1:.4f}")
    print(f"  p = sigmoid(θ) = {p_after_D1:.6f}")
    print()
    
    # Method 1: Same LR for both (catastrophic forgetting)
    thetas_same = train_logistic(theta_after_D1, D2, eta_1)
    
    # Method 2a: Linear approximation (for comparison - known to be inaccurate)
    eta_2_linear_approx = compute_balanced_lr_linear_approx(n_2)
    thetas_linear_approx = train_logistic(theta_after_D1, D2, eta_2_linear_approx)
    
    # Method 2b: Exact formula from integrating the gradient flow
    eta_2_exact = compute_balanced_lr_exact(theta_after_D1, theta_target=0.0, n_steps=n_2)
    thetas_exact = train_logistic(theta_after_D1, D2, eta_2_exact)
    
    # Method 3: Very small LR (preserves D1 but doesn't learn D2)
    eta_2_tiny = 0.01
    thetas_tiny = train_logistic(theta_after_D1, D2, eta_2_tiny)
    
    # Method 4: Sweep of LRs
    etas_sweep = np.linspace(0.01, eta_1, 30)
    final_thetas = []
    final_probs = []
    for eta in etas_sweep:
        thetas = train_logistic(theta_after_D1, D2, eta)
        final_thetas.append(thetas[-1])
        final_probs.append(sigmoid(thetas[-1]))
    
    # Find empirically the LR that gives p ≈ 0.5
    closest_to_balanced_idx = np.argmin(np.abs(np.array(final_probs) - 0.5))
    eta_2_empirical = etas_sweep[closest_to_balanced_idx]
    
    print("Results after continuing on D2:")
    print("-" * 70)
    print(f"{'Method':<35} {'η₂':>10} {'θ_final':>10} {'p_final':>10} {'D1 retained':>12}")
    print("-" * 70)
    
    retention_same = compute_d1_retention_empirical(theta_after_D1, thetas_same[-1], 0, 1)
    retention_linear = compute_d1_retention_empirical(theta_after_D1, thetas_linear_approx[-1], 0, 1)
    retention_exact = compute_d1_retention_empirical(theta_after_D1, thetas_exact[-1], 0, 1)
    retention_tiny = compute_d1_retention_empirical(theta_after_D1, thetas_tiny[-1], 0, 1)
    
    print(f"{'Same LR (forget D1)':<35} {eta_1:>10.4f} {thetas_same[-1]:>10.2f} {sigmoid(thetas_same[-1]):>10.4f} {retention_same:>12.4f}")
    print(f"{'Linear approx (a=0.25)':<35} {eta_2_linear_approx:>10.4f} {thetas_linear_approx[-1]:>10.2f} {sigmoid(thetas_linear_approx[-1]):>10.4f} {retention_linear:>12.4f}")
    print(f"{'Exact formula':<35} {eta_2_exact:>10.4f} {thetas_exact[-1]:>10.2f} {sigmoid(thetas_exact[-1]):>10.4f} {retention_exact:>12.4f}")
    print(f"{'Tiny LR (keep D1)':<35} {eta_2_tiny:>10.4f} {thetas_tiny[-1]:>10.2f} {sigmoid(thetas_tiny[-1]):>10.4f} {retention_tiny:>12.4f}")
    print(f"{'Empirical sweep best (p≈0.5)':<35} {eta_2_empirical:>10.4f} {final_thetas[closest_to_balanced_idx]:>10.2f} {final_probs[closest_to_balanced_idx]:>10.4f} {'~0.50':>12}")
    print(f"{'Ideal balanced':<35} {'-':>10} {balanced_theta:>10.2f} {balanced_prob:>10.4f} {'0.5000':>12}")
    print()
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot 1: Parameter trajectories (θ)
    ax = axes[0, 0]
    t1 = np.arange(n_1 + 1)
    t2 = np.arange(n_1, n_1 + n_2 + 1)
    
    theta_D1 = train_logistic(0.0, D1, eta_1)
    ax.plot(t1, theta_D1, 'b-', linewidth=2, label='Training on D1')
    ax.plot(t2, thetas_same, 'r-', linewidth=2, label=f'D2 same LR (η={eta_1})')
    ax.plot(t2, thetas_linear_approx, 'g--', linewidth=2, alpha=0.7, label=f'D2 linear approx (η={eta_2_linear_approx:.4f})')
    ax.plot(t2, thetas_exact, 'm-', linewidth=2, label=f'D2 exact formula (η={eta_2_exact:.4f})')
    ax.axhline(y=balanced_theta, color='orange', linestyle='--', linewidth=2, label=f'Balanced θ = 0')
    ax.axvline(x=n_1, color='k', linestyle='--', alpha=0.3)
    ax.text(n_1/2, ax.get_ylim()[0] + 0.5, 'D1 (y=0)', ha='center', fontsize=12, fontweight='bold')
    ax.text(n_1 + n_2/2, ax.get_ylim()[0] + 0.5, 'D2 (y=1)', ha='center', fontsize=12, fontweight='bold')
    ax.set_xlabel('Step')
    ax.set_ylabel('θ (log-odds)')
    ax.set_title('Parameter Trajectories (θ)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Probability trajectories
    ax = axes[0, 1]
    ax.plot(t1, sigmoid(theta_D1), 'b-', linewidth=2, label='Training on D1')
    ax.plot(t2, sigmoid(thetas_same), 'r-', linewidth=2, label=f'D2 same LR')
    ax.plot(t2, sigmoid(thetas_linear_approx), 'g--', linewidth=2, alpha=0.7, label=f'D2 linear approx')
    ax.plot(t2, sigmoid(thetas_exact), 'm-', linewidth=2, label=f'D2 exact formula')
    ax.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, label='p = 0.5 (balanced)')
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    ax.axhline(y=1, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(x=n_1, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Step')
    ax.set_ylabel('p = sigmoid(θ)')
    ax.set_title('Probability Trajectories')
    ax.legend(loc='best', fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: LR vs final probability
    ax = axes[0, 2]
    ax.plot(etas_sweep, final_probs, 'b-', linewidth=2)
    ax.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, label='Balanced p = 0.5')
    ax.axvline(x=eta_2_linear_approx, color='g', linestyle='--', linewidth=2, alpha=0.7, label=f'Linear approx η₂={eta_2_linear_approx:.4f}')
    ax.axvline(x=eta_2_exact, color='m', linestyle='-', linewidth=2, label=f'Exact η₂={eta_2_exact:.4f}')
    ax.scatter([eta_2_linear_approx], [sigmoid(thetas_linear_approx[-1])], color='g', s=100, zorder=5)
    ax.scatter([eta_2_exact], [sigmoid(thetas_exact[-1])], color='m', s=100, zorder=5)
    ax.set_xlabel('η₂ (LR for D2)')
    ax.set_ylabel('Final p')
    ax.set_title('Effect of D2 Learning Rate on Final Probability')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: LR vs final theta
    ax = axes[1, 0]
    ax.plot(etas_sweep, final_thetas, 'b-', linewidth=2)
    ax.axhline(y=0, color='orange', linestyle='--', linewidth=2, label='Balanced θ = 0')
    ax.axvline(x=eta_2_linear_approx, color='g', linestyle='--', linewidth=2, alpha=0.7, label=f'Linear approx η₂={eta_2_linear_approx:.4f}')
    ax.axvline(x=eta_2_exact, color='m', linestyle='-', linewidth=2, label=f'Exact η₂={eta_2_exact:.4f}')
    ax.set_xlabel('η₂ (LR for D2)')
    ax.set_ylabel('Final θ')
    ax.set_title('Effect of D2 Learning Rate on Final θ')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Plot 5: D1 retention vs LR
    ax = axes[1, 1]
    d1_retentions = [compute_d1_retention_empirical(theta_after_D1, t, 0, 1) for t in final_thetas]
    ax.plot(etas_sweep, d1_retentions, 'b-', linewidth=2)
    ax.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, label='50% retention')
    ax.axvline(x=eta_2_linear_approx, color='g', linestyle='--', linewidth=2, alpha=0.7, label=f'Linear approx η₂')
    ax.axvline(x=eta_2_exact, color='m', linestyle='-', linewidth=2, label=f'Exact η₂')
    ax.set_xlabel('η₂ (LR for D2)')
    ax.set_ylabel('D1 retention (1 - p)')
    ax.set_title('How Much of D1 is Retained After D2 Training')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Plot 6: The formula/explanation
    ax = axes[1, 2]
    ax.axis('off')
    formula_text = """
    EXACT FORMULA FOR LOGISTIC REGRESSION
    
    For training on y=1:
        dθ/dt = η · (1 - σ(θ)) = η / (1 + e^θ)
    
    Integrating: ∫(1 + e^θ)dθ = η·t
        → θ + e^θ = η·t + C
    
    Define f(θ) = θ + e^θ. Then:
        f(θ_final) = f(θ_start) + η · n
    
    EXACT FORMULA for θ_target = 0:
        η = (1 - θ_start - e^(θ_start)) / n
    
    ─────────────────────────────────────────
    Example: n = {n}, θ_start = {theta:.2f}
    
        f(θ_start) = {f_start:.3f}
        f(0) = 1
        η_exact = {eta_exact:.4f}
    
    vs Linear approximation (a=0.25):
        η_linear ≈ {eta_linear:.4f}
    
    The exact formula accounts for the
    nonlinear gradient dynamics!
    """.format(
        n=n_2,
        theta=theta_after_D1,
        f_start=theta_after_D1 + np.exp(theta_after_D1),
        eta_exact=eta_2_exact,
        eta_linear=eta_2_linear_approx
    )
    ax.text(0.05, 0.5, formula_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('toy_1d_logistic_continued_training.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Visualization saved to toy_1d_logistic_continued_training.png")
    
    print()
    print("=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    print()
    print("1. SAME PHENOMENON: With same LR, logistic regression also 'forgets' D1")
    print(f"   η₂ = {eta_1} → p = {sigmoid(thetas_same[-1]):.4f} (almost forgot D1!)")
    print()
    print("2. EXACT FORMULA EXISTS for logistic regression!")
    print(f"   η₂ = (f(0) - f(θ_start)) / n where f(θ) = θ + e^θ")
    print(f"   η₂ = (1 - {theta_after_D1:.2f} - e^{{{theta_after_D1:.2f}}}) / {n_2} = {eta_2_exact:.4f}")
    print(f"   → p = {sigmoid(thetas_exact[-1]):.4f} (very close to 0.5!)")
    print()
    print("3. LINEAR APPROXIMATION FAILS:")
    print(f"   Using constant curvature a=0.25: η ≈ {eta_2_linear_approx:.4f}")
    print(f"   → p = {sigmoid(thetas_linear_approx[-1]):.4f} (too low!)")
    print("   The approximation ignores the varying curvature along the path.")
    print()
    print("4. THE DERIVATION:")
    print("   For y=1: dθ/dt = η/(1+e^θ)")
    print("   Integrating: θ + e^θ = η·t + C")
    print("   This gives an EXACT continuous-time solution!")


if __name__ == "__main__":
    main()
