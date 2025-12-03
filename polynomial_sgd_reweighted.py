"""
Polynomial SGD with Reweighting to Counteract Forgetting

Applies the decaying learning rate technique to the polynomial feature space
model with non-stationary targets. Compares:
1. Standard constant LR (exponential forgetting - biased toward recent data)
2. Decaying LR (counteracts forgetting - more uniform weighting across time)

The key insight from the 1D analysis:
- With constant η: recent samples dominate due to exponential forgetting
- With η_t = η₀ * γ^t: later samples get smaller updates, compensating for forgetting
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Import functions from the original polynomial SGD file
from polynomial_sgd_animation import (
    chebyshev_features,
    target_function_1,
    target_function_2,
    interpolated_target,
    sample_minibatch,
)


def sgd_step_with_lr(
    theta: np.ndarray,
    x_batch: np.ndarray,
    y_batch: np.ndarray,
    degree: int,
    eta: float
) -> np.ndarray:
    """Perform one SGD step with given learning rate."""
    Phi = chebyshev_features(x_batch, degree)
    predictions = Phi @ theta
    residuals = y_batch - predictions
    gradient = -Phi.T @ residuals / len(x_batch)
    return theta - eta * gradient


def collect_all_samples(
    n_steps: int,
    batch_size: int,
    x_range: tuple[float, float],
    noise_std: float = 0.02
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    Collect all samples that would be seen during training.
    Returns all (x, y) pairs and the corresponding alpha values.
    """
    all_x = []
    all_y = []
    alphas = []
    
    for step in range(n_steps):
        alpha = step / (n_steps - 1) if n_steps > 1 else 0
        alphas.append(alpha)
        
        x_batch, y_batch = sample_minibatch(x_range, batch_size, alpha, noise_std)
        all_x.append(x_batch)
        all_y.append(y_batch)
    
    return np.concatenate(all_x), np.concatenate(all_y), alphas


def compute_least_squares_uniform(
    all_x: np.ndarray,
    all_y: np.ndarray,
    degree: int
) -> np.ndarray:
    """
    Compute the optimal least squares solution on all samples with uniform weighting.
    
    This is the "ideal" solution if we had access to all data at once
    and weighted each sample equally.
    """
    Phi = chebyshev_features(all_x, degree)
    # Solve normal equations: (Phi^T Phi) theta = Phi^T y
    theta = np.linalg.lstsq(Phi, all_y, rcond=None)[0]
    return theta


def run_sgd_constant_lr(
    degree: int,
    n_steps: int,
    batch_size: int,
    eta: float,
    x_range: tuple[float, float],
    noise_std: float = 0.02
) -> tuple[list[np.ndarray], list[float]]:
    """Run SGD with constant learning rate (standard approach)."""
    theta = np.zeros(degree + 1)
    thetas = [theta.copy()]
    alphas = []
    
    for step in range(n_steps):
        alpha = step / (n_steps - 1) if n_steps > 1 else 0
        alphas.append(alpha)
        
        x_batch, y_batch = sample_minibatch(x_range, batch_size, alpha, noise_std)
        theta = sgd_step_with_lr(theta, x_batch, y_batch, degree, eta)
        thetas.append(theta.copy())
    
    return thetas, alphas


def run_sgd_decaying_lr(
    degree: int,
    n_steps: int,
    batch_size: int,
    eta_0: float,
    gamma: float,
    x_range: tuple[float, float],
    noise_std: float = 0.02
) -> tuple[list[np.ndarray], list[float], np.ndarray]:
    """
    Run SGD with decaying learning rate: η_t = η_0 * γ^t
    
    This counteracts exponential forgetting by giving later samples
    smaller updates, achieving more uniform weighting across time.
    """
    theta = np.zeros(degree + 1)
    thetas = [theta.copy()]
    alphas = []
    learning_rates = eta_0 * (gamma ** np.arange(n_steps))
    
    for step in range(n_steps):
        alpha = step / (n_steps - 1) if n_steps > 1 else 0
        alphas.append(alpha)
        
        x_batch, y_batch = sample_minibatch(x_range, batch_size, alpha, noise_std)
        theta = sgd_step_with_lr(theta, x_batch, y_batch, degree, learning_rates[step])
        thetas.append(theta.copy())
    
    return thetas, alphas, learning_rates


def find_optimal_gamma(
    degree: int,
    n_steps: int,
    batch_size: int,
    eta_0: float,
    x_range: tuple[float, float],
    noise_std: float = 0.02,
    n_trials: int = 5
) -> float:
    """
    Find optimal γ that balances fit to both target functions.
    
    We want the final model to have similar MSE to both targets,
    indicating uniform weighting across the training trajectory.
    """
    x_test = np.linspace(x_range[0], x_range[1], 100)
    Phi_test = chebyshev_features(x_test, degree)
    y_target1 = target_function_1(x_test)
    y_target2 = target_function_2(x_test)
    
    best_gamma = 1.0
    best_ratio = float('inf')
    
    for gamma in np.linspace(0.95, 0.995, 20):
        ratios = []
        for _ in range(n_trials):
            thetas, _, _ = run_sgd_decaying_lr(
                degree, n_steps, batch_size, eta_0, gamma, x_range, noise_std
            )
            theta_final = thetas[-1]
            y_pred = Phi_test @ theta_final
            
            mse1 = np.mean((y_pred - y_target1)**2)
            mse2 = np.mean((y_pred - y_target2)**2)
            
            # We want MSE ratio close to 1 (balanced fit)
            if mse2 > 0:
                ratio = max(mse1/mse2, mse2/mse1)
                ratios.append(ratio)
        
        if ratios:
            avg_ratio = np.mean(ratios)
            if avg_ratio < best_ratio:
                best_ratio = avg_ratio
                best_gamma = gamma
    
    return best_gamma


def create_comparison_animation(
    thetas_const: list[np.ndarray],
    thetas_decay: list[np.ndarray],
    theta_ls: np.ndarray,
    alphas: list[float],
    degree: int,
    x_range: tuple[float, float],
    gamma: float,
    output_file: str = "polynomial_sgd_reweighted.gif",
    fps: int = 10
):
    """Create side-by-side animation comparing constant vs decaying LR, with LS as reference."""
    
    x_plot = np.linspace(x_range[0], x_range[1], 200)
    Phi_plot = chebyshev_features(x_plot, degree)
    
    y_func1 = target_function_1(x_plot)
    y_func2 = target_function_2(x_plot)
    y_ls = Phi_plot @ theta_ls  # Least squares reference
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left plot: Constant LR
    ax1 = axes[0]
    ax1.set_xlim(x_range[0] - 0.1, x_range[1] + 0.1)
    ax1.set_ylim(-1.5, 1.5)
    ax1.set_xlabel('x', fontsize=11)
    ax1.set_ylabel('y', fontsize=11)
    ax1.set_title('Constant LR (Exponential Forgetting)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    ax1.plot(x_plot, y_func1, 'b--', alpha=0.3, linewidth=1, label='Target 1')
    ax1.plot(x_plot, y_func2, 'r--', alpha=0.3, linewidth=1, label='Target 2')
    ax1.plot(x_plot, y_ls, 'orange', linewidth=2.5, label='Least Sq (uniform)')
    line_pred1, = ax1.plot([], [], 'm-', linewidth=2, label='Model')
    ax1.legend(loc='upper right', fontsize=9)
    
    text1 = ax1.text(0.02, 0.98, '', transform=ax1.transAxes, fontsize=10,
                     verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Right plot: Decaying LR
    ax2 = axes[1]
    ax2.set_xlim(x_range[0] - 0.1, x_range[1] + 0.1)
    ax2.set_ylim(-1.5, 1.5)
    ax2.set_xlabel('x', fontsize=11)
    ax2.set_ylabel('y', fontsize=11)
    ax2.set_title(f'Decaying LR γ={gamma:.3f} (Reweighted)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    ax2.plot(x_plot, y_func1, 'b--', alpha=0.3, linewidth=1, label='Target 1')
    ax2.plot(x_plot, y_func2, 'r--', alpha=0.3, linewidth=1, label='Target 2')
    ax2.plot(x_plot, y_ls, 'orange', linewidth=2.5, label='Least Sq (uniform)')
    line_pred2, = ax2.plot([], [], 'm-', linewidth=2, label='Model')
    ax2.legend(loc='upper right', fontsize=9)
    
    text2 = ax2.text(0.02, 0.98, '', transform=ax2.transAxes, fontsize=10,
                     verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    def init():
        line_pred1.set_data([], [])
        line_pred2.set_data([], [])
        text1.set_text('')
        text2.set_text('')
        return [line_pred1, line_pred2, text1, text2]
    
    def animate(frame):
        # Constant LR
        theta1 = thetas_const[frame]
        y_pred1 = Phi_plot @ theta1
        line_pred1.set_data(x_plot, y_pred1)
        text1.set_text(f'Step: {frame}')
        
        # Decaying LR
        theta2 = thetas_decay[frame]
        y_pred2 = Phi_plot @ theta2
        line_pred2.set_data(x_plot, y_pred2)
        text2.set_text(f'Step: {frame}')
        
        return [line_pred1, line_pred2, text1, text2]
    
    n_frames = len(thetas_const)
    anim = FuncAnimation(fig, animate, init_func=init, frames=n_frames,
                         interval=1000//fps, blit=True)
    
    print(f"Saving animation to {output_file}...")
    writer = PillowWriter(fps=fps)
    anim.save(output_file, writer=writer)
    print("Done!")
    
    plt.close(fig)


def create_summary_figure_with_ls(
    thetas_const: list[np.ndarray],
    thetas_decay: list[np.ndarray],
    theta_ls: np.ndarray,
    alphas: list[float],
    lrs_decay: np.ndarray,
    degree: int,
    x_range: tuple[float, float],
    eta_0: float,
    gamma: float,
    output_file: str = "polynomial_sgd_reweighted_summary.png"
):
    """Create summary figure with LS as reference target in the fit plots."""
    
    x_plot = np.linspace(x_range[0], x_range[1], 200)
    Phi_plot = chebyshev_features(x_plot, degree)
    
    y_func1 = target_function_1(x_plot)
    y_func2 = target_function_2(x_plot)
    y_ls = Phi_plot @ theta_ls  # Least squares as reference
    
    # Final predictions
    y_pred_const = Phi_plot @ thetas_const[-1]
    y_pred_decay = Phi_plot @ thetas_decay[-1]
    
    # Compute MSEs
    mse1_const = np.mean((y_pred_const - y_func1)**2)
    mse2_const = np.mean((y_pred_const - y_func2)**2)
    mse1_decay = np.mean((y_pred_decay - y_func1)**2)
    mse2_decay = np.mean((y_pred_decay - y_func2)**2)
    mse1_ls = np.mean((y_ls - y_func1)**2)
    mse2_ls = np.mean((y_ls - y_func2)**2)
    
    # MSE to LS (how close is each method to the uniform solution)
    mse_to_ls_const = np.mean((y_pred_const - y_ls)**2)
    mse_to_ls_decay = np.mean((y_pred_decay - y_ls)**2)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Top left: Constant LR vs LS reference
    ax = axes[0, 0]
    ax.plot(x_plot, y_func1, 'b--', alpha=0.3, linewidth=1, label='Target 1')
    ax.plot(x_plot, y_func2, 'r--', alpha=0.3, linewidth=1, label='Target 2')
    ax.plot(x_plot, y_ls, 'orange', linewidth=2.5, label='Least Sq (uniform)')
    ax.plot(x_plot, y_pred_const, 'm-', linewidth=2, label='Model')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Constant LR (Forgetting)\nMSE to LS: {mse_to_ls_const:.3f}')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-1.5, 1.5)
    
    # Top right: Decaying LR vs LS reference
    ax = axes[0, 1]
    ax.plot(x_plot, y_func1, 'b--', alpha=0.3, linewidth=1, label='Target 1')
    ax.plot(x_plot, y_func2, 'r--', alpha=0.3, linewidth=1, label='Target 2')
    ax.plot(x_plot, y_ls, 'orange', linewidth=2.5, label='Least Sq (uniform)')
    ax.plot(x_plot, y_pred_decay, 'm-', linewidth=2, label='Model')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Decaying LR γ={gamma:.3f} (Reweighted)\nMSE to LS: {mse_to_ls_decay:.3f}')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-1.5, 1.5)
    
    # Bottom left: MSE bar chart
    ax = axes[1, 0]
    methods = ['Constant LR', 'Decaying LR', 'Least Squares']
    mse1_vals = [mse1_const, mse1_decay, mse1_ls]
    mse2_vals = [mse2_const, mse2_decay, mse2_ls]
    
    x_pos = np.arange(len(methods))
    width = 0.35
    ax.bar(x_pos - width/2, mse1_vals, width, label='MSE to Target 1', color='blue', alpha=0.7)
    ax.bar(x_pos + width/2, mse2_vals, width, label='MSE to Target 2', color='red', alpha=0.7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylabel('MSE')
    ax.set_title('MSE to Original Targets')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Bottom right: MSE ratio comparison
    ax = axes[1, 1]
    ratios = [mse1_const/mse2_const, mse1_decay/mse2_decay, mse1_ls/mse2_ls]
    colors = ['purple', 'green', 'orange']
    bars = ax.bar(methods, ratios, color=colors, alpha=0.7)
    ax.axhline(y=1, color='k', linestyle='--', linewidth=2, alpha=0.7, label='Balanced (1.0)')
    ax.set_ylabel('MSE Ratio (Target1 / Target2)')
    ax.set_title('Balance Between Targets\n(1.0 = perfectly balanced)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticklabels(methods, fontsize=10)
    
    # Add ratio values on bars
    for bar, ratio in zip(bars, ratios):
        height = min(bar.get_height(), ax.get_ylim()[1] * 0.9)
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.3, 
                f'{ratio:.1f}x', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Summary figure saved to {output_file}")


def main():
    # Hyperparameters
    degree = 12
    n_steps = 100
    batch_size = 8
    eta_0 = 0.1
    x_range = (0, 1)
    noise_std = 0.02
    
    print("=" * 70)
    print("Polynomial SGD: Constant LR vs Decaying LR vs Least Squares")
    print("=" * 70)
    print(f"Degree: {degree}, Steps: {n_steps}, Batch size: {batch_size}")
    print(f"Base LR: {eta_0}, Noise: {noise_std}")
    print()
    
    # Set seed for reproducibility
    np.random.seed(42)
    
    # Find optimal gamma
    print("Finding optimal decay rate γ...")
    gamma_opt = find_optimal_gamma(degree, n_steps, batch_size, eta_0, x_range, noise_std)
    print(f"Optimal γ ≈ {gamma_opt:.3f}")
    print()
    
    # Collect all samples first (with fixed seed)
    np.random.seed(123)
    all_x, all_y, alphas = collect_all_samples(n_steps, batch_size, x_range, noise_std)
    
    # Compute least squares solution on all samples (uniform weighting)
    theta_ls = compute_least_squares_uniform(all_x, all_y, degree)
    print(f"Collected {len(all_x)} total samples for least squares baseline")
    print()
    
    # Run SGD methods with same samples
    np.random.seed(123)
    thetas_const, _ = run_sgd_constant_lr(
        degree, n_steps, batch_size, eta_0, x_range, noise_std
    )
    
    np.random.seed(123)  # Same seed for fair comparison
    thetas_decay, _, lrs_decay = run_sgd_decaying_lr(
        degree, n_steps, batch_size, eta_0, gamma_opt, x_range, noise_std
    )
    
    # Compute final MSEs
    x_test = np.linspace(x_range[0], x_range[1], 100)
    Phi_test = chebyshev_features(x_test, degree)
    y_target1 = target_function_1(x_test)
    y_target2 = target_function_2(x_test)
    
    y_pred_const = Phi_test @ thetas_const[-1]
    y_pred_decay = Phi_test @ thetas_decay[-1]
    y_pred_ls = Phi_test @ theta_ls
    
    mse1_const = np.mean((y_pred_const - y_target1)**2)
    mse2_const = np.mean((y_pred_const - y_target2)**2)
    mse1_decay = np.mean((y_pred_decay - y_target1)**2)
    mse2_decay = np.mean((y_pred_decay - y_target2)**2)
    mse1_ls = np.mean((y_pred_ls - y_target1)**2)
    mse2_ls = np.mean((y_pred_ls - y_target2)**2)
    
    print("Final Results:")
    print("-" * 70)
    print(f"{'Method':<30} {'MSE T1':>10} {'MSE T2':>10} {'Ratio':>10}")
    print("-" * 70)
    print(f"{'Constant LR (forgetting)':<30} {mse1_const:>10.4f} {mse2_const:>10.4f} {mse1_const/mse2_const:>10.1f}x")
    print(f"{'Decaying LR (γ=' + f'{gamma_opt:.3f})':<30} {mse1_decay:>10.4f} {mse2_decay:>10.4f} {mse1_decay/mse2_decay:>10.1f}x")
    print(f"{'Least Squares (uniform)':<30} {mse1_ls:>10.4f} {mse2_ls:>10.4f} {mse1_ls/mse2_ls:>10.1f}x")
    print()
    
    # Create visualizations
    create_summary_figure_with_ls(
        thetas_const, thetas_decay, theta_ls, alphas, lrs_decay,
        degree, x_range, eta_0, gamma_opt
    )
    
    create_comparison_animation(
        thetas_const, thetas_decay, theta_ls, alphas,
        degree, x_range, gamma_opt,
        output_file="polynomial_sgd_reweighted.gif",
        fps=10
    )
    
    print()
    print("=" * 70)
    print("KEY INSIGHT")
    print("=" * 70)
    print()
    print("Constant LR: Strong forgetting → biased toward Target 2 (recent)")
    print(f"  MSE ratio = {mse1_const/mse2_const:.1f}x (Target 1 much worse)")
    print()
    print(f"Decaying LR (γ={gamma_opt:.3f}): Counteracts forgetting → more balanced")
    print(f"  MSE ratio = {mse1_decay/mse2_decay:.1f}x")
    print()
    print("Least Squares (uniform): The 'ideal' if we weighted all samples equally")
    print(f"  MSE ratio = {mse1_ls/mse2_ls:.1f}x")
    print()
    print("The decaying LR approximates the uniform weighting of least squares,")
    print("achieving a balanced fit between early and late targets.")


if __name__ == "__main__":
    main()

