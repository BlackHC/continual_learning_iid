"""
Curvature Analysis During Training

This script tracks how the "effective curvature" of the loss landscape changes
during training. This is important for understanding why the simple 1D formula
η = (1 - w^(1/n)) / a doesn't directly apply to neural networks.

We measure curvature in several ways:
1. Gradient norm: ||∇L|| - cheap proxy, but mixes curvature with distance to optimum
2. Hessian-vector product: v^T H v for random v - measures curvature in random direction
3. Largest eigenvalue (power iteration): λ_max(H) - the "sharpness" of the loss

Key questions:
- How does curvature change during training?
- Does curvature stabilize after initial training? (User's hypothesis)
- How does curvature differ across tasks in continual learning?
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from tqdm import tqdm

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms
except ImportError:
    print("PyTorch and torchvision required. Install with:")
    print("  uv add torch torchvision")
    exit(1)


# ============================================================================
# Model
# ============================================================================

class SimpleMLP(nn.Module):
    """Simple MLP for MNIST classification."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        layers = []
        in_size = 784  # 28x28 flattened
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        
        layers.append(nn.Linear(in_size, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        return self.net(x)


# ============================================================================
# Data utilities
# ============================================================================

def get_mnist(train=True):
    """Load MNIST dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return datasets.MNIST('./data', train=train, download=True, transform=transform)


def split_by_class(dataset, classes):
    """Get subset of dataset containing only specified classes."""
    indices = [i for i, (_, label) in enumerate(dataset) if label in classes]
    return Subset(dataset, indices)


def create_tasks(num_tasks=5):
    """Create Split MNIST tasks."""
    train_data = get_mnist(train=True)
    test_data = get_mnist(train=False)
    
    classes_per_task = 10 // num_tasks
    tasks = []
    
    for t in range(num_tasks):
        task_classes = list(range(t * classes_per_task, (t + 1) * classes_per_task))
        train_subset = split_by_class(train_data, task_classes)
        test_subset = split_by_class(test_data, task_classes)
        tasks.append({
            'classes': task_classes,
            'train': train_subset,
            'test': test_subset,
        })
    
    return tasks


# ============================================================================
# Curvature estimation methods
# ============================================================================

def compute_gradient_norm(model: nn.Module) -> float:
    """Compute the L2 norm of the gradient."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return np.sqrt(total_norm)


def compute_hessian_vector_product_random(
    model: nn.Module,
    loss_fn,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    num_samples: int = 50,
) -> float:
    """
    Estimate curvature via Hessian-vector products with random vectors.
    
    Returns: Average of v^T H v for random unit vectors v
    
    This gives us the expected curvature in a random direction.
    """
    model.eval()
    
    # Get all parameters as a flat vector
    params = [p for p in model.parameters() if p.requires_grad]
    
    curvatures = []
    
    for _ in range(num_samples):
        # Create random direction (unit vector)
        v = [torch.randn_like(p) for p in params]
        v_norm = np.sqrt(sum((vi ** 2).sum().item() for vi in v))
        v = [vi / v_norm for vi in v]
        
        # Compute Hessian-vector product using finite differences
        # H @ v ≈ (∇L(θ + ε*v) - ∇L(θ - ε*v)) / (2ε)
        epsilon = 1e-4
        
        # Save original parameters
        orig_params = [p.data.clone() for p in params]
        
        # Forward pass at θ + ε*v
        for p, vi in zip(params, v):
            p.data.add_(vi, alpha=epsilon)
        
        model.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        grad_plus = [p.grad.clone() for p in params]
        
        # Forward pass at θ - ε*v
        for p, vi, orig in zip(params, v, orig_params):
            p.data.copy_(orig)
            p.data.add_(vi, alpha=-epsilon)
        
        model.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        grad_minus = [p.grad.clone() for p in params]
        
        # Restore original parameters
        for p, orig in zip(params, orig_params):
            p.data.copy_(orig)
        
        # Hv ≈ (grad_plus - grad_minus) / (2ε)
        Hv = [(gp - gm) / (2 * epsilon) for gp, gm in zip(grad_plus, grad_minus)]
        
        # v^T H v = v · Hv
        vHv = sum((vi * hvi).sum().item() for vi, hvi in zip(v, Hv))
        curvatures.append(vHv)
    
    return np.mean(curvatures)


def power_iteration_largest_eigenvalue(
    model: nn.Module,
    loss_fn,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    num_iterations: int = 10,
) -> float:
    """
    Estimate the largest eigenvalue of the Hessian using power iteration.
    
    This gives us the "sharpness" of the loss landscape.
    """
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    
    # Initialize random vector
    v = [torch.randn_like(p) for p in params]
    
    for _ in range(num_iterations):
        # Normalize v
        v_norm = np.sqrt(sum((vi ** 2).sum().item() for vi in v))
        v = [vi / v_norm for vi in v]
        
        # Compute Hv using finite differences
        epsilon = 1e-4
        orig_params = [p.data.clone() for p in params]
        
        # θ + ε*v
        for p, vi in zip(params, v):
            p.data.add_(vi, alpha=epsilon)
        model.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        grad_plus = [p.grad.clone() for p in params]
        
        # θ - ε*v
        for p, vi, orig in zip(params, v, orig_params):
            p.data.copy_(orig)
            p.data.add_(vi, alpha=-epsilon)
        model.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        grad_minus = [p.grad.clone() for p in params]
        
        # Restore
        for p, orig in zip(params, orig_params):
            p.data.copy_(orig)
        
        # Hv ≈ (grad_plus - grad_minus) / (2ε)
        v = [(gp - gm) / (2 * epsilon) for gp, gm in zip(grad_plus, grad_minus)]
    
    # Final eigenvalue estimate: λ = v^T H v / v^T v = ||Hv|| / ||v|| after convergence
    # Since v was normalized before the last Hv computation, λ ≈ ||Hv||
    v_norm = np.sqrt(sum((vi ** 2).sum().item() for vi in v))
    return v_norm


def estimate_effective_curvature(
    model: nn.Module,
    loss_fn,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    lr: float = 0.01,
) -> float:
    """
    Estimate effective curvature 'a' by measuring loss change per gradient step.
    
    For a quadratic loss L(θ) = (a/2)(θ - θ*)², one gradient step gives:
        L_new - L ≈ -η||∇L||² + (η²a/2)||∇L||²,
    using a second-order Taylor expansion around θ.
    
    Let ΔL_decrease = L - L_new (positive value). Then:
        ΔL_decrease ≈ η||∇L||² - (η²a/2)||∇L||²

    Solving for a:
        a_eff ≈ 2(η||∇L||² - ΔL_decrease) / (η²||∇L||²)

    This gives us the effective curvature that determines forgetting rate.
    """
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    
    # Save original parameters
    orig_params = [p.data.clone() for p in params]
    
    # Compute gradient and loss at current point
    model.zero_grad()
    logits = model(x)
    loss_before = loss_fn(logits, y).item()
    loss_fn(logits, y).backward()
    
    # Compute gradient norm
    grad_norm_sq = sum((p.grad.data ** 2).sum().item() for p in params)
    grad_norm = np.sqrt(grad_norm_sq)
    
    # Take a gradient step
    with torch.no_grad():
        for p in params:
            p.data.sub_(p.grad.data, alpha=lr)
    
    # Compute loss after step
    model.zero_grad()
    with torch.no_grad():
        logits = model(x)
        loss_after = loss_fn(logits, y).item()
    
    # Restore original parameters
    for p, orig in zip(params, orig_params):
        p.data.copy_(orig)
    
    # Compute effective curvature
    delta_loss = loss_before - loss_after
    
    if delta_loss > 1e-10 and grad_norm_sq > 1e-10:
        # From: ΔL ≈ η * ||∇L||² * (1 - η*a/2)
        # If ΔL ≈ η * ||∇L||², then a ≈ 0
        # If ΔL < η * ||∇L||², curvature is slowing us down
        # a_eff = 2 * (η * ||∇L||² - ΔL) / (η² * ||∇L||²)
        expected_decrease = lr * grad_norm_sq
        a_eff = 2 * (expected_decrease - delta_loss) / (lr * lr * grad_norm_sq + 1e-10)
        # Clamp to reasonable values
        a_eff = max(0, min(a_eff, 1000))
    else:
        a_eff = 0.0
    
    return a_eff, grad_norm, delta_loss


@dataclass
class CurvatureSnapshot:
    """Snapshot of curvature metrics at a training step."""
    step: int
    epoch: int
    task_idx: int
    loss: float
    accuracy: float
    gradient_norm: float
    avg_curvature: float  # v^T H v averaged over random v
    max_eigenvalue: float  # Largest Hessian eigenvalue (sharpness)
    effective_curvature: float  # Curvature estimated from loss change per step
    delta_loss: float  # Actual loss decrease from one gradient step


# ============================================================================
# Training with curvature tracking
# ============================================================================

def train_with_curvature_tracking(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    lr: float,
    epochs: int,
    task_idx: int = 0,
    measure_every: int = 10,  # Measure curvature every N steps
    curvature_batch_size: int = 256,
) -> list[CurvatureSnapshot]:
    """Train and track curvature metrics."""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    snapshots = []
    global_step = 0
    
    # Get a fixed batch for curvature estimation (for consistency)
    curvature_iter = iter(train_loader)
    curvature_x, curvature_y = next(curvature_iter)
    curvature_x, curvature_y = curvature_x.to(device), curvature_y.to(device)
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0
        
        pbar = tqdm(train_loader, desc=f"Task {task_idx+1} Epoch {epoch+1}/{epochs}")
        for batch_idx, (x, y) in enumerate(pbar):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            
            # Track gradient norm (before step)
            grad_norm = compute_gradient_norm(model)
            
            optimizer.step()
            
            # Accumulate stats
            epoch_loss += loss.item() * x.size(0)
            epoch_correct += (logits.argmax(dim=1) == y).sum().item()
            epoch_total += x.size(0)
            
            # Measure curvature periodically
            if global_step % measure_every == 0:
                with torch.no_grad():
                    pass  # Clear any leftover computation
                
                # Compute curvature metrics on fixed batch
                avg_curv = compute_hessian_vector_product_random(
                    model, criterion, curvature_x, curvature_y, device,
                    num_samples=3
                )
                max_eig = power_iteration_largest_eigenvalue(
                    model, criterion, curvature_x, curvature_y, device,
                    num_iterations=5
                )
                
                # Compute effective curvature from loss change
                eff_curv, _, delta_loss = estimate_effective_curvature(
                    model, criterion, curvature_x, curvature_y, device,
                    lr=lr
                )
                
                snapshot = CurvatureSnapshot(
                    step=global_step,
                    epoch=epoch,
                    task_idx=task_idx,
                    loss=loss.item(),
                    accuracy=epoch_correct / epoch_total,
                    gradient_norm=grad_norm,
                    avg_curvature=avg_curv,
                    max_eigenvalue=max_eig,
                    effective_curvature=eff_curv,
                    delta_loss=delta_loss,
                )
                snapshots.append(snapshot)
                
                pbar.set_postfix({
                    'loss': f'{loss.item():.3f}',
                    'grad': f'{grad_norm:.2f}',
                    'a_eff': f'{eff_curv:.2f}',
                    'λmax': f'{max_eig:.2f}',
                })
            
            global_step += 1
    
    return snapshots


# ============================================================================
# Main experiment
# ============================================================================

def run_single_task_curvature_analysis():
    """Analyze curvature evolution during training on a single task."""
    # Device setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Load MNIST (full dataset, not split)
    print("\nLoading MNIST...")
    train_data = get_mnist(train=True)
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
    
    # Train and track curvature
    print("\nTraining with curvature tracking...")
    model = SimpleMLP().to(device)
    
    snapshots = train_with_curvature_tracking(
        model, train_loader, device,
        lr=0.01,
        epochs=5,
        measure_every=20,  # Measure every 20 steps
    )
    
    # Extract data for plotting
    steps = [s.step for s in snapshots]
    losses = [s.loss for s in snapshots]
    grad_norms = [s.gradient_norm for s in snapshots]
    curvatures = [s.avg_curvature for s in snapshots]
    max_eigs = [s.max_eigenvalue for s in snapshots]
    eff_curvatures = [s.effective_curvature for s in snapshots]
    delta_losses = [s.delta_loss for s in snapshots]
    
    # Visualization - 3x2 grid
    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    
    # Plot 1: Loss over training
    ax = axes[0, 0]
    ax.plot(steps, losses, 'b-', linewidth=1, alpha=0.7)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Gradient norm
    ax = axes[0, 1]
    ax.plot(steps, grad_norms, 'g-', linewidth=1, alpha=0.7)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Gradient Norm ||∇L||')
    ax.set_title('Gradient Norm Over Training')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Maximum eigenvalue (sharpness)
    ax = axes[1, 0]
    ax.plot(steps, max_eigs, 'm-', linewidth=1, alpha=0.7)
    ax.axhline(y=np.mean(max_eigs[-len(max_eigs)//4:]), color='k',
               linestyle='--', label=f'Late avg: {np.mean(max_eigs[-len(max_eigs)//4:]):.2f}')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('λ_max(H) (Sharpness)')
    ax.set_title('Largest Hessian Eigenvalue')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Effective curvature (from loss change)
    ax = axes[1, 1]
    ax.plot(steps, eff_curvatures, 'c-', linewidth=1, alpha=0.7)
    late_eff = np.mean(eff_curvatures[-len(eff_curvatures)//4:])
    ax.axhline(y=late_eff, color='k',
               linestyle='--', label=f'Late avg: {late_eff:.2f}')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Effective Curvature (a_eff)')
    ax.set_title('Effective Curvature from Loss Change')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Average curvature (random direction)
    ax = axes[2, 0]
    ax.plot(steps, curvatures, 'r-', linewidth=1, alpha=0.7)
    ax.axhline(y=np.mean(curvatures[-len(curvatures)//4:]), color='k', 
               linestyle='--', label=f'Late avg: {np.mean(curvatures[-len(curvatures)//4:]):.2f}')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Average Curvature (v^T H v)')
    ax.set_title('Curvature in Random Direction')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Delta loss (actual loss decrease per step)
    ax = axes[2, 1]
    ax.plot(steps, delta_losses, 'orange', linewidth=1, alpha=0.7)
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('ΔL (Loss decrease per step)')
    ax.set_title('Loss Decrease per Gradient Step')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('curvature_analysis_single_task.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: curvature_analysis_single_task.png")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("CURVATURE SUMMARY")
    print("="*60)
    
    # Split into early (first 25%) and late (last 25%) training
    n = len(snapshots)
    early = snapshots[:n//4]
    late = snapshots[-n//4:]
    
    print(f"\nEarly training (steps 0-{early[-1].step}):")
    print(f"  Gradient norm:     {np.mean([s.gradient_norm for s in early]):.4f} ± {np.std([s.gradient_norm for s in early]):.4f}")
    print(f"  Avg curvature:     {np.mean([s.avg_curvature for s in early]):.4f} ± {np.std([s.avg_curvature for s in early]):.4f}")
    print(f"  Max eigenvalue:    {np.mean([s.max_eigenvalue for s in early]):.4f} ± {np.std([s.max_eigenvalue for s in early]):.4f}")
    print(f"  Effective curv:    {np.mean([s.effective_curvature for s in early]):.4f} ± {np.std([s.effective_curvature for s in early]):.4f}")
    
    print(f"\nLate training (steps {late[0].step}-{late[-1].step}):")
    print(f"  Gradient norm:     {np.mean([s.gradient_norm for s in late]):.4f} ± {np.std([s.gradient_norm for s in late]):.4f}")
    print(f"  Avg curvature:     {np.mean([s.avg_curvature for s in late]):.4f} ± {np.std([s.avg_curvature for s in late]):.4f}")
    print(f"  Max eigenvalue:    {np.mean([s.max_eigenvalue for s in late]):.4f} ± {np.std([s.max_eigenvalue for s in late]):.4f}")
    print(f"  Effective curv:    {np.mean([s.effective_curvature for s in late]):.4f} ± {np.std([s.effective_curvature for s in late]):.4f}")
    
    # Check stability (coefficient of variation)
    late_curv_cv = np.std([s.avg_curvature for s in late]) / (np.mean([s.avg_curvature for s in late]) + 1e-8)
    late_eig_cv = np.std([s.max_eigenvalue for s in late]) / (np.mean([s.max_eigenvalue for s in late]) + 1e-8)
    late_eff_cv = np.std([s.effective_curvature for s in late]) / (np.mean([s.effective_curvature for s in late]) + 1e-8)
    
    print(f"\nStability (coefficient of variation, lower = more stable):")
    print(f"  Late curvature CV:   {late_curv_cv:.3f}")
    print(f"  Late λ_max CV:       {late_eig_cv:.3f}")
    print(f"  Late eff_curv CV:    {late_eff_cv:.3f}")
    
    if late_eff_cv < 0.5:
        print("\n✓ Effective curvature appears relatively STABLE in late training")
    else:
        print("\n✗ Effective curvature is still VARYING significantly in late training")
    
    return snapshots


def run_continual_curvature_analysis():
    """Analyze curvature across multiple tasks in continual learning."""
    # Device setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Create tasks
    print("\nCreating Split MNIST tasks...")
    tasks = create_tasks(num_tasks=5)
    
    # Train on tasks sequentially, tracking curvature
    print("\nTraining with curvature tracking across tasks...")
    model = SimpleMLP().to(device)
    
    all_snapshots = []
    cumulative_steps = 0
    
    for task_idx, task in enumerate(tasks):
        print(f"\n--- Task {task_idx + 1}: classes {task['classes']} ---")
        train_loader = DataLoader(task['train'], batch_size=128, shuffle=True)
        
        snapshots = train_with_curvature_tracking(
            model, train_loader, device,
            lr=0.01,
            epochs=3,
            task_idx=task_idx,
            measure_every=20,
        )
        
        # Adjust step numbers to be cumulative
        for s in snapshots:
            s.step += cumulative_steps
        cumulative_steps = snapshots[-1].step + 1
        
        all_snapshots.extend(snapshots)
    
    # Visualization - 3x2 grid
    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    
    # Color by task
    cmap = plt.colormaps['tab10']
    task_colors = [cmap(i) for i in range(5)]
    
    # Plot 1: Loss over training
    ax = axes[0, 0]
    for task_idx in range(5):
        task_snaps = [s for s in all_snapshots if s.task_idx == task_idx]
        steps = [s.step for s in task_snaps]
        losses = [s.loss for s in task_snaps]
        ax.plot(steps, losses, color=task_colors[task_idx], linewidth=1, 
                alpha=0.7, label=f'Task {task_idx+1}')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Across Tasks')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Gradient norm
    ax = axes[0, 1]
    for task_idx in range(5):
        task_snaps = [s for s in all_snapshots if s.task_idx == task_idx]
        steps = [s.step for s in task_snaps]
        grads = [s.gradient_norm for s in task_snaps]
        ax.plot(steps, grads, color=task_colors[task_idx], linewidth=1, 
                alpha=0.7, label=f'Task {task_idx+1}')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Gradient Norm')
    ax.set_title('Gradient Norm Across Tasks')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Max eigenvalue
    ax = axes[1, 0]
    for task_idx in range(5):
        task_snaps = [s for s in all_snapshots if s.task_idx == task_idx]
        steps = [s.step for s in task_snaps]
        eigs = [s.max_eigenvalue for s in task_snaps]
        ax.plot(steps, eigs, color=task_colors[task_idx], linewidth=1,
                alpha=0.7, label=f'Task {task_idx+1}')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('λ_max(H)')
    ax.set_title('Sharpness (Max Eigenvalue) Across Tasks')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Effective curvature
    ax = axes[1, 1]
    for task_idx in range(5):
        task_snaps = [s for s in all_snapshots if s.task_idx == task_idx]
        steps = [s.step for s in task_snaps]
        eff_curvs = [s.effective_curvature for s in task_snaps]
        ax.plot(steps, eff_curvs, color=task_colors[task_idx], linewidth=1,
                alpha=0.7, label=f'Task {task_idx+1}')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Effective Curvature (a_eff)')
    ax.set_title('Effective Curvature Across Tasks')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Average curvature (random direction)
    ax = axes[2, 0]
    for task_idx in range(5):
        task_snaps = [s for s in all_snapshots if s.task_idx == task_idx]
        steps = [s.step for s in task_snaps]
        curvs = [s.avg_curvature for s in task_snaps]
        ax.plot(steps, curvs, color=task_colors[task_idx], linewidth=1,
                alpha=0.7, label=f'Task {task_idx+1}')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Average Curvature')
    ax.set_title('Curvature (v^T H v) Across Tasks')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Delta loss
    ax = axes[2, 1]
    for task_idx in range(5):
        task_snaps = [s for s in all_snapshots if s.task_idx == task_idx]
        steps = [s.step for s in task_snaps]
        delta_losses = [s.delta_loss for s in task_snaps]
        ax.plot(steps, delta_losses, color=task_colors[task_idx], linewidth=1,
                alpha=0.7, label=f'Task {task_idx+1}')
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('ΔL')
    ax.set_title('Loss Decrease per Step Across Tasks')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('curvature_analysis_continual.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: curvature_analysis_continual.png")
    
    # Summary by task
    print("\n" + "="*60)
    print("CURVATURE BY TASK")
    print("="*60)
    
    for task_idx in range(5):
        task_snaps = [s for s in all_snapshots if s.task_idx == task_idx]
        print(f"\nTask {task_idx + 1}:")
        print(f"  Max eigenvalue:    {np.mean([s.max_eigenvalue for s in task_snaps]):.4f} ± {np.std([s.max_eigenvalue for s in task_snaps]):.4f}")
        print(f"  Effective curv:    {np.mean([s.effective_curvature for s in task_snaps]):.4f} ± {np.std([s.effective_curvature for s in task_snaps]):.4f}")
        print(f"  Avg curvature:     {np.mean([s.avg_curvature for s in task_snaps]):.4f} ± {np.std([s.avg_curvature for s in task_snaps]):.4f}")
    
    return all_snapshots


def main():
    """Run both analyses."""
    print("="*70)
    print("CURVATURE ANALYSIS DURING TRAINING")
    print("="*70)
    
    print("\n" + "="*70)
    print("PART 1: Single Task Training")
    print("="*70)
    run_single_task_curvature_analysis()
    
    print("\n" + "="*70)
    print("PART 2: Continual Learning (5 Tasks)")
    print("="*70)
    run_continual_curvature_analysis()
    
    print("\n" + "="*70)
    print("CONCLUSION")
    print("="*70)
    print("""
The key question: Does curvature stabilize after initial training?

If YES: We can estimate 'a' once and use the formula η = (1 - w^(1/n)) / a
If NO:  We need adaptive methods that track curvature over time

Look at the plots to see:
1. Does curvature plateau after initial epochs?
2. Does curvature change when switching tasks?
3. How variable is curvature within each task?
""")


if __name__ == "__main__":
    main()

