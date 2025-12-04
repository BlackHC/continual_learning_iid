"""
Online Curvature Estimation During Training

Instead of using a separate batch to estimate curvature, compute it directly
from the training step we're already taking.

Key idea:
- Before step: loss_before, grad_norm
- After step: loss_after (recompute on same batch)
- a_eff = 2 * (expected_decrease - actual_decrease) / (lr^2 * grad_norm^2)

Comparison:
- Online (training batches) vs Fixed batch estimation
- Which is more stable? Which is more representative?
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from tqdm import tqdm

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
except ImportError:
    print("PyTorch and torchvision required.")
    exit(1)


class SimpleMLP(nn.Module):
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        layers = []
        in_size = 784
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        layers.append(nn.Linear(in_size, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x.view(x.size(0), -1))


def get_mnist(train=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return datasets.MNIST('./data', train=train, download=True, transform=transform)


@dataclass
class OnlineCurvatureSnapshot:
    step: int
    loss: float
    grad_norm: float
    delta_loss: float
    effective_curvature: float


def train_with_online_curvature(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    lr: float,
    epochs: int,
) -> list[OnlineCurvatureSnapshot]:
    """
    Train and compute effective curvature from actual training steps.
    
    For each step:
    1. Forward pass → loss_before, compute gradients
    2. Record grad_norm
    3. Take SGD step
    4. Forward pass again on SAME batch → loss_after
    5. Compute a_eff from the change
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    snapshots = []
    global_step = 0
    
    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            
            # === Step 1: Forward pass, compute loss and gradients ===
            optimizer.zero_grad()
            logits = model(x)
            loss_before = criterion(logits, y)
            loss_before.backward()
            
            # === Step 2: Record gradient norm ===
            grad_norm_sq = sum(
                (p.grad ** 2).sum().item() 
                for p in model.parameters() if p.grad is not None
            )
            grad_norm = np.sqrt(grad_norm_sq)
            
            # === Step 3: Take SGD step ===
            optimizer.step()
            
            # === Step 4: Recompute loss on SAME batch after step ===
            with torch.no_grad():
                logits_after = model(x)
                loss_after = criterion(logits_after, y).item()
            
            loss_before_val = loss_before.item()
            delta_loss = loss_before_val - loss_after
            
            # === Step 5: Compute effective curvature ===
            # Expected decrease (if quadratic): ΔL ≈ η * ||∇L||² * (1 - η*a/2)
            # For small η*a: ΔL ≈ η * ||∇L||²
            # Actual: ΔL = loss_before - loss_after
            # Difference due to curvature: expected - actual = η²*a*||∇L||²/2
            # So: a = 2 * (expected - actual) / (η² * ||∇L||²)
            
            expected_decrease = lr * grad_norm_sq
            
            if grad_norm_sq > 1e-10:
                # a_eff = 2 * (expected - actual) / (lr^2 * ||∇L||^2)
                a_eff = 2 * (expected_decrease - delta_loss) / (lr * lr * grad_norm_sq + 1e-10)
                a_eff = max(0, min(a_eff, 1000))  # Clamp to reasonable range
            else:
                a_eff = 0.0
            
            snapshot = OnlineCurvatureSnapshot(
                step=global_step,
                loss=loss_before_val,
                grad_norm=grad_norm,
                delta_loss=delta_loss,
                effective_curvature=a_eff,
            )
            snapshots.append(snapshot)
            
            pbar.set_postfix({
                'loss': f'{loss_before_val:.3f}',
                'a_eff': f'{a_eff:.1f}',
                'ΔL': f'{delta_loss:.4f}',
            })
            
            global_step += 1
    
    return snapshots


def main():
    # Device setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Load MNIST
    print("\nLoading MNIST...")
    train_data = get_mnist(train=True)
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
    
    # Train with online curvature estimation
    print("\nTraining with ONLINE curvature estimation (every step)...")
    model = SimpleMLP().to(device)
    lr = 0.01
    
    snapshots = train_with_online_curvature(
        model, train_loader, device,
        lr=lr,
        epochs=3,  # Fewer epochs since we measure every step
    )
    
    # Extract data
    steps = [s.step for s in snapshots]
    losses = [s.loss for s in snapshots]
    grad_norms = [s.grad_norm for s in snapshots]
    delta_losses = [s.delta_loss for s in snapshots]
    eff_curvatures = [s.effective_curvature for s in snapshots]
    
    # Smooth the curvature for visualization (running average)
    window = 50
    eff_curv_smooth = np.convolve(eff_curvatures, np.ones(window)/window, mode='valid')
    steps_smooth = steps[window-1:]
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Loss
    ax = axes[0, 0]
    ax.plot(steps, losses, 'b-', alpha=0.3, linewidth=0.5)
    # Add smoothed version
    loss_smooth = np.convolve(losses, np.ones(window)/window, mode='valid')
    ax.plot(steps_smooth, loss_smooth, 'b-', linewidth=2, label='Smoothed')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Effective curvature (raw and smoothed)
    ax = axes[0, 1]
    ax.plot(steps, eff_curvatures, 'c-', alpha=0.2, linewidth=0.5, label='Raw')
    ax.plot(steps_smooth, eff_curv_smooth, 'c-', linewidth=2, label='Smoothed (50-step)')
    
    # Late training average
    late_avg = np.mean(eff_curvatures[-len(eff_curvatures)//4:])
    ax.axhline(y=late_avg, color='k', linestyle='--', label=f'Late avg: {late_avg:.2f}')
    
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Effective Curvature (a_eff)')
    ax.set_title('Online Effective Curvature Estimation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, min(50, np.percentile(eff_curvatures, 99)))
    
    # Plot 3: Delta loss per step
    ax = axes[1, 0]
    ax.plot(steps, delta_losses, 'orange', alpha=0.3, linewidth=0.5)
    dl_smooth = np.convolve(delta_losses, np.ones(window)/window, mode='valid')
    ax.plot(steps_smooth, dl_smooth, 'orange', linewidth=2, label='Smoothed')
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('ΔL (Loss decrease)')
    ax.set_title('Actual Loss Decrease per Step')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Histogram of effective curvature
    ax = axes[1, 1]
    # Separate early vs late
    n = len(eff_curvatures)
    early = eff_curvatures[:n//3]
    late = eff_curvatures[-n//3:]
    
    ax.hist(early, bins=50, alpha=0.5, label=f'Early (mean={np.mean(early):.1f}, std={np.std(early):.1f})', 
            density=True, range=(0, 30))
    ax.hist(late, bins=50, alpha=0.5, label=f'Late (mean={np.mean(late):.1f}, std={np.std(late):.1f})',
            density=True, range=(0, 30))
    ax.set_xlabel('Effective Curvature')
    ax.set_ylabel('Density')
    ax.set_title('Distribution of Online Curvature Estimates')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('curvature_online.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: curvature_online.png")
    
    # Statistics
    print("\n" + "="*60)
    print("ONLINE CURVATURE STATISTICS")
    print("="*60)
    
    n = len(snapshots)
    early = snapshots[:n//3]
    mid = snapshots[n//3:2*n//3]
    late = snapshots[-n//3:]
    
    for name, data in [("Early", early), ("Middle", mid), ("Late", late)]:
        curv = [s.effective_curvature for s in data]
        print(f"\n{name} training (steps {data[0].step}-{data[-1].step}):")
        print(f"  Mean a_eff:  {np.mean(curv):.2f}")
        print(f"  Std a_eff:   {np.std(curv):.2f}")
        print(f"  CV:          {np.std(curv)/(np.mean(curv)+1e-8):.2f}")
        print(f"  Median:      {np.median(curv):.2f}")
    
    # Compare to what we'd use for the formula
    print("\n" + "="*60)
    print("IMPLICATIONS FOR LR FORMULA")
    print("="*60)
    
    late_curv = [s.effective_curvature for s in late]
    a_estimate = np.median(late_curv)  # Use median for robustness
    
    print(f"\nUsing late-training median a_eff = {a_estimate:.2f}")
    print(f"\nFor continued training on new task with n=100 steps, want 50% old data weight:")
    print(f"  γ^n = 0.5 → γ = 0.5^(1/100) = {0.5**(1/100):.4f}")
    print(f"  η = (1 - γ) / a = (1 - {0.5**(1/100):.4f}) / {a_estimate:.2f} = {(1 - 0.5**(1/100)) / a_estimate:.4f}")
    print(f"\nCompare to current LR = {lr}")
    print(f"  Ratio: {lr / ((1 - 0.5**(1/100)) / a_estimate):.1f}x")


if __name__ == "__main__":
    main()

