"""
Decorrelated Batch Normalization with Online Curvature Estimation

Implements DBN which whitens activations using batch covariance matrices,
then measures effective curvature during training.

Key idea:
- Standard BatchNorm: normalize by mean and variance (diagonal)
- DBN: normalize by mean and full covariance (whitening)
- Whitening: y = W @ (x - μ) where W = Σ^(-1/2)

References:
- Huang et al. "Decorrelated Batch Normalization" (CVPR 2018)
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


class DecorrelatedBatchNorm(nn.Module):
    """
    Decorrelated Batch Normalization layer.
    
    Whitens activations using the batch covariance matrix:
    1. Compute batch mean μ
    2. Compute batch covariance Σ
    3. Compute whitening matrix W = Σ^(-1/2)
    4. Transform: y = W @ (x - μ)
    5. Apply learnable affine transform: z = γ * y + β
    
    Supports two whitening methods:
    - 'cholesky': W = L^(-1) where Σ = L @ L^T (faster, O(n³/3))
    - 'zca': W = U @ diag(1/sqrt(λ)) @ U^T (symmetric, preserves coordinates)
    """
    
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True,
                 method: str = 'cholesky'):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.method = method
        
        if self.affine:
            # Learnable scale and shift (applied after whitening)
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
        
        if self.track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features))
            self.register_buffer('running_cov', torch.eye(num_features))
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        else:
            self.register_buffer('running_mean', None)
            self.register_buffer('running_cov', None)
            self.register_buffer('num_batches_tracked', None)
    
    def _compute_whitening_matrix_zca(self, cov: torch.Tensor) -> torch.Tensor:
        """
        Compute whitening matrix using ZCA (eigendecomposition).
        
        ZCA whitening: W = U @ diag(1/sqrt(λ)) @ U^T
        where Σ = U @ diag(λ) @ U^T
        
        Properties: Symmetric, preserves coordinate alignment.
        """
        # Eigendecomposition on CPU (not implemented for MPS)
        device = cov.device
        cov_cpu = cov.cpu()
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_cpu)
        
        # Clamp eigenvalues for numerical stability
        eigenvalues = torch.clamp(eigenvalues, min=self.eps)
        
        # W = U @ diag(1/sqrt(λ)) @ U^T (ZCA whitening)
        inv_sqrt_eigenvalues = 1.0 / torch.sqrt(eigenvalues)
        whitening_matrix = eigenvectors @ torch.diag(inv_sqrt_eigenvalues) @ eigenvectors.T
        
        return whitening_matrix.to(device)
    
    def _compute_whitening_matrix_cholesky(self, cov: torch.Tensor) -> torch.Tensor:
        """
        Compute whitening matrix using Cholesky decomposition.
        
        For Σ = L @ L^T (Cholesky):
        - We want y = L^(-1) @ x such that Cov(y) = L^(-1) Σ L^(-T) = I
        - Since we compute x @ W, we need W = L^(-T) (the transpose!)
        
        Properties: Faster (O(n³/3) vs O(n³)), typically more stable.
        """
        device = cov.device
        cov_cpu = cov.cpu()
        
        try:
            # Cholesky decomposition: Σ = L @ L^T
            L = torch.linalg.cholesky(cov_cpu)
            # We want x @ W such that Cov(xW) = W^T Σ W = I
            # This requires W = L^(-T) (inverse transpose)
            # L^(-T) = (L^T)^(-1), solve L^T @ W = I
            L_inv_T = torch.linalg.solve_triangular(L.T, torch.eye(L.size(0)), upper=True)
            W = L_inv_T
        except RuntimeError:
            # Fall back to ZCA if Cholesky fails (matrix not positive definite)
            return self._compute_whitening_matrix_zca(cov)
        
        return W.to(device)
    
    def _compute_whitening_matrix(self, cov: torch.Tensor) -> torch.Tensor:
        """Compute whitening matrix using the configured method."""
        if self.method == 'cholesky':
            return self._compute_whitening_matrix_cholesky(cov)
        else:
            return self._compute_whitening_matrix_zca(cov)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch_size, num_features)
        """
        if self.training:
            # Compute batch statistics
            batch_mean = x.mean(dim=0)
            
            # Center the data
            x_centered = x - batch_mean
            
            # Compute batch covariance: (1/N) * X^T @ X
            batch_size = x.size(0)
            batch_cov = (x_centered.T @ x_centered) / batch_size
            
            # Add small identity for stability
            batch_cov = batch_cov + self.eps * torch.eye(self.num_features, device=x.device)
            
            # Compute whitening matrix
            whitening_matrix = self._compute_whitening_matrix(batch_cov)
            
            # Apply whitening: y = (x - μ) @ W^T = W @ (x - μ)^T for each sample
            # Since W is symmetric, W @ (x - μ)^T = (x - μ) @ W
            x_whitened = x_centered @ whitening_matrix
            
            # Update running statistics
            if self.track_running_stats:
                with torch.no_grad():
                    self.num_batches_tracked += 1
                    self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
                    self.running_cov = (1 - self.momentum) * self.running_cov + self.momentum * batch_cov
        else:
            # Use running statistics
            if self.track_running_stats:
                x_centered = x - self.running_mean
                whitening_matrix = self._compute_whitening_matrix(self.running_cov)
                x_whitened = x_centered @ whitening_matrix
            else:
                # No running stats - just return centered (shouldn't normally happen)
                print("No running stats - just returning centered data")
                x_whitened = x - x.mean(dim=0)
        
        # Apply affine transform
        if self.affine:
            x_whitened = x_whitened * self.weight + self.bias
        
        return x_whitened


class DBNGrouped(nn.Module):
    """
    Decorrelated Batch Norm with grouping for efficiency.
    
    For high-dimensional layers, computing full covariance is expensive.
    This version splits features into groups and whitens each group independently.
    """
    
    def __init__(self, num_features: int, num_groups: int = 16, eps: float = 1e-5,
                 momentum: float = 0.1, affine: bool = True, method: str = 'cholesky'):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.group_size = num_features // num_groups
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.method = method
        
        # Handle case where num_features doesn't divide evenly
        assert num_features % num_groups == 0, \
            f"num_features ({num_features}) must be divisible by num_groups ({num_groups})"
        
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        
        # Running stats per group
        self.register_buffer('running_mean', torch.zeros(num_features))
        # Store running covariance as separate matrices for each group
        self.register_buffer('running_cov', 
                            torch.eye(self.group_size).unsqueeze(0).repeat(num_groups, 1, 1))
    
    def _compute_whitening_matrix(self, cov: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Compute whitening matrix for a single group."""
        cov_cpu = cov.cpu()
        
        if self.method == 'cholesky':
            try:
                L = torch.linalg.cholesky(cov_cpu)
                # W = L^(-T) for x @ W to be whitened
                W = torch.linalg.solve_triangular(L.T, torch.eye(L.size(0)), upper=True)
                return W.to(device)
            except RuntimeError:
                pass  # Fall through to ZCA
        
        # ZCA fallback
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_cpu)
        eigenvalues = torch.clamp(eigenvalues, min=self.eps)
        inv_sqrt_eig = 1.0 / torch.sqrt(eigenvalues)
        W = eigenvectors @ torch.diag(inv_sqrt_eig) @ eigenvectors.T
        return W.to(device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        
        # Reshape to (batch_size, num_groups, group_size)
        x_grouped = x.view(batch_size, self.num_groups, self.group_size)
        
        if self.training:
            # Compute mean per group
            group_mean = x_grouped.mean(dim=0)  # (num_groups, group_size)
            x_centered = x_grouped - group_mean.unsqueeze(0)
            
            # Compute covariance per group
            x_centered_t = x_centered.transpose(0, 1)  # (num_groups, batch_size, group_size)
            group_cov = torch.bmm(
                x_centered_t.transpose(1, 2),  # (num_groups, group_size, batch_size)
                x_centered_t  # (num_groups, batch_size, group_size)
            ) / batch_size
            
            # Add regularization
            eye = torch.eye(self.group_size, device=x.device).unsqueeze(0)
            group_cov = group_cov + self.eps * eye
            
            # Compute whitening matrices for each group
            x_whitened_groups = []
            for g in range(self.num_groups):
                W = self._compute_whitening_matrix(group_cov[g], x.device)
                x_g = x_centered[:, g, :]  # (batch_size, group_size)
                x_whitened_groups.append(x_g @ W)
            
            x_whitened = torch.stack(x_whitened_groups, dim=1)  # (batch, groups, group_size)
            
            # Update running stats
            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + \
                                   self.momentum * group_mean.view(-1)
                self.running_cov = (1 - self.momentum) * self.running_cov + \
                                  self.momentum * group_cov
        else:
            # Use running statistics
            running_mean_grouped = self.running_mean.view(self.num_groups, self.group_size)
            x_centered = x_grouped - running_mean_grouped.unsqueeze(0)
            
            x_whitened_groups = []
            for g in range(self.num_groups):
                W = self._compute_whitening_matrix(self.running_cov[g], x.device)
                x_g = x_centered[:, g, :]
                x_whitened_groups.append(x_g @ W)
            
            x_whitened = torch.stack(x_whitened_groups, dim=1)
        
        # Reshape back
        x_whitened = x_whitened.view(batch_size, self.num_features)
        
        if self.affine:
            x_whitened = x_whitened * self.weight + self.bias
        
        return x_whitened


class MLPWithDBN(nn.Module):
    """MLP with Decorrelated Batch Normalization."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10, 
                 use_grouped: bool = True, num_groups: int = 8,
                 method: str = 'cholesky'):
        super().__init__()
        
        layers = []
        in_size = 784
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            # Add DBN before nonlinearity
            if use_grouped:
                layers.append(DBNGrouped(h, num_groups=min(num_groups, h), method=method))
            else:
                layers.append(DecorrelatedBatchNorm(h, method=method))
            layers.append(nn.ReLU())
            in_size = h
        
        layers.append(nn.Linear(in_size, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x.view(x.size(0), -1))


class MLPWithBatchNorm(nn.Module):
    """Standard MLP with regular BatchNorm for comparison."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        
        layers = []
        in_size = 784
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            in_size = h
        
        layers.append(nn.Linear(in_size, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x.view(x.size(0), -1))


class SimpleMLP(nn.Module):
    """Simple MLP without any normalization for comparison."""
    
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
    model_name: str = "Model",
    use_running_stats_for_curvature: bool = False,
    running_stats_warmup_steps: int = 100,
) -> tuple[list[OnlineCurvatureSnapshot], list[float]]:
    """
    Train and compute effective curvature from actual training steps.
    
    Args:
        use_running_stats_for_curvature: If True, use eval mode (running stats) for 
            curvature measurement after warmup. This gives consistent normalization 
            before/after the step. If False, use train mode (batch stats) - the 
            curvature will be approximate for BN/DBN due to changing batch stats.
        running_stats_warmup_steps: Number of steps to skip running stats mode
            (to allow running statistics to converge).
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    snapshots = []
    global_step = 0
    epoch_losses = []
    
    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"{model_name} Epoch {epoch+1}/{epochs}")
        epoch_loss_sum = 0
        epoch_count = 0
        
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            
            # Decide whether to use running stats (after warmup)
            use_running = use_running_stats_for_curvature and global_step >= running_stats_warmup_steps
            
            # Forward pass in train mode (updates running statistics)
            model.train()
            optimizer.zero_grad()
            logits_train = model(x)
            loss_train = criterion(logits_train, y)
            loss_train.backward()
            
            # Record gradient norm (from training-mode forward pass)
            grad_norm_sq = sum(
                (p.grad ** 2).sum().item() 
                for p in model.parameters() if p.grad is not None
            )
            grad_norm = np.sqrt(grad_norm_sq)
            
            if use_running:
                # For curvature measurement, use eval mode (running stats)
                # This gives consistent normalization before and after the step
                model.eval()
                with torch.no_grad():
                    logits_before = model(x)
                    loss_before_val = criterion(logits_before, y).item()
            else:
                # Use train-mode loss (batch stats may differ before/after step)
                loss_before_val = loss_train.item()
            
            # Take SGD step (using gradients from train-mode forward pass)
            optimizer.step()
            
            # Recompute loss on SAME batch after step
            if use_running:
                # Keep in eval mode for consistent comparison
                pass  # already in eval mode
            else:
                model.train()  # Use batch stats for second pass too
            
            with torch.no_grad():
                logits_after = model(x)
                loss_after = criterion(logits_after, y).item()
            
            delta_loss = loss_before_val - loss_after
            
            # Compute effective curvature
            expected_decrease = lr * grad_norm_sq
            
            if grad_norm_sq > 1e-10:
                a_eff = 2 * (expected_decrease - delta_loss) / (lr * lr * grad_norm_sq + 1e-10)
                a_eff = max(0, min(a_eff, 1000))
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
            
            epoch_loss_sum += loss_before_val
            epoch_count += 1
            
            pbar.set_postfix({
                'loss': f'{loss_before_val:.3f}',
                'a_eff': f'{a_eff:.1f}',
            })
            
            global_step += 1
        
        epoch_losses.append(epoch_loss_sum / epoch_count)
    
    return snapshots, epoch_losses


def evaluate(model: nn.Module, test_loader: DataLoader, device: torch.device) -> float:
    """Evaluate model accuracy."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total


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
    test_data = get_mnist(train=False)
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)
    
    lr = 0.01
    epochs = 3
    
    # Train different models
    results = {}
    
    # 1. Simple MLP (no normalization)
    print("\n" + "="*60)
    print("Training Simple MLP (no normalization)...")
    print("="*60)
    model_simple = SimpleMLP().to(device)
    snapshots_simple, losses_simple = train_with_online_curvature(
        model_simple, train_loader, device, lr=lr, epochs=epochs, model_name="SimpleMLP"
    )
    acc_simple = evaluate(model_simple, test_loader, device)
    results['Simple MLP'] = (snapshots_simple, acc_simple)
    print(f"Test accuracy: {acc_simple:.4f}")
    
    # 2. MLP with BatchNorm
    print("\n" + "="*60)
    print("Training MLP with BatchNorm...")
    print("="*60)
    model_bn = MLPWithBatchNorm().to(device)
    snapshots_bn, losses_bn = train_with_online_curvature(
        model_bn, train_loader, device, lr=lr, epochs=epochs, model_name="BatchNorm"
    )
    acc_bn = evaluate(model_bn, test_loader, device)
    results['BatchNorm'] = (snapshots_bn, acc_bn)
    print(f"Test accuracy: {acc_bn:.4f}")
    
    # 3. MLP with Decorrelated BatchNorm (grouped for efficiency)
    print("\n" + "="*60)
    print("Training MLP with Decorrelated BatchNorm (Grouped)...")
    print("="*60)
    model_dbn = MLPWithDBN(use_grouped=True, num_groups=8).to(device)
    snapshots_dbn, losses_dbn = train_with_online_curvature(
        model_dbn, train_loader, device, lr=lr, epochs=epochs, model_name="DBN"
    )
    acc_dbn = evaluate(model_dbn, test_loader, device)
    results['DBN (Grouped)'] = (snapshots_dbn, acc_dbn)
    print(f"Test accuracy: {acc_dbn:.4f}")
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    colors = {'Simple MLP': 'blue', 'BatchNorm': 'green', 'DBN (Grouped)': 'red'}
    window = 50
    
    # Plot 1: Training loss comparison
    ax = axes[0, 0]
    for name, (snapshots, acc) in results.items():
        steps = [s.step for s in snapshots]
        losses = [s.loss for s in snapshots]
        loss_smooth = np.convolve(losses, np.ones(window)/window, mode='valid')
        ax.plot(steps[window-1:], loss_smooth, color=colors[name], linewidth=2, 
                label=f'{name} (acc={acc:.3f})')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Comparison')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Effective curvature comparison
    ax = axes[0, 1]
    for name, (snapshots, _) in results.items():
        steps = [s.step for s in snapshots]
        curvatures = [s.effective_curvature for s in snapshots]
        curv_smooth = np.convolve(curvatures, np.ones(window)/window, mode='valid')
        ax.plot(steps[window-1:], curv_smooth, color=colors[name], linewidth=2, label=name)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Effective Curvature (a_eff)')
    ax.set_title('Online Curvature Estimation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 50)
    
    # Plot 3: Gradient norm comparison
    ax = axes[0, 2]
    for name, (snapshots, _) in results.items():
        steps = [s.step for s in snapshots]
        grad_norms = [s.grad_norm for s in snapshots]
        gn_smooth = np.convolve(grad_norms, np.ones(window)/window, mode='valid')
        ax.plot(steps[window-1:], gn_smooth, color=colors[name], linewidth=2, label=name)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Gradient Norm')
    ax.set_title('Gradient Norm During Training')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plots 4-6: Curvature histograms for each method
    for idx, (name, (snapshots, acc)) in enumerate(results.items()):
        ax = axes[1, idx]
        n = len(snapshots)
        early = [s.effective_curvature for s in snapshots[:n//3]]
        late = [s.effective_curvature for s in snapshots[-n//3:]]
        
        ax.hist(early, bins=50, alpha=0.5, label=f'Early (μ={np.mean(early):.1f})', 
                density=True, range=(0, 50), color='orange')
        ax.hist(late, bins=50, alpha=0.5, label=f'Late (μ={np.mean(late):.1f})',
                density=True, range=(0, 50), color='purple')
        ax.set_xlabel('Effective Curvature')
        ax.set_ylabel('Density')
        ax.set_title(f'{name} Curvature Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('curvature/curvature_dbn.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: curvature/curvature_dbn.png")
    
    # Statistics comparison
    print("\n" + "="*70)
    print("CURVATURE STATISTICS COMPARISON")
    print("="*70)
    
    for name, (snapshots, acc) in results.items():
        n = len(snapshots)
        late = snapshots[-n//3:]
        late_curv = [s.effective_curvature for s in late]
        
        print(f"\n{name}:")
        print(f"  Test Accuracy:     {acc:.4f}")
        print(f"  Late Mean a_eff:   {np.mean(late_curv):.2f}")
        print(f"  Late Median a_eff: {np.median(late_curv):.2f}")
        print(f"  Late Std a_eff:    {np.std(late_curv):.2f}")
    
    # Analysis: Compare curvatures if multiple models were run
    if len(results) > 1:
        print("\n" + "="*70)
        print("ANALYSIS: Effect of Whitening on Curvature")
        print("="*70)
        
        # Get late curvatures for each model
        late_curvs = {}
        for name, (snapshots, _) in results.items():
            n = len(snapshots)
            late_curvs[name] = [s.effective_curvature for s in snapshots[-n//3:]]
        
        # Print comparison
        baseline_name = list(late_curvs.keys())[0]
        baseline_median = np.median(late_curvs[baseline_name])
        
        for name, curvs in late_curvs.items():
            median = np.median(curvs)
            if name == baseline_name:
                print(f"\n{name} median curvature: {median:.2f} (baseline)")
            else:
                ratio = median / baseline_median if baseline_median > 0 else float('inf')
                print(f"{name} median curvature: {median:.2f} ({ratio:.2f}x)")
        
        print("\n" + "="*70)
        print("HYPOTHESIS: Whitening should reduce curvature by decorrelating")
        print("the Hessian's off-diagonal terms, making optimization easier.")
        print("="*70)


if __name__ == "__main__":
    main()

