"""
Per-Parameter Online Curvature Estimation and Reweighting

Based on the theory from gpt5_writeup.md:
- Influence kernel: W_{t→T} = ∏(I - ηH_k)
- Per-parameter decay: γ_i = (1 - η·h_ii)^steps

This script:
1. Estimates diagonal Hessian entries (per-param curvature) online
2. Tracks cumulative decay factors per parameter
3. Visualizes which parameters "forget" faster
4. Optionally applies per-parameter LR scaling to balance retention
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from tqdm import tqdm
from collections import defaultdict

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms
except ImportError:
    print("PyTorch and torchvision required.")
    exit(1)


class SimpleMLP(nn.Module):
    def __init__(self, hidden_sizes=[256, 128], num_classes=10):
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


def split_by_class(dataset, classes):
    indices = [i for i, (_, label) in enumerate(dataset) if label in classes]
    return Subset(dataset, indices)


@dataclass
class PerParamCurvatureTracker:
    """
    Tracks per-parameter curvature and cumulative decay factors.
    
    For each parameter θ_i:
    - Estimates h_ii (diagonal Hessian entry) from gradient changes
    - Tracks cumulative decay: γ_i = ∏(1 - η·h_ii)
    """
    
    # Smoothing window for curvature estimates
    window_size: int = 50
    
    # Storage
    param_curvatures: dict = field(default_factory=dict)  # name -> deque of recent h_ii estimates
    cumulative_decay: dict = field(default_factory=dict)  # name -> current γ (scalar per param group)
    
    # History for plotting
    curvature_history: dict = field(default_factory=lambda: defaultdict(list))
    decay_history: dict = field(default_factory=lambda: defaultdict(list))
    
    def __post_init__(self):
        from collections import deque
        self._deque_class = deque
    
    def initialize(self, model: nn.Module):
        """Initialize tracking for all parameters."""
        from collections import deque
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.param_curvatures[name] = deque(maxlen=self.window_size)
                self.cumulative_decay[name] = torch.ones_like(param.data)
    
    def update_from_gradients(
        self, 
        model: nn.Module,
        grad_before: dict,  # name -> gradient tensor before step
        grad_after: dict,   # name -> gradient tensor after step
        lr: float
    ):
        """
        Estimate per-parameter curvature from gradient change.
        
        Key insight: If we take step Δθ = -η·g, then:
            g_after ≈ g_before + H·Δθ = g_before - η·H·g_before
            
        So: H·g ≈ (g_before - g_after) / η
        
        For diagonal: h_ii ≈ (g_before - g_after)_i / (η · g_before_i)
        
        But g_before_i might be small, so we use a more stable estimate:
            h_ii ≈ |(g_before - g_after)_i| / (η · (|g_before_i| + ε))
        
        Or even simpler: use |Δg|/|Δθ| per parameter.
        """
        for name, param in model.named_parameters():
            if name not in grad_before or name not in grad_after:
                continue
            
            g_before = grad_before[name]
            g_after = grad_after[name]
            
            # Compute per-element curvature estimate
            # h_ii ≈ (g_before - g_after) / (η * g_before)
            # But we need to handle division carefully
            
            delta_g = g_before - g_after
            delta_theta = -lr * g_before  # The step we took
            
            # Per-element: h_ii = Δg_i / Δθ_i = (g_before - g_after) / (-η * g_before)
            #                   = (g_after - g_before) / (η * g_before)
            # But this is unstable when g_before is small.
            
            # More stable: use squared quantities
            # h_ii ≈ |Δg_i| / |Δθ_i| = |g_before - g_after| / (η * |g_before|)
            
            # Even more stable: use element-wise estimate with regularization
            eps = 1e-8
            h_estimate = delta_g.abs() / (delta_theta.abs() + eps)
            
            # Clamp to reasonable range
            h_estimate = h_estimate.clamp(0, 100)
            
            # Store mean curvature for this parameter (for simplicity)
            mean_h = h_estimate.mean().item()
            self.param_curvatures[name].append(mean_h)
            
            # Update cumulative decay: γ_new = γ_old * (1 - η·h)
            decay_factor = (1 - lr * h_estimate).clamp(0, 1)  # Clamp to valid range
            self.cumulative_decay[name] = self.cumulative_decay[name] * decay_factor
    
    def get_mean_curvature(self, name: str) -> float:
        """Get smoothed mean curvature for a parameter."""
        if name not in self.param_curvatures or len(self.param_curvatures[name]) == 0:
            return 0.0
        return float(np.mean(list(self.param_curvatures[name])))
    
    def get_retention_factor(self, name: str) -> float:
        """Get mean retention factor (how much old info is retained)."""
        if name not in self.cumulative_decay:
            return 1.0
        return self.cumulative_decay[name].mean().item()
    
    def record_history(self):
        """Record current state for plotting."""
        for name in self.param_curvatures:
            self.curvature_history[name].append(self.get_mean_curvature(name))
            self.decay_history[name].append(self.get_retention_factor(name))
    
    def reset_decay(self):
        """Reset cumulative decay (e.g., at task boundary)."""
        for name in self.cumulative_decay:
            self.cumulative_decay[name] = torch.ones_like(self.cumulative_decay[name])


def train_with_per_param_tracking(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    lr: float,
    epochs: int,
    tracker: PerParamCurvatureTracker,
):
    """Train while tracking per-parameter curvature and decay."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    tracker.initialize(model)
    
    global_step = 0
    
    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            
            # Forward pass and compute gradients
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            
            # Store gradients before step
            grad_before = {
                name: param.grad.clone() 
                for name, param in model.named_parameters() 
                if param.grad is not None
            }
            
            # Take step
            optimizer.step()
            
            # Compute gradients after step (on same batch)
            optimizer.zero_grad()
            with torch.no_grad():
                logits_after = model(x)
            # Need to recompute with grad
            logits_after = model(x)
            loss_after = criterion(logits_after, y)
            loss_after.backward()
            
            grad_after = {
                name: param.grad.clone()
                for name, param in model.named_parameters()
                if param.grad is not None
            }
            
            # Update tracker
            tracker.update_from_gradients(model, grad_before, grad_after, lr)
            
            # Record periodically
            if global_step % 10 == 0:
                tracker.record_history()
            
            global_step += 1
            
            # Update progress bar
            if global_step % 50 == 0:
                sample_name = list(tracker.param_curvatures.keys())[0]
                pbar.set_postfix({
                    'loss': f'{loss.item():.3f}',
                    'h': f'{tracker.get_mean_curvature(sample_name):.2f}',
                    'γ': f'{tracker.get_retention_factor(sample_name):.4f}',
                })
    
    return tracker


class PerParamLROptimizer:
    """
    Custom optimizer that:
    1. Estimates per-parameter curvature online from gradient changes
    2. Adjusts per-parameter LR to achieve target retention
    
    Goal: Equalize retention across parameters by using lower LR for 
    high-curvature parameters.
    
    If we want retention γ after n steps with curvature h:
        γ = (1 - η·h)^n
        η = (1 - γ^(1/n)) / h
    """
    
    def __init__(self, model, base_lr, target_retention=0.5, curvature_momentum=0.9):
        self.model = model
        self.base_lr = base_lr
        self.target_retention = target_retention
        self.curvature_momentum = curvature_momentum
        
        # Initialize curvature estimates
        self.curvature_estimates = {}
        self.current_lrs = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.curvature_estimates[name] = 1.0  # Start with reasonable default
                self.current_lrs[name] = base_lr
    
    def estimate_curvature(self, grad_before: dict, grad_after: dict, lrs_used: dict):
        """
        Estimate curvature from gradient before/after a step on SAME batch.
        
        Key: g_after ≈ g_before + H·Δθ = g_before - η·H·g_before
        So: H·g ≈ (g_before - g_after) / η
        For diagonal: h_ii ≈ (g_before - g_after)_i / (η·g_before_i)
        
        More stable: h_ii ≈ ||Δg|| / ||Δθ|| per parameter (use norms)
        """
        for name in grad_before:
            if name not in grad_after:
                continue
            
            g_before = grad_before[name]
            g_after = grad_after[name]
            lr = lrs_used.get(name, self.base_lr)
            
            # Compute curvature estimate
            # Δg = g_after - g_before (gradient changed due to step)
            # Δθ = -η * g_before
            # h ≈ ||Δg|| / ||Δθ|| = ||g_after - g_before|| / (η * ||g_before||)
            
            delta_g_norm = (g_after - g_before).norm().item()
            g_before_norm = g_before.norm().item()
            
            if g_before_norm > 1e-8 and lr > 1e-10:
                h_estimate = delta_g_norm / (lr * g_before_norm)
                h_estimate = min(max(h_estimate, 0.1), 1000)  # Reasonable range
                
                # Update with momentum
                old_h = self.curvature_estimates[name]
                self.curvature_estimates[name] = (
                    self.curvature_momentum * old_h + 
                    (1 - self.curvature_momentum) * h_estimate
                )
    
    def compute_lrs(self, n_total_steps: int):
        """
        Compute LRs for all parameters based on current curvature estimates.
        
        Key formula: η = (1 - γ^(1/n)) / h
        where:
        - γ = target_retention (how much old info to keep)
        - n = total steps for this task (not remaining!)
        - h = per-parameter curvature
        """
        for name in self.curvature_estimates:
            h = self.curvature_estimates[name]
            
            # η = (1 - γ^(1/n)) / h to achieve target retention
            n = max(n_total_steps, 1)
            gamma_per_step = self.target_retention ** (1.0 / n)
            lr = (1.0 - gamma_per_step) / max(h, 0.1)
            
            # Clamp LR to reasonable range
            lr = max(lr, self.base_lr * 0.001)  # At least 0.1% of base
            lr = min(lr, self.base_lr)          # At most base_lr
            
            self.current_lrs[name] = lr
    
    def step(self):
        """Take optimization step with current per-parameter LRs."""
        for name, param in self.model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            
            lr = self.current_lrs.get(name, self.base_lr)
            param.data.add_(param.grad.data, alpha=-lr)
    
    def zero_grad(self):
        """Zero all gradients."""
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.zero_()
    
    def get_lr_summary(self) -> dict:
        """Get summary of current LRs by layer."""
        return {name: lr for name, lr in self.current_lrs.items() if 'weight' in name}
    
    def get_curvature_summary(self) -> dict:
        """Get summary of curvature estimates by layer."""
        return {name: h for name, h in self.curvature_estimates.items() if 'weight' in name}


def create_split_mnist_tasks(num_tasks=5):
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


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate model accuracy."""
    model.eval()
    correct = 0
    total = 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    return correct / total if total > 0 else 0


def evaluate_all_tasks(model, tasks, device, batch_size=256):
    """Evaluate on all tasks."""
    accs = []
    for task in tasks:
        loader = DataLoader(task['test'], batch_size=batch_size, shuffle=False)
        acc = evaluate(model, loader, device)
        accs.append(acc)
    return accs


def train_continual_per_param(
    tasks,
    device,
    base_lr: float,
    epochs_per_task: int,
    batch_size: int,
    target_retention: float = 0.5,
    mode: str = "adaptive",  # "adaptive" or "constant"
):
    """
    Train continually with per-parameter adaptive LR.
    
    For continual learning, the target retention should apply to OLD TASKS
    throughout training on NEW tasks. 
    
    For task k, we want old tasks to retain weight (k-1)/k collectively.
    So for n_k steps on task k: η = (1 - ((k-1)/k)^(1/n_k)) / h
    
    mode:
        - "adaptive": Use PerParamLROptimizer with online curvature estimation
        - "constant": Use standard SGD with constant LR (baseline)
    """
    model = SimpleMLP(hidden_sizes=[256, 128]).to(device)
    criterion = nn.CrossEntropyLoss()
    
    if mode == "adaptive":
        optimizer = PerParamLROptimizer(
            model, base_lr, 
            target_retention=target_retention,
            curvature_momentum=0.9
        )
    else:
        optimizer = optim.SGD(model.parameters(), lr=base_lr)
    
    task_accs_history = []
    lr_history = []
    curvature_history = []
    
    total_steps_so_far = 0
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task['train'], batch_size=batch_size, shuffle=True)
        n_steps_this_task = len(train_loader) * epochs_per_task
        
        # For continual learning, target retention for OLD tasks:
        # After k tasks, each task should have weight 1/k
        # So old tasks (combined) should retain weight (k-1)/k after training on task k
        if task_idx > 0 and mode == "adaptive":
            old_weight = task_idx / (task_idx + 1)  # e.g., 1/2, 2/3, 3/4, 4/5
            optimizer.target_retention = old_weight
            print(f"\n  Task {task_idx + 1}/5: classes {task['classes']} "
                  f"(target old retention: {old_weight:.2f})")
        else:
            print(f"\n  Task {task_idx + 1}/5: classes {task['classes']}")
        
        for epoch in range(epochs_per_task):
            model.train()
            
            for batch_idx, (x, y) in enumerate(train_loader):
                x, y = x.to(device), y.to(device)
                
                if mode == "adaptive":
                    # === Adaptive per-parameter LR ===
                    # Step 1: Compute gradients BEFORE step
                    optimizer.zero_grad()
                    logits = model(x)
                    loss = criterion(logits, y)
                    loss.backward()
                    
                    # Store gradients before step
                    grad_before = {
                        name: param.grad.clone()
                        for name, param in model.named_parameters()
                        if param.grad is not None
                    }
                    
                    # Store current LRs (used for this step)
                    lrs_used = optimizer.current_lrs.copy()
                    
                    # Step 2: Take the step
                    optimizer.step()
                    
                    # Step 3: Recompute gradients AFTER step (on same batch!)
                    optimizer.zero_grad()
                    logits_after = model(x)
                    loss_after = criterion(logits_after, y)
                    loss_after.backward()
                    
                    grad_after = {
                        name: param.grad.clone()
                        for name, param in model.named_parameters()
                        if param.grad is not None
                    }
                    
                    # Step 4: Estimate curvature from gradient change
                    optimizer.estimate_curvature(grad_before, grad_after, lrs_used)
                    
                    # Step 5: Update LRs for next step
                    # Use total steps for this task (for the retention formula)
                    optimizer.compute_lrs(n_steps_this_task)
                else:
                    # Standard SGD
                    optimizer.zero_grad()
                    logits = model(x)
                    loss = criterion(logits, y)
                    loss.backward()
                    optimizer.step()
                
                total_steps_so_far += 1
        
        # Record LR and curvature info
        if mode == "adaptive":
            lr_history.append(optimizer.get_lr_summary().copy())
            curvature_history.append(optimizer.get_curvature_summary().copy())
            
            # Print LR summary
            print(f"    LRs: ", end="")
            for name, lr in optimizer.get_lr_summary().items():
                short_name = name.replace('.weight', '').replace('net.', 'L')
                print(f"{short_name}={lr:.6f} ", end="")
            print()
            
            print(f"    Curvature: ", end="")
            for name, h in optimizer.get_curvature_summary().items():
                short_name = name.replace('.weight', '').replace('net.', 'L')
                print(f"{short_name}={h:.2f} ", end="")
            print()
        
        # Evaluate on all tasks
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        
        accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
        print(f"    Accuracies: {accs_str}")
    
    return {
        'task_accs_history': task_accs_history,
        'final_accs': task_accs_history[-1],
        'avg_acc': np.mean(task_accs_history[-1]),
        'lr_history': lr_history,
        'curvature_history': curvature_history,
    }


def run_continual_experiment():
    """Run continual learning experiment with per-parameter LR."""
    # Device setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Create tasks
    print("\nCreating Split MNIST tasks...")
    tasks = create_split_mnist_tasks(num_tasks=5)
    
    base_lr = 0.01
    epochs_per_task = 2
    batch_size = 128
    
    # Method 1: Constant LR (baseline)
    print("\n" + "="*60)
    print("METHOD 1: Constant LR (baseline)")
    print("="*60)
    const_result = train_continual_per_param(
        tasks, device, base_lr, epochs_per_task, batch_size,
        mode="constant"
    )
    
    # Method 2: Adaptive per-parameter LR (target 50% retention)
    print("\n" + "="*60)
    print("METHOD 2: Adaptive Per-Parameter LR (target γ=0.5)")
    print("="*60)
    adaptive_result = train_continual_per_param(
        tasks, device, base_lr, epochs_per_task, batch_size,
        target_retention=0.5,
        mode="adaptive"
    )
    
    # Method 3: More aggressive retention target
    print("\n" + "="*60)
    print("METHOD 3: Adaptive Per-Parameter LR (target γ=0.8)")
    print("="*60)
    aggressive_result = train_continual_per_param(
        tasks, device, base_lr, epochs_per_task, batch_size,
        target_retention=0.8,
        mode="adaptive"
    )
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Final accuracies comparison
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.25
    ax.bar(x - width, [a*100 for a in const_result['final_accs']], width,
           label=f'Constant LR (avg={const_result["avg_acc"]*100:.1f}%)', color='red', alpha=0.7)
    ax.bar(x, [a*100 for a in adaptive_result['final_accs']], width,
           label=f'Adaptive γ=0.5 (avg={adaptive_result["avg_acc"]*100:.1f}%)', color='blue', alpha=0.7)
    ax.bar(x + width, [a*100 for a in aggressive_result['final_accs']], width,
           label=f'Adaptive γ=0.8 (avg={aggressive_result["avg_acc"]*100:.1f}%)', color='green', alpha=0.7)
    ax.set_xlabel('Task')
    ax.set_ylabel('Final Accuracy (%)')
    ax.set_title('Final Task Accuracies')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 2: Forgetting over time (constant LR)
    ax = axes[0, 1]
    task_accs = const_result['task_accs_history']
    for task_idx in range(5):
        accs = []
        for after_task, all_accs in enumerate(task_accs):
            if task_idx <= after_task:
                accs.append(all_accs[task_idx])
        if accs:
            x_vals = list(range(task_idx + 1, task_idx + 1 + len(accs)))
            ax.plot(x_vals, [a*100 for a in accs], 'o-', label=f'Task {task_idx + 1}')
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Forgetting (Constant LR)')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Forgetting over time (adaptive LR)
    ax = axes[1, 0]
    task_accs = adaptive_result['task_accs_history']
    for task_idx in range(5):
        accs = []
        for after_task, all_accs in enumerate(task_accs):
            if task_idx <= after_task:
                accs.append(all_accs[task_idx])
        if accs:
            x_vals = list(range(task_idx + 1, task_idx + 1 + len(accs)))
            ax.plot(x_vals, [a*100 for a in accs], 'o-', label=f'Task {task_idx + 1}')
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Forgetting (Adaptive Per-Param LR, γ=0.5)')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: LR evolution for adaptive method
    ax = axes[1, 1]
    if adaptive_result['lr_history']:
        layer_names = list(adaptive_result['lr_history'][0].keys())
        for name in layer_names:
            lrs = [h.get(name, 0) for h in adaptive_result['lr_history']]
            short_name = name.replace('.weight', '').replace('net.', 'L')
            ax.plot(range(1, len(lrs)+1), lrs, 'o-', label=short_name, linewidth=2)
        ax.axhline(y=base_lr, color='k', linestyle='--', label='Base LR', alpha=0.5)
    ax.set_xlabel('Task #')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Per-Layer LR Evolution (Adaptive)')
    ax.legend(fontsize=8)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('per_param_continual.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: per_param_continual.png")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY: Per-Parameter Adaptive LR for Continual Learning")
    print("="*60)
    
    print("\nFinal average accuracies:")
    print(f"  Constant LR:        {const_result['avg_acc']*100:.1f}%")
    print(f"  Adaptive (γ=0.5):   {adaptive_result['avg_acc']*100:.1f}%")
    print(f"  Adaptive (γ=0.8):   {aggressive_result['avg_acc']*100:.1f}%")
    
    print("\nFinal LRs by layer (γ=0.5):")
    if adaptive_result['lr_history']:
        for name, lr in adaptive_result['lr_history'][-1].items():
            short = name.replace('.weight', '').replace('net.', 'Layer ')
            print(f"  {short}: {lr:.6f}")
    
    return const_result, adaptive_result, aggressive_result


def run_experiment():
    """Run per-parameter curvature tracking experiment."""
    # Device setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = SimpleMLP(hidden_sizes=[256, 128]).to(device)
    
    # Print parameter info
    print("\nModel parameters:")
    for name, param in model.named_parameters():
        print(f"  {name}: {param.shape}")
    
    # Load data - just use first task (digits 0, 1) for simplicity
    print("\nLoading MNIST (digits 0, 1)...")
    train_data = get_mnist(train=True)
    train_subset = split_by_class(train_data, [0, 1])
    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    
    # Track per-parameter curvature
    print("\nTraining with per-parameter curvature tracking...")
    tracker = PerParamCurvatureTracker(window_size=30)
    
    train_with_per_param_tracking(
        model, train_loader, device,
        lr=0.01,
        epochs=3,
        tracker=tracker,
    )
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Per-layer curvature over time
    ax = axes[0, 0]
    layer_names = [n for n in tracker.curvature_history.keys() if 'weight' in n]
    for name in layer_names:
        history = tracker.curvature_history[name]
        ax.plot(range(len(history)), history, label=name, alpha=0.8)
    ax.set_xlabel('Training Step (x10)')
    ax.set_ylabel('Mean Curvature (h_ii)')
    ax.set_title('Per-Layer Curvature Over Training')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 2: Per-layer retention factor (cumulative decay)
    ax = axes[0, 1]
    for name in layer_names:
        history = tracker.decay_history[name]
        ax.plot(range(len(history)), history, label=name, alpha=0.8)
    ax.set_xlabel('Training Step (x10)')
    ax.set_ylabel('Retention Factor (γ)')
    ax.set_title('Cumulative Retention Factor (how much early info survives)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 3: Final curvature by layer
    ax = axes[1, 0]
    final_curvatures = [tracker.get_mean_curvature(n) for n in layer_names]
    x_pos = range(len(layer_names))
    bars = ax.bar(x_pos, final_curvatures, color='steelblue')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([n.replace('.weight', '') for n in layer_names], rotation=45, ha='right')
    ax.set_ylabel('Mean Curvature')
    ax.set_title('Final Mean Curvature by Layer')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Final retention by layer  
    ax = axes[1, 1]
    final_retentions = [tracker.get_retention_factor(n) for n in layer_names]
    bars = ax.bar(x_pos, final_retentions, color='coral')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([n.replace('.weight', '') for n in layer_names], rotation=45, ha='right')
    ax.set_ylabel('Retention Factor (γ)')
    ax.set_title('Final Retention Factor by Layer\n(lower = more forgetting)')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('per_param_curvature.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: per_param_curvature.png")
    
    # Summary statistics
    print("\n" + "="*60)
    print("PER-LAYER CURVATURE AND RETENTION SUMMARY")
    print("="*60)
    
    print("\n{:<30} {:>12} {:>15}".format("Layer", "Curvature", "Retention"))
    print("-"*60)
    for name in layer_names:
        h = tracker.get_mean_curvature(name)
        gamma = tracker.get_retention_factor(name)
        print(f"{name:<30} {h:>12.4f} {gamma:>15.6f}")
    
    print("\n" + "="*60)
    print("IMPLICATIONS FOR CONTINUAL LEARNING")
    print("="*60)
    print("""
The retention factor γ = ∏(1 - η·h) tells us how much information
from the START of training survives to the END.

Key insights:
1. LAYERS WITH HIGH CURVATURE forget faster (lower γ)
2. LAYERS WITH LOW CURVATURE retain more (higher γ)
3. For continual learning, we might want to:
   - Use LOWER LR for high-curvature layers (protect from forgetting)
   - Use HIGHER LR for low-curvature layers (allow learning)
   - Or apply EWC-style penalties scaled by curvature

Potential per-parameter LR adjustment:
   η_i = η_base * (target_retention / current_retention)^(1/n_steps)
   
This would equalize retention across parameters!
""")
    
    return tracker


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "single":
        # Run single-task curvature analysis
        run_experiment()
    else:
        # Run continual learning experiment (default)
        run_continual_experiment()

