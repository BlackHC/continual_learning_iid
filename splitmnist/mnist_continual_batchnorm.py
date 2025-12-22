"""
Continual Learning on Split MNIST with BatchNorm

Compares different model architectures and LR strategies:
1. SimpleMLP (no normalization) - baseline
2. MLPWithBatchNorm - standard batch normalization
3. Corrected LR formula for both

Focus: Single-head evaluation (no task oracle at test time)
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from tqdm import tqdm
from collections import deque
from torch.utils.data import Dataset

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, Subset, ConcatDataset
    from torchvision import datasets, transforms
except ImportError:
    print("PyTorch and torchvision required. Install with:")
    print("  uv add torch torchvision")
    exit(1)


# ============================================================================
# Models
# ============================================================================

class SimpleMLP(nn.Module):
    """Simple MLP for MNIST classification (no normalization)."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        layers = []
        in_size = 784  # 28x28 flattened
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        
        layers.append(nn.Linear(in_size, num_classes, bias=False))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        return self.net(x)


class MLPWithBatchNorm(nn.Module):
    """MLP with Batch Normalization before each ReLU."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        layers = []
        in_size = 784  # 28x28 flattened
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            in_size = h
        
        layers.append(nn.Linear(in_size, num_classes, bias=False))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        return self.net(x)


class MLPWithLayerNorm(nn.Module):
    """MLP with Layer Normalization (alternative to BatchNorm, task-agnostic)."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        layers = []
        in_size = 784  # 28x28 flattened
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            in_size = h
        
        layers.append(nn.Linear(in_size, num_classes, bias=False))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        return self.net(x)


# Model registry
MODEL_CLASSES = {
    'simple': SimpleMLP,
    'batchnorm': MLPWithBatchNorm,
    'layernorm': MLPWithLayerNorm,
}


# ============================================================================
# Data utilities
# ============================================================================

@dataclass
class Task:
    """Represents a single task in continual learning."""
    classes: list[int]
    train: Dataset
    test: Dataset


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
        tasks.append(Task(
            classes=task_classes,
            train=train_subset,
            test=test_subset,
        ))
    
    return tasks


# ============================================================================
# Curvature Estimation
# ============================================================================

class CurvatureEstimator:
    """Estimate effective curvature from training steps."""
    
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.curvature_estimates = deque(maxlen=window_size)
        self.confidence_estimates = deque(maxlen=window_size)
        self.all_curvatures = []
    
    def update(self, grad_norm_sq: float, loss_before: float, loss_after: float, 
               lr: float, probs: torch.Tensor = None):
        """Update curvature estimate from a training step."""
        if grad_norm_sq < 1e-10:
            return
        
        expected_decrease = lr * grad_norm_sq
        actual_decrease = loss_before - loss_after
        a_eff = 2 * (expected_decrease - actual_decrease) / (lr * lr * grad_norm_sq + 1e-10)
        a_eff = max(0, min(a_eff, 100))  # Clamp to reasonable range
        
        self.curvature_estimates.append(a_eff)
        self.all_curvatures.append(a_eff)
        
        # Track confidence for corrected formula
        if probs is not None:
            max_probs = probs.max(dim=1)[0]
            avg_confidence = max_probs.mean().item()
            self.confidence_estimates.append(avg_confidence)
    
    def get_curvature(self) -> float:
        """Get smoothed curvature estimate (median of recent values)."""
        if len(self.curvature_estimates) == 0:
            return 1.0
        return float(np.median(list(self.curvature_estimates)))
    
    def get_confidence(self) -> float:
        """Get average confidence."""
        if len(self.confidence_estimates) == 0:
            return 0.5
        return float(np.mean(list(self.confidence_estimates)))
    
    def reset_window(self):
        """Reset the sliding window (but keep history for plotting)."""
        self.curvature_estimates.clear()
        self.confidence_estimates.clear()


def logistic_potential(theta: float) -> float:
    """
    Logistic potential f(θ) = θ + e^θ.
    
    This function linearizes the gradient flow ODE for logistic regression.
    For training on y=1: dθ/dt = η·(1-σ(θ)) integrates to f(θ_final) = f(θ_start) + η·t
    """
    return theta + np.exp(theta)


def compute_logistic_correction_factor(theta_start: float, theta_target: float) -> float:
    """
    Compute correction factor for nonlinear logistic dynamics.
    
    The linear formula assumes: η_linear = (θ_target - θ_start) / (a·n)
    The logistic formula gives: η_logistic = (f(θ_target) - f(θ_start)) / n
    
    The correction factor is:
        (f(θ_target) - f(θ_start)) / (θ_target - θ_start)
    
    This accounts for the extra "push" needed due to the e^θ term.
    When starting from very negative θ (high confidence), correction > 1.
    """
    delta_theta = theta_target - theta_start
    if abs(delta_theta) < 1e-6:
        return 1.0
    
    f_start = logistic_potential(theta_start)
    f_target = logistic_potential(theta_target)
    delta_f = f_target - f_start
    
    return delta_f / delta_theta


def compute_lr_corrected(a: float, n_steps: int, num_old_tasks: int, num_total_tasks: int,
                         confidence: float = 0.9,
                         n_old_samples: int = None, n_new_samples: int = None) -> float:
    """
    Corrected LR formula using logistic regression insights.
    
    Key insight from toy/toy_1d_logistic_continued_training.py:
    - The linear approximation η = (1-γ)/a underestimates required LR
    - The exact logistic formula uses potential f(θ) = θ + e^θ
    - Correction factor = (f(θ_target) - f(θ_start)) / (θ_target - θ_start)
    
    This factor accounts for the nonlinear dynamics:
    - When model is confident (θ_start very negative), gradient is weak
    - Need higher LR to compensate for the weak gradient
    
    If sample counts are provided, uses them for more accurate weighting.
    Otherwise falls back to equal task weighting.
    """
    if num_old_tasks == 0:
        return None
    
    if a < 1e-6:
        a = 1e-6  # Prevent division by zero
    
    # Compute weight for old tasks
    # If sample counts provided, use them; otherwise use task counts
    if n_old_samples is not None and n_new_samples is not None:
        n_total = n_old_samples + n_new_samples
        w_old = n_old_samples / n_total
    else:
        w_old = num_old_tasks / num_total_tasks
    
    # Base LR from linear formula
    gamma = w_old ** (1.0 / n_steps)
    lr_base = (1.0 - gamma) / a
    
    # Estimate effective θ values for correction factor
    # High confidence on old tasks → low probability for new task direction
    p_new_start = np.clip(1 - confidence, 0.01, 0.99)
    theta_start = np.log(p_new_start / (1 - p_new_start))  # logit
    
    # Target: balance based on sample counts
    # Want P(new direction) = n_new / n_total after training
    p_new_target = 1.0 - w_old
    p_new_target = np.clip(p_new_target, 0.01, 0.99)
    theta_target = np.log(p_new_target / (1 - p_new_target))  # logit
    
    # Compute logistic correction factor
    # This is > 1 when starting from confident state (theta_start << 0)
    correction = compute_logistic_correction_factor(theta_start, theta_target)
    
    # Clamp correction to reasonable range
    correction = np.clip(correction, 0.1, 10.0)
    
    return lr_base * correction


# ============================================================================
# Training utilities
# ============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device, 
                estimator: CurvatureEstimator = None, lr: float = None):
    """Train for one epoch, optionally tracking curvature."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        loss = criterion(logits, y)
        loss_before = loss.item()
        loss.backward()
        
        # Track curvature if estimator provided
        if estimator is not None and lr is not None:
            grad_norm_sq = sum(
                (p.grad ** 2).sum().item() 
                for p in model.parameters() if p.grad is not None
            )
            optimizer.step()
            with torch.no_grad():
                logits_after = model(x)
                loss_after = criterion(logits_after, y).item()
            estimator.update(grad_norm_sq, loss_before, loss_after, lr, probs.detach())
        else:
            optimizer.step()
        
        total_loss += loss_before * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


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


@torch.no_grad()
def evaluate_multihead(model, dataloader, device, classes: list[int]):
    """Evaluate task-aware (multi-head) accuracy."""
    model.eval()
    correct = 0
    total = 0
    
    classes_t = torch.tensor(classes, device=device, dtype=torch.long)
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        
        logits_task = logits.index_select(dim=1, index=classes_t)
        pred_local = logits_task.argmax(dim=1)
        pred_label = classes_t[pred_local]
        
        correct += (pred_label == y).sum().item()
        total += x.size(0)
    
    return correct / total if total > 0 else 0


def evaluate_all_tasks(model, tasks, device, batch_size=256) -> list[float]:
    """Evaluate on all tasks (single-head)."""
    return [evaluate(model, DataLoader(task.test, batch_size=batch_size, shuffle=False), device) 
            for task in tasks]


def evaluate_all_tasks_multihead(model, tasks, device, batch_size=256) -> list[float]:
    """Evaluate multi-head accuracy on all tasks."""
    return [
        evaluate_multihead(
            model,
            DataLoader(task.test, batch_size=batch_size, shuffle=False),
            device,
            task.classes,
        )
        for task in tasks
    ]


# ============================================================================
# Continual Learning
# ============================================================================

@dataclass
class ContinualResult:
    """Results from a continual learning run."""
    task_accs_history: list
    final_task_accs: list
    final_avg_acc: float
    model_name: str
    curvature_estimates: list = None
    lrs_used: list = None


def train_continual(
    tasks,
    device,
    base_lr: float,
    epochs_per_task: int,
    batch_size: int,
    model_class,
    model_name: str,
    use_adam: bool = False,
    use_corrected_lr: bool = False,
    verbose: bool = True,
) -> ContinualResult:
    """Train continually on a sequence of tasks."""
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    estimator = CurvatureEstimator(window_size=50)
    
    task_accs_history = []
    curvature_estimates = []
    lrs_used = []
    
    current_curvature = None
    current_confidence = 0.5
    total_old_samples = 0  # Track cumulative samples from old tasks
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        n_steps = len(train_loader) * epochs_per_task
        n_new_samples = len(task.train)
        
        # Determine LR
        if use_corrected_lr and current_curvature is not None:
            lr = compute_lr_corrected(
                current_curvature, n_steps, task_idx, task_idx + 1, current_confidence,
                n_old_samples=total_old_samples, n_new_samples=n_new_samples
            )
            if lr is None:
                lr = base_lr
            lr = min(lr, base_lr)
        else:
            lr = base_lr
        
        lrs_used.append(lr)
        
        # Create optimizer
        if use_adam:
            optimizer = optim.Adam(model.parameters(), lr=lr)
        else:
            optimizer = optim.SGD(model.parameters(), lr=lr)
        
        if verbose:
            lr_info = f", LR={lr:.6f}" if use_corrected_lr else ""
            print(f"  Task {task_idx + 1}: classes {task.classes}{lr_info}")
        
        # Reset curvature window for new task
        estimator.reset_window()
        
        # Train
        for epoch in range(epochs_per_task):
            train_epoch(model, train_loader, optimizer, criterion, device, estimator, lr)
        
        # Store estimates for next task
        current_curvature = estimator.get_curvature()
        current_confidence = estimator.get_confidence()
        curvature_estimates.append(current_curvature)
        total_old_samples += n_new_samples  # This task becomes "old" for subsequent tasks
        
        # Evaluate (single-head only)
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        
        if verbose:
            accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
            print(f"    → {accs_str}")
    
    return ContinualResult(
        task_accs_history=task_accs_history,
        final_task_accs=task_accs_history[-1],
        final_avg_acc=np.mean(task_accs_history[-1]),
        model_name=model_name,
        curvature_estimates=curvature_estimates,
        lrs_used=lrs_used,
    )


def train_joint(tasks, device, lr, epochs, batch_size, model_class, name=""):
    """Train jointly on all tasks (upper bound)."""
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
    
    for epoch in tqdm(range(epochs), desc=f"Joint {name}"):
        train_epoch(model, train_loader, optimizer, criterion, device)
    
    return evaluate_all_tasks(model, tasks, device)


# ============================================================================
# Main Experiment
# ============================================================================

def run_experiment():
    """Compare SimpleMLP vs BatchNorm in continual learning (single-head focus)."""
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
    for i, task in enumerate(tasks):
        print(f"  Task {i + 1}: classes {task.classes}, {len(task.train)} train, {len(task.test)} test")
    
    # Settings
    base_lr = 0.01
    epochs_per_task = 2
    batch_size = 128
    
    # Configurations to test: (name, model_class, use_adam, use_corrected_lr)
    configs = [
        ('Simple', SimpleMLP, False, False),
        ('Simple + Corrected', SimpleMLP, False, True),
        ('BatchNorm', MLPWithBatchNorm, False, False),
        ('BatchNorm + Corrected', MLPWithBatchNorm, False, True),
        ('LayerNorm', MLPWithLayerNorm, False, False),
        ('LayerNorm + Corrected', MLPWithLayerNorm, False, True),
    ]
    
    results = {}
    joint_results = {}
    
    # Run continual learning for each config
    for name, model_class, use_adam, use_corrected in configs:
        print(f"\n{'='*70}")
        print(f"Config: {name}")
        print('='*70)
        
        result = train_continual(
            tasks, device,
            base_lr=base_lr,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            model_class=model_class,
            model_name=name,
            use_adam=use_adam,
            use_corrected_lr=use_corrected,
            verbose=True,
        )
        results[name] = result
    
    # Joint training baselines
    print("\n" + "="*70)
    print("JOINT TRAINING BASELINES (Upper Bound)")
    print("="*70)
    
    for name, model_class in [('Simple', SimpleMLP), ('BatchNorm', MLPWithBatchNorm)]:
        print(f"\n  {name}...")
        joint_accs = train_joint(
            tasks, device, lr=base_lr, epochs=epochs_per_task*5, 
            batch_size=batch_size, model_class=model_class, name=name
        )
        joint_results[name] = joint_accs
        print(f"    Accuracy: {np.mean(joint_accs)*100:.1f}%")
    
    # ========================================================================
    # Visualization
    # ========================================================================
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # Color scheme - pair base and corrected versions
    colors = {
        'Simple': '#1f77b4',
        'Simple + Corrected': '#1f77b4',
        'BatchNorm': '#ff7f0e',
        'BatchNorm + Corrected': '#ff7f0e',
        'LayerNorm': '#2ca02c',
        'LayerNorm + Corrected': '#2ca02c',
    }
    task_colors = plt.cm.tab10(np.arange(5))
    
    # Row 1: Forgetting curves for Simple, BatchNorm, LayerNorm
    
    # Plot 1: Simple MLP forgetting
    ax = axes[0, 0]
    for key in ['Simple', 'Simple + Corrected']:
        if key in results:
            result = results[key]
            linestyle = '-' if key == 'Simple' else '--'
            for task_idx in range(5):
                x_vals = []
                accs = []
                for after_task in range(task_idx, 5):
                    x_vals.append(after_task + 1)
                    accs.append(result.task_accs_history[after_task][task_idx])
                label = f'T{task_idx+1}' if key == 'Simple' else None
                ax.plot(x_vals, [a*100 for a in accs], linestyle, color=task_colors[task_idx],
                       label=label, linewidth=2, markersize=4, marker='o')
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Simple MLP (solid=const, dashed=corrected)')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: BatchNorm forgetting
    ax = axes[0, 1]
    for key in ['BatchNorm', 'BatchNorm + Corrected']:
        if key in results:
            result = results[key]
            linestyle = '-' if key == 'BatchNorm' else '--'
            for task_idx in range(5):
                x_vals = []
                accs = []
                for after_task in range(task_idx, 5):
                    x_vals.append(after_task + 1)
                    accs.append(result.task_accs_history[after_task][task_idx])
                label = f'T{task_idx+1}' if key == 'BatchNorm' else None
                ax.plot(x_vals, [a*100 for a in accs], linestyle, color=task_colors[task_idx],
                       label=label, linewidth=2, markersize=4, marker='o')
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('BatchNorm (solid=const, dashed=corrected)')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: LayerNorm forgetting
    ax = axes[0, 2]
    for key in ['LayerNorm', 'LayerNorm + Corrected']:
        if key in results:
            result = results[key]
            linestyle = '-' if key == 'LayerNorm' else '--'
            for task_idx in range(5):
                x_vals = []
                accs = []
                for after_task in range(task_idx, 5):
                    x_vals.append(after_task + 1)
                    accs.append(result.task_accs_history[after_task][task_idx])
                label = f'T{task_idx+1}' if key == 'LayerNorm' else None
                ax.plot(x_vals, [a*100 for a in accs], linestyle, color=task_colors[task_idx],
                       label=label, linewidth=2, markersize=4, marker='o')
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('LayerNorm (solid=const, dashed=corrected)')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Row 2: LR schedules, Curvature, Summary
    
    # Plot 4: LR schedules (corrected methods only)
    ax = axes[1, 0]
    for name, result in results.items():
        if 'Corrected' in name and result.lrs_used:
            ax.plot(range(1, 6), result.lrs_used, 'o-',
                   label=name, color=colors.get(name, 'gray'), linewidth=2, markersize=6)
    ax.axhline(y=0.01, color='gray', linestyle='--', linewidth=1, label='Base LR')
    ax.set_xlabel('Task #')
    ax.set_ylabel('Learning Rate')
    ax.set_title('LR Schedules (Corrected Formula)')
    ax.legend(fontsize=7)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Curvature comparison
    ax = axes[1, 1]
    for name, result in results.items():
        if result.curvature_estimates and 'Corrected' not in name:
            ax.plot(range(1, 6), result.curvature_estimates, 'o-',
                   label=name, color=colors.get(name, 'gray'), linewidth=2, markersize=6)
    ax.set_xlabel('After Task #')
    ax.set_ylabel('Estimated Curvature (a)')
    ax.set_title('Curvature Estimates per Task')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Summary comparison
    ax = axes[1, 2]
    
    names = list(results.keys())
    avg_accs = [r.final_avg_acc * 100 for r in results.values()]
    bar_colors = [colors.get(n, 'gray') for n in names]
    alphas = [0.5 if 'Corrected' not in n else 0.9 for n in names]
    
    x_pos = np.arange(len(names))
    bars = ax.bar(x_pos, avg_accs, color=bar_colors, alpha=0.7)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)
    
    # Add joint training baselines
    if 'Simple' in joint_results:
        ax.axhline(y=np.mean(joint_results['Simple'])*100, 
                   color=colors['Simple'], linestyle='--', linewidth=2,
                   label=f'Simple Joint ({np.mean(joint_results["Simple"])*100:.1f}%)')
    if 'BatchNorm' in joint_results:
        ax.axhline(y=np.mean(joint_results['BatchNorm'])*100, 
                   color=colors['BatchNorm'], linestyle='--', linewidth=2,
                   label=f'BN Joint ({np.mean(joint_results["BatchNorm"])*100:.1f}%)')
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels([n.replace(' + ', '\n+') for n in names], fontsize=7)
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Summary (Single-head)')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, avg_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('splitmnist/mnist_continual_batchnorm.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nVisualization saved to splitmnist/mnist_continual_batchnorm.png")
    
    # ========================================================================
    # Summary
    # ========================================================================
    
    print("\n" + "="*70)
    print("SUMMARY: Effect of BatchNorm + Corrected LR on Continual Learning")
    print("="*70)
    
    print("\nSingle-head accuracy results:")
    print(f"{'Configuration':<25} {'Avg Acc':<10} {'T1 Acc':<10} {'T5 Acc':<10} {'Avg Curv':<10}")
    print("-"*65)
    for name, result in results.items():
        avg_curv = np.mean(result.curvature_estimates) if result.curvature_estimates else 0
        print(f"{name:<25} {result.final_avg_acc*100:<10.1f} "
              f"{result.final_task_accs[0]*100:<10.1f} "
              f"{result.final_task_accs[4]*100:<10.1f} "
              f"{avg_curv:<10.2f}")
    
    print("\nJoint training baselines:")
    for name, accs in joint_results.items():
        print(f"  {name}: {np.mean(accs)*100:.1f}%")
    
    print("\n" + "="*70)
    print("KEY OBSERVATIONS")
    print("="*70)
    
    # Compute differences
    simple_acc = results['Simple'].final_avg_acc
    simple_corr_acc = results['Simple + Corrected'].final_avg_acc
    bn_acc = results['BatchNorm'].final_avg_acc
    bn_corr_acc = results['BatchNorm + Corrected'].final_avg_acc
    
    print(f"""
1. EFFECT OF CORRECTED LR:
   - Simple:    {simple_acc*100:.1f}% → {simple_corr_acc*100:.1f}% ({(simple_corr_acc - simple_acc)*100:+.1f}%)
   - BatchNorm: {bn_acc*100:.1f}% → {bn_corr_acc*100:.1f}% ({(bn_corr_acc - bn_acc)*100:+.1f}%)

2. BATCHNORM vs SIMPLE:
   - Constant LR:   Simple {simple_acc*100:.1f}% vs BN {bn_acc*100:.1f}% ({(bn_acc - simple_acc)*100:+.1f}%)
   - Corrected LR:  Simple {simple_corr_acc*100:.1f}% vs BN {bn_corr_acc*100:.1f}% ({(bn_corr_acc - simple_corr_acc)*100:+.1f}%)

3. CURVATURE:
   - BatchNorm typically has lower curvature than Simple MLP
   - Lower curvature → corrected formula suggests higher LR is safe
""")


if __name__ == "__main__":
    run_experiment()

