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
        self.all_curvatures = []
    
    def update(self, grad_norm_sq: float, loss_before: float, loss_after: float, lr: float):
        """Update curvature estimate from a training step."""
        if grad_norm_sq < 1e-10:
            return
        
        expected_decrease = lr * grad_norm_sq
        actual_decrease = loss_before - loss_after
        a_eff = 2 * (expected_decrease - actual_decrease) / (lr * lr * grad_norm_sq + 1e-10)
        a_eff = max(0, min(a_eff, 100))  # Clamp to reasonable range
        
        self.curvature_estimates.append(a_eff)
        self.all_curvatures.append(a_eff)
    
    def get_curvature(self) -> float:
        """Get smoothed curvature estimate (median of recent values)."""
        if len(self.curvature_estimates) == 0:
            return 1.0
        return float(np.median(list(self.curvature_estimates)))
    
    def reset_window(self):
        """Reset the sliding window (but keep history for plotting)."""
        self.curvature_estimates.clear()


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
            estimator.update(grad_norm_sq, loss_before, loss_after, lr)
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
    task_accs_history_multihead: list
    final_task_accs: list
    final_avg_acc: float
    final_task_accs_multihead: list
    final_avg_acc_multihead: float
    model_name: str
    curvature_estimates: list = None


def train_continual(
    tasks,
    device,
    lr: float,
    epochs_per_task: int,
    batch_size: int,
    model_class,
    model_name: str,
    use_adam: bool = False,
    verbose: bool = True,
) -> ContinualResult:
    """Train continually on a sequence of tasks."""
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    estimator = CurvatureEstimator(window_size=50)
    
    task_accs_history = []
    task_accs_history_multihead = []
    curvature_estimates = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        # Create optimizer
        if use_adam:
            optimizer = optim.Adam(model.parameters(), lr=lr)
        else:
            optimizer = optim.SGD(model.parameters(), lr=lr)
        
        if verbose:
            print(f"  Task {task_idx + 1}: training on classes {task.classes}")
        
        # Reset curvature window for new task
        estimator.reset_window()
        
        # Train
        for epoch in range(epochs_per_task):
            train_epoch(model, train_loader, optimizer, criterion, device, estimator, lr)
        
        # Store curvature estimate
        curvature_estimates.append(estimator.get_curvature())
        
        # Evaluate
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
        if verbose:
            accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
            accs_multi_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs_multi)])
            print(f"    Single-head: {accs_str}")
            print(f"    Multi-head:  {accs_multi_str}")
    
    return ContinualResult(
        task_accs_history=task_accs_history,
        task_accs_history_multihead=task_accs_history_multihead,
        final_task_accs=task_accs_history[-1],
        final_avg_acc=np.mean(task_accs_history[-1]),
        final_task_accs_multihead=task_accs_history_multihead[-1],
        final_avg_acc_multihead=np.mean(task_accs_history_multihead[-1]),
        model_name=model_name,
        curvature_estimates=curvature_estimates,
    )


def train_joint(tasks, device, lr, epochs, batch_size, model_class):
    """Train jointly on all tasks (upper bound)."""
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
    
    for epoch in tqdm(range(epochs), desc="Joint training"):
        train_epoch(model, train_loader, optimizer, criterion, device)
    
    joint_single = evaluate_all_tasks(model, tasks, device)
    joint_multi = evaluate_all_tasks_multihead(model, tasks, device)
    return joint_single, joint_multi


# ============================================================================
# Main Experiment
# ============================================================================

def run_experiment():
    """Compare SimpleMLP vs BatchNorm in continual learning."""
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
    
    # Configurations to test
    configs = [
        ('Simple MLP', SimpleMLP, False),
        ('BatchNorm MLP', MLPWithBatchNorm, False),
        ('LayerNorm MLP', MLPWithLayerNorm, False),
        ('Simple + Adam', SimpleMLP, True),
        ('BatchNorm + Adam', MLPWithBatchNorm, True),
    ]
    
    results = {}
    joint_results = {}
    
    # Run continual learning for each config
    for name, model_class, use_adam in configs:
        print(f"\n{'='*70}")
        print(f"Config: {name}")
        print('='*70)
        
        result = train_continual(
            tasks, device,
            lr=base_lr,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            model_class=model_class,
            model_name=name,
            use_adam=use_adam,
            verbose=True,
        )
        results[name] = result
    
    # Joint training baselines
    print("\n" + "="*70)
    print("JOINT TRAINING BASELINES (Upper Bound)")
    print("="*70)
    
    for name, model_class, _ in [('Simple MLP', SimpleMLP, False), ('BatchNorm MLP', MLPWithBatchNorm, False)]:
        print(f"\n  {name}...")
        joint_single, joint_multi = train_joint(
            tasks, device, lr=base_lr, epochs=epochs_per_task*5, 
            batch_size=batch_size, model_class=model_class
        )
        joint_results[name] = (joint_single, joint_multi)
        print(f"    Single-head: {np.mean(joint_single)*100:.1f}%")
        print(f"    Multi-head:  {np.mean(joint_multi)*100:.1f}%")
    
    # ========================================================================
    # Visualization
    # ========================================================================
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # Color scheme
    colors = {
        'Simple MLP': '#1f77b4',
        'BatchNorm MLP': '#ff7f0e',
        'LayerNorm MLP': '#2ca02c',
        'Simple + Adam': '#9467bd',
        'BatchNorm + Adam': '#d62728',
    }
    
    # Plot 1: Final single-head accuracies
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.15
    
    for i, (name, result) in enumerate(results.items()):
        offset = (i - len(results)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in result.final_task_accs], width,
               label=f'{name} ({result.final_avg_acc*100:.1f}%)', 
               color=colors.get(name, 'gray'), alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Single-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 2: Final multi-head accuracies
    ax = axes[0, 1]
    for i, (name, result) in enumerate(results.items()):
        offset = (i - len(results)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in result.final_task_accs_multihead], width,
               label=f'{name} ({result.final_avg_acc_multihead*100:.1f}%)', 
               color=colors.get(name, 'gray'), alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Multi-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 3: Curvature comparison
    ax = axes[0, 2]
    for name, result in results.items():
        if result.curvature_estimates:
            ax.plot(range(1, 6), result.curvature_estimates, 'o-',
                   label=name, color=colors.get(name, 'gray'), linewidth=2, markersize=6)
    ax.set_xlabel('After Task #')
    ax.set_ylabel('Estimated Curvature (a)')
    ax.set_title('Curvature Estimates per Task')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Forgetting curves for Simple MLP
    ax = axes[1, 0]
    if 'Simple MLP' in results:
        result = results['Simple MLP']
        task_colors = plt.cm.tab10(np.arange(5))
        for task_idx in range(5):
            x_vals = []
            accs = []
            for after_task in range(task_idx, 5):
                x_vals.append(after_task + 1)
                accs.append(result.task_accs_history_multihead[after_task][task_idx])
            ax.plot(x_vals, [a*100 for a in accs], 'o-', color=task_colors[task_idx],
                   label=f'Task {task_idx+1}', linewidth=2, markersize=6)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Multi-head Accuracy (%)')
    ax.set_title('Simple MLP: Forgetting Curves')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Forgetting curves for BatchNorm MLP
    ax = axes[1, 1]
    if 'BatchNorm MLP' in results:
        result = results['BatchNorm MLP']
        task_colors = plt.cm.tab10(np.arange(5))
        for task_idx in range(5):
            x_vals = []
            accs = []
            for after_task in range(task_idx, 5):
                x_vals.append(after_task + 1)
                accs.append(result.task_accs_history_multihead[after_task][task_idx])
            ax.plot(x_vals, [a*100 for a in accs], 'o-', color=task_colors[task_idx],
                   label=f'Task {task_idx+1}', linewidth=2, markersize=6)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Multi-head Accuracy (%)')
    ax.set_title('BatchNorm MLP: Forgetting Curves')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Summary comparison
    ax = axes[1, 2]
    
    # Prepare data
    names = list(results.keys())
    avg_single = [r.final_avg_acc * 100 for r in results.values()]
    avg_multi = [r.final_avg_acc_multihead * 100 for r in results.values()]
    
    x_pos = np.arange(len(names))
    bar_w = 0.35
    
    bars1 = ax.bar(x_pos - bar_w/2, avg_single, bar_w, label='Single-head',
                   color=[colors.get(n, 'gray') for n in names], alpha=0.4, hatch='///')
    bars2 = ax.bar(x_pos + bar_w/2, avg_multi, bar_w, label='Multi-head',
                   color=[colors.get(n, 'gray') for n in names], alpha=0.8)
    
    # Add joint training baselines as horizontal lines
    if 'Simple MLP' in joint_results:
        ax.axhline(y=np.mean(joint_results['Simple MLP'][1])*100, 
                   color=colors['Simple MLP'], linestyle='--', linewidth=2,
                   label=f'Simple Joint ({np.mean(joint_results["Simple MLP"][1])*100:.1f}%)')
    if 'BatchNorm MLP' in joint_results:
        ax.axhline(y=np.mean(joint_results['BatchNorm MLP'][1])*100, 
                   color=colors['BatchNorm MLP'], linestyle='--', linewidth=2,
                   label=f'BN Joint ({np.mean(joint_results["BatchNorm MLP"][1])*100:.1f}%)')
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=7)
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Summary Comparison')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=6, loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add values on bars
    for bar, val in zip(bars2, avg_multi):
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
    print("SUMMARY: Effect of BatchNorm on Continual Learning")
    print("="*70)
    
    print("\nContinual learning results (multi-head accuracy):")
    print(f"{'Configuration':<20} {'Avg Acc':<10} {'T1 Acc':<10} {'T5 Acc':<10} {'Avg Curv':<10}")
    print("-"*60)
    for name, result in results.items():
        avg_curv = np.mean(result.curvature_estimates) if result.curvature_estimates else 0
        print(f"{name:<20} {result.final_avg_acc_multihead*100:<10.1f} "
              f"{result.final_task_accs_multihead[0]*100:<10.1f} "
              f"{result.final_task_accs_multihead[4]*100:<10.1f} "
              f"{avg_curv:<10.2f}")
    
    print("\nJoint training baselines:")
    for name, (single, multi) in joint_results.items():
        print(f"  {name}: {np.mean(multi)*100:.1f}% (multi-head)")
    
    print("\n" + "="*70)
    print("KEY OBSERVATIONS")
    print("="*70)
    
    # Compute differences
    simple_acc = results['Simple MLP'].final_avg_acc_multihead
    bn_acc = results['BatchNorm MLP'].final_avg_acc_multihead
    simple_curv = np.mean(results['Simple MLP'].curvature_estimates)
    bn_curv = np.mean(results['BatchNorm MLP'].curvature_estimates)
    
    print(f"""
1. BATCHNORM vs SIMPLE MLP:
   - Simple MLP average accuracy:    {simple_acc*100:.1f}%
   - BatchNorm MLP average accuracy: {bn_acc*100:.1f}%
   - Difference: {(bn_acc - simple_acc)*100:+.1f}%

2. CURVATURE:
   - Simple MLP average curvature:    {simple_curv:.2f}
   - BatchNorm MLP average curvature: {bn_curv:.2f}
   - Ratio: {bn_curv/simple_curv:.2f}x

3. HYPOTHESIS:
   - BatchNorm normalizes activations, which should stabilize training
   - BUT running statistics track the training distribution
   - When switching tasks, old running stats may not match new data distribution
   - This could cause worse forgetting OR help maintain task-agnostic representations

4. ADAM vs SGD:
   - Adam with per-parameter adaptive LR often helps continual learning
   - BatchNorm + Adam may provide complementary benefits
""")


if __name__ == "__main__":
    run_experiment()

