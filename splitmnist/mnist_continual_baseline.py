"""
Baseline Continual Learning on Split MNIST

This script provides baseline comparisons for continual learning:
1. Constant SGD - Standard SGD with fixed LR, trained sequentially on tasks
2. Constant Adam - Adam optimizer with fixed LR, trained sequentially on tasks  
3. Joint SGD - Train on all tasks simultaneously with SGD (upper bound)
4. Joint Adam - Train on all tasks simultaneously with Adam (upper bound)

The "constant" methods exhibit catastrophic forgetting, while "joint" methods
serve as upper bounds showing what's achievable when all data is available.
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from tqdm import tqdm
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
        
        layers.append(nn.Linear(in_size, num_classes, bias=False))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        return self.net(x)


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
# Training utilities
# ============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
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
    """
    Evaluate task-aware (multi-head) accuracy.
    
    Assumes oracle task identity at test time: predictions are restricted to the
    labels (classes) that define the task.
    """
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
    """Evaluate on all tasks."""
    return [evaluate(model, DataLoader(task.test, batch_size=batch_size, shuffle=False), device) 
            for task in tasks]


def evaluate_all_tasks_multihead(model, tasks, device, batch_size=256) -> list[float]:
    """Evaluate multi-head (task-aware oracle) accuracy on all tasks."""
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
# Continual Learning Methods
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
    method_name: str


def train_continual(
    tasks,
    device,
    lr: float,
    epochs_per_task: int,
    batch_size: int,
    use_adam: bool = False,
    verbose: bool = True,
) -> ContinualResult:
    """
    Train continually with constant LR.
    
    Args:
        tasks: List of Task objects
        device: torch device
        lr: Learning rate
        epochs_per_task: Number of epochs per task
        batch_size: Batch size
        use_adam: If True, use Adam; otherwise use SGD
        verbose: Print progress
    """
    method_name = "Constant Adam" if use_adam else "Constant SGD"
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    
    if use_adam:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        if verbose:
            print(f"  Task {task_idx + 1}: Training...")
        
        # Train on current task
        for epoch in range(epochs_per_task):
            train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Evaluate on all tasks
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
        if verbose:
            accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
            print(f"    → Single-head: {accs_str}")
    
    return ContinualResult(
        task_accs_history=task_accs_history,
        task_accs_history_multihead=task_accs_history_multihead,
        final_task_accs=task_accs_history[-1],
        final_avg_acc=np.mean(task_accs_history[-1]),
        final_task_accs_multihead=task_accs_history_multihead[-1],
        final_avg_acc_multihead=np.mean(task_accs_history_multihead[-1]),
        method_name=method_name,
    )


@dataclass
class JointResult:
    """Results from joint training."""
    final_task_accs: list
    final_avg_acc: float
    final_task_accs_multihead: list
    final_avg_acc_multihead: float
    method_name: str


def train_joint(tasks, device, lr, epochs, batch_size, use_adam=False) -> JointResult:
    """Train jointly on all tasks (upper bound)."""
    method_name = "Joint Adam" if use_adam else "Joint SGD"
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    
    if use_adam:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
    
    for epoch in tqdm(range(epochs), desc=f"{method_name}"):
        train_epoch(model, train_loader, optimizer, criterion, device)
    
    joint_single = evaluate_all_tasks(model, tasks, device)
    joint_multi = evaluate_all_tasks_multihead(model, tasks, device)
    
    return JointResult(
        final_task_accs=joint_single,
        final_avg_acc=np.mean(joint_single),
        final_task_accs_multihead=joint_multi,
        final_avg_acc_multihead=np.mean(joint_multi),
        method_name=method_name,
    )


# ============================================================================
# Main Experiment
# ============================================================================

def run_experiment():
    """Compare baseline methods for continual learning."""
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
    lr_sgd = 0.01
    lr_adam = 0.01  # Adam typically uses lower LR
    epochs_per_task = 2
    batch_size = 128
    total_epochs_joint = epochs_per_task * 5  # Same total epochs as continual
    
    # Results storage
    results = {}
    
    # Continual training methods
    print("\n" + "="*70)
    print("CONSTANT SGD (Continual)")
    print("="*70)
    results['constant_sgd'] = train_continual(
        tasks, device, lr=lr_sgd, epochs_per_task=epochs_per_task,
        batch_size=batch_size, use_adam=False, verbose=True
    )
    
    print("\n" + "="*70)
    print("CONSTANT ADAM (Continual)")
    print("="*70)
    results['constant_adam'] = train_continual(
        tasks, device, lr=lr_adam, epochs_per_task=epochs_per_task,
        batch_size=batch_size, use_adam=True, verbose=True
    )
    
    # Joint training methods (upper bounds)
    print("\n" + "="*70)
    print("JOINT SGD")
    print("="*70)
    results['joint_sgd'] = train_joint(
        tasks, device, lr=lr_sgd, epochs=total_epochs_joint,
        batch_size=batch_size, use_adam=False
    )
    print(f"  Final avg accuracy: {results['joint_sgd'].final_avg_acc*100:.1f}%")
    
    print("\n" + "="*70)
    print("JOINT ADAM")
    print("="*70)
    results['joint_adam'] = train_joint(
        tasks, device, lr=lr_adam, epochs=total_epochs_joint,
        batch_size=batch_size, use_adam=True
    )
    print(f"  Final avg accuracy: {results['joint_adam'].final_avg_acc*100:.1f}%")
    
    # ========================================================================
    # Visualization
    # ========================================================================
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = {
        'constant_sgd': 'red',
        'constant_adam': 'purple',
        'joint_sgd': 'orange',
        'joint_adam': 'gold',
    }
    
    # Plot 1: Final task accuracies (single-head)
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.2
    
    for i, (method, result) in enumerate(results.items()):
        offset = (i - len(results)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in result.final_task_accs], width,
               label=f'{result.method_name} ({result.final_avg_acc*100:.1f}%)', 
               color=colors[method], alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Single-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 2: Final task accuracies (multi-head)
    ax = axes[0, 1]
    
    for i, (method, result) in enumerate(results.items()):
        offset = (i - len(results)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in result.final_task_accs_multihead], width,
               label=f'{result.method_name} ({result.final_avg_acc_multihead*100:.1f}%)', 
               color=colors[method], alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Multi-head / Task-aware Oracle)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 3: Forgetting curves for continual methods
    ax = axes[1, 0]
    task_colors = plt.cm.tab10(np.arange(5))
    
    # Plot forgetting curves for Constant SGD
    result_sgd = results['constant_sgd']
    for task_idx in range(5):
        x_vals = list(range(task_idx + 1, 6))
        accs = [result_sgd.task_accs_history[after_task][task_idx] 
                for after_task in range(task_idx, 5)]
        ax.plot(x_vals, [a*100 for a in accs], 'o-', color=task_colors[task_idx],
                label=f'T{task_idx+1} (SGD)' if task_idx == 0 else f'T{task_idx+1}',
                linewidth=2, markersize=6)
    
    # Plot forgetting curves for Constant Adam (dashed)
    result_adam = results['constant_adam']
    for task_idx in range(5):
        x_vals = list(range(task_idx + 1, 6))
        accs = [result_adam.task_accs_history[after_task][task_idx] 
                for after_task in range(task_idx, 5)]
        ax.plot(x_vals, [a*100 for a in accs], 's--', color=task_colors[task_idx],
                alpha=0.7, linewidth=2, markersize=5)
    
    # Add legend annotation
    ax.plot([], [], 'o-', color='gray', label='SGD (solid)')
    ax.plot([], [], 's--', color='gray', label='Adam (dashed)')
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Forgetting Curves: Per-task Accuracy Over Time')
    ax.legend(fontsize=7, ncol=2, loc='lower left')
    ax.set_ylim(0, 105)
    ax.set_xticks(range(1, 6))
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Summary comparison
    ax = axes[1, 1]
    method_names = ['Vanilla\nSGD', 'Vanilla\nAdam', 'No CL\nSGD', 'No CL\nAdam']
    method_keys = ['constant_sgd', 'constant_adam', 'joint_sgd', 'joint_adam']
    
    avg_accs_single = [results[k].final_avg_acc * 100 for k in method_keys]
    avg_accs_multi = [results[k].final_avg_acc_multihead * 100 for k in method_keys]
    bar_colors = [colors[k] for k in method_keys]
    
    x_methods = np.arange(len(method_names))
    bar_w = 0.35
    
    bars_single = ax.bar(
        x_methods - bar_w/2, avg_accs_single, bar_w,
        color=bar_colors, alpha=0.4, label='Single-head',
        hatch='///', edgecolor=bar_colors, linewidth=1.5,
    )
    bars_multi = ax.bar(
        x_methods + bar_w/2, avg_accs_multi, bar_w,
        color=bar_colors, alpha=0.8, label='Multi-head',
    )
    
    ax.set_xticks(x_methods)
    ax.set_xticklabels(method_names, fontsize=9)
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Summary: Method Comparison')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(fontsize=9, loc='lower left')
    
    # Add value labels on bars
    for bar, val in zip(bars_multi, avg_accs_multi):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('mnist_continual_baseline.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nVisualization saved to mnist_continual_baseline.png")
    
    # ========================================================================
    # Summary
    # ========================================================================
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print("\nSingle-head evaluation:")
    print(f"{'Method':<20} {'Avg Acc':<10} {'T1 Acc':<10} {'T5 Acc':<10}")
    print("-"*50)
    for key in method_keys:
        result = results[key]
        print(f"{result.method_name:<20} {result.final_avg_acc*100:<10.1f} "
              f"{result.final_task_accs[0]*100:<10.1f} "
              f"{result.final_task_accs[4]*100:<10.1f}")
    
    print("\nMulti-head evaluation (task-aware oracle):")
    print(f"{'Method':<20} {'Avg Acc':<10} {'T1 Acc':<10} {'T5 Acc':<10}")
    print("-"*50)
    for key in method_keys:
        result = results[key]
        print(f"{result.method_name:<20} {result.final_avg_acc_multihead*100:<10.1f} "
              f"{result.final_task_accs_multihead[0]*100:<10.1f} "
              f"{result.final_task_accs_multihead[4]*100:<10.1f}")
    
    print("\n" + "="*70)
    print("OBSERVATIONS")
    print("="*70)
    print("""
1. CATASTROPHIC FORGETTING:
   - Both Constant SGD and Constant Adam show severe forgetting on early tasks
   - Performance on Task 1 drops dramatically after training on later tasks
   - This is the core problem continual learning methods aim to solve

2. JOINT TRAINING (Upper Bounds):
   - Joint SGD and Joint Adam show what's achievable with all data available
   - These serve as upper bounds for continual learning methods
   - Any effective continual learning method should approach these accuracies

3. SGD vs ADAM:
   - Adam often achieves slightly better performance due to adaptive learning rates
   - However, both optimizers exhibit catastrophic forgetting in continual setting
   - The optimizer choice alone does not solve the continual learning problem

4. SINGLE-HEAD vs MULTI-HEAD:
   - Multi-head evaluation assumes task identity is known at test time
   - This removes inter-task interference in the output layer
   - The gap between single-head and multi-head reveals output interference effects
""")


if __name__ == "__main__":
    run_experiment()
