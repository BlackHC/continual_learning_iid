"""
Freeze Embeddings After Task 1 - Ablation Study

This experiment tests whether the adjusted LR formula works when embeddings
are frozen after the first task (as opposed to pre-training on all data).

Experimental Design:
1. Train full network on Task 1 (classes 0,1)
2. Freeze the backbone (embedding layers)
3. Continue training only the output layer on Tasks 2-5
4. Compare CE, BCE, BCE Task-Only, BCE Adjusted LR

Hypothesis: The adjusted LR formula should work better when embeddings are
frozen, since this matches the assumptions of the logistic regression derivation.

Key difference from frozen_embeddings_bce experiment:
- There, embeddings were pre-trained on ALL classes (joint training)
- Here, embeddings are only trained on Task 1 classes (0,1)
- This is a more realistic continual learning scenario
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, Subset, ConcatDataset, Dataset
    from torchvision import datasets, transforms
except ImportError:
    print("PyTorch and torchvision required. Install with:")
    print("  uv add torch torchvision")
    exit(1)

# Optional wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for the experiment."""
    # Training
    epochs_per_task: int = 2
    batch_size: int = 128
    lr: float = 0.01
    num_tasks: int = 5
    num_seeds: int = 3
    
    # Model
    hidden_sizes: list = field(default_factory=lambda: [400, 200])
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    
    # Logging
    use_wandb: bool = True
    wandb_project: str = "continual-learning"
    wandb_entity: Optional[str] = None


# =============================================================================
# Device Management
# =============================================================================

def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


# =============================================================================
# Models
# =============================================================================

class SimpleMLP(nn.Module):
    """Simple MLP with separate backbone and classifier."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        layers = []
        in_size = 784
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_size, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.backbone(x)
        return self.classifier(x)
    
    def freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True


class MLPWithLayerNorm(nn.Module):
    """MLP with LayerNorm and separate backbone/classifier."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        layers = []
        in_size = 784
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            in_size = h
        
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_size, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.backbone(x)
        return self.classifier(x)
    
    def freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True


# =============================================================================
# Data utilities
# =============================================================================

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


# =============================================================================
# Logistic regression LR formulas
# =============================================================================

def sigmoid(x):
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 
                    1 / (1 + np.exp(-x)), 
                    np.exp(x) / (1 + np.exp(x)))


def f_y0(theta):
    """Logistic potential for y=0 training: f(θ) = -θ + e^(-θ)"""
    return -theta + np.exp(np.clip(-theta, -50, 50))


def compute_lr_for_target_y0(theta_start: float, theta_target: float, n_steps: int) -> float:
    """Compute LR to reach theta_target from theta_start when training on y=0."""
    if n_steps == 0:
        return 0.0
    return (f_y0(theta_target) - f_y0(theta_start)) / n_steps


def compute_target_theta(n_pos: int, n_neg: int) -> float:
    """Compute optimal theta: θ* = log(n_pos / n_neg)"""
    if n_pos == 0:
        return -10.0
    if n_neg == 0:
        return 10.0
    return np.log(n_pos / n_neg)


# =============================================================================
# Training utilities
# =============================================================================

def train_epoch_ce(model, dataloader, optimizer, device):
    """Train for one epoch with CrossEntropy loss."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()


def train_epoch_bce(model, dataloader, optimizer, device, num_classes=10):
    """Train for one epoch with BCE loss."""
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y_onehot)
        loss.backward()
        optimizer.step()


def train_epoch_bce_task_only(model, dataloader, device, task_classes: list[int], 
                               lr: float, num_classes=10):
    """Train with BCE loss, only updating current task's class outputs."""
    model.train()
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        model.zero_grad()
        logits = model(x)
        
        # Only compute loss for task classes
        task_loss = 0
        for c in task_classes:
            task_loss += F.binary_cross_entropy_with_logits(
                logits[:, c], y_onehot[:, c], reduction='mean'
            )
        task_loss = task_loss / len(task_classes)
        
        task_loss.backward()
        
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param -= lr * param.grad


def train_epoch_bce_per_class_lr(model, dataloader, per_class_lr, device, num_classes=10):
    """Train with BCE loss using different LR per class (weighted loss approach)."""
    model.train()
    
    lr_tensor = torch.tensor(per_class_lr, device=device, dtype=torch.float32)
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        model.zero_grad()
        logits = model(x)
        
        # Compute per-class BCE losses
        per_class_losses = F.binary_cross_entropy_with_logits(
            logits, y_onehot, reduction='none'
        ).mean(dim=0)
        
        # Weight by per-class LR and sum
        weighted_loss = (per_class_losses * lr_tensor).sum()
        weighted_loss.backward()
        
        # Update with nominal LR = 1
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param -= param.grad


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


@torch.no_grad()
def get_class_logit_stats(model, dataloader, device, num_classes=10):
    """Get mean logit for each class."""
    model.eval()
    
    class_logits = [[] for _ in range(num_classes)]
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        
        for logit, label in zip(logits, y):
            class_logits[label.item()].append(logit[label.item()].item())
    
    stats = {}
    for c in range(num_classes):
        if class_logits[c]:
            stats[c] = {
                'mean': np.mean(class_logits[c]),
                'std': np.std(class_logits[c]),
            }
        else:
            stats[c] = {'mean': 0.0, 'std': 0.0}
    
    return stats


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


# =============================================================================
# Continual Learning Methods (with freeze after task 1)
# =============================================================================

def train_freeze_after_task1_ce(tasks, device, config, model_class, seed=0) -> dict:
    """Train with CE, freezing backbone after task 1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = model_class(hidden_sizes=config.hidden_sizes).to(device)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
        
        # After task 1, freeze backbone
        if task_idx == 1:
            model.freeze_backbone()
            print(f"    [Backbone frozen after task 1]")
        
        # Only optimize trainable parameters
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.SGD(trainable_params, lr=config.lr)
        
        for _ in range(config.epochs_per_task):
            train_epoch_ce(model, train_loader, optimizer, device)
        
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
    
    return {
        'task_accs_history': task_accs_history,
        'task_accs_history_multihead': task_accs_history_multihead,
    }


def train_freeze_after_task1_bce(tasks, device, config, model_class, seed=0) -> dict:
    """Train with BCE, freezing backbone after task 1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = model_class(hidden_sizes=config.hidden_sizes).to(device)
    
    task_accs_history = []
    task_accs_history_multihead = []
    class_stats_history = []
    
    all_data = ConcatDataset([task.train for task in tasks])
    all_loader = DataLoader(all_data, batch_size=config.batch_size, shuffle=False)
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
        
        if task_idx == 1:
            model.freeze_backbone()
            print(f"    [Backbone frozen after task 1]")
        
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.SGD(trainable_params, lr=config.lr)
        
        for _ in range(config.epochs_per_task):
            train_epoch_bce(model, train_loader, optimizer, device)
        
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        stats = get_class_logit_stats(model, all_loader, device)
        
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        class_stats_history.append(stats)
    
    return {
        'task_accs_history': task_accs_history,
        'task_accs_history_multihead': task_accs_history_multihead,
        'class_stats_history': class_stats_history,
    }


def train_freeze_after_task1_bce_task_only(tasks, device, config, model_class, seed=0) -> dict:
    """Train with BCE Task-Only, freezing backbone after task 1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = model_class(hidden_sizes=config.hidden_sizes).to(device)
    
    task_accs_history = []
    task_accs_history_multihead = []
    class_stats_history = []
    
    all_data = ConcatDataset([task.train for task in tasks])
    all_loader = DataLoader(all_data, batch_size=config.batch_size, shuffle=False)
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
        
        if task_idx == 1:
            model.freeze_backbone()
            print(f"    [Backbone frozen after task 1]")
        
        for _ in range(config.epochs_per_task):
            train_epoch_bce_task_only(model, train_loader, device, task.classes, config.lr)
        
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        stats = get_class_logit_stats(model, all_loader, device)
        
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        class_stats_history.append(stats)
    
    return {
        'task_accs_history': task_accs_history,
        'task_accs_history_multihead': task_accs_history_multihead,
        'class_stats_history': class_stats_history,
    }


def train_freeze_after_task1_bce_adjusted_lr(tasks, device, config, model_class, seed=0) -> dict:
    """Train with BCE Adjusted LR, freezing backbone after task 1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = model_class(hidden_sizes=config.hidden_sizes).to(device)
    
    # Track class statistics
    class_pos_count = np.zeros(10)
    class_neg_count = np.zeros(10)
    classes_seen = set()
    
    task_accs_history = []
    task_accs_history_multihead = []
    class_stats_history = []
    per_class_lrs_history = []
    
    all_data = ConcatDataset([task.train for task in tasks])
    all_loader = DataLoader(all_data, batch_size=config.batch_size, shuffle=False)
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
        task_samples = len(task.train)
        task_classes = set(task.classes)
        
        if task_idx == 1:
            model.freeze_backbone()
            print(f"    [Backbone frozen after task 1]")
        
        # Update counts
        samples_per_class_in_task = task_samples // len(task_classes)
        for c in range(10):
            if c in task_classes:
                class_pos_count[c] += samples_per_class_in_task
                class_neg_count[c] += task_samples - samples_per_class_in_task
            else:
                class_neg_count[c] += task_samples
        
        classes_seen.update(task_classes)
        
        # Compute per-class LR
        per_class_lr = np.ones(10) * config.lr
        n_batches = len(train_loader) * config.epochs_per_task
        
        for c in range(10):
            if c in task_classes:
                per_class_lr[c] = config.lr
            elif c not in classes_seen:
                per_class_lr[c] = 0.0
            else:
                # Old classes: compute adjusted LR
                with torch.no_grad():
                    theta_start = model.classifier.bias[c].item()
                
                total_pos = class_pos_count[c]
                total_neg = class_neg_count[c]
                
                if total_pos > 0 and total_neg > 0:
                    theta_target = compute_target_theta(total_pos, total_neg)
                elif total_pos > 0:
                    theta_target = 5.0
                else:
                    theta_target = -5.0
                
                lr_needed = compute_lr_for_target_y0(theta_start, theta_target, n_batches)
                
                if lr_needed > 0:
                    per_class_lr[c] = min(lr_needed, config.lr * 2)
                else:
                    per_class_lr[c] = config.lr * 0.01
        
        per_class_lrs_history.append(per_class_lr.copy())
        
        for _ in range(config.epochs_per_task):
            train_epoch_bce_per_class_lr(model, train_loader, per_class_lr, device)
        
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        stats = get_class_logit_stats(model, all_loader, device)
        
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        class_stats_history.append(stats)
    
    return {
        'task_accs_history': task_accs_history,
        'task_accs_history_multihead': task_accs_history_multihead,
        'class_stats_history': class_stats_history,
        'per_class_lrs_history': per_class_lrs_history,
    }


def train_no_freeze_ce(tasks, device, config, model_class, seed=0) -> dict:
    """Train with CE, NO freezing (baseline)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = model_class(hidden_sizes=config.hidden_sizes).to(device)
    optimizer = optim.SGD(model.parameters(), lr=config.lr)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
        
        for _ in range(config.epochs_per_task):
            train_epoch_ce(model, train_loader, optimizer, device)
        
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
    
    return {
        'task_accs_history': task_accs_history,
        'task_accs_history_multihead': task_accs_history_multihead,
    }


def train_joint(tasks, device, config, model_class, seed=0):
    """Train jointly on all tasks (upper bound)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = model_class(hidden_sizes=config.hidden_sizes).to(device)
    optimizer = optim.SGD(model.parameters(), lr=config.lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=config.batch_size, shuffle=True)
    
    total_epochs = config.epochs_per_task * config.num_tasks
    
    for _ in range(total_epochs):
        train_epoch_ce(model, train_loader, optimizer, device)
    
    task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
    task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
    
    return {
        'final': task_accs,
        'final_multi': task_accs_multi,
    }


# =============================================================================
# Visualization
# =============================================================================

def visualize_results(results, tasks, output_dir):
    """Create and save visualization plots."""
    experiment_basename = Path(__file__).stem
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Colors
    colors = {
        'No Freeze CE': '#888888',
        'Freeze CE': '#1f77b4',
        'Freeze BCE': '#ff7f0e',
        'Freeze BCE Task-Only': '#2ca02c',
        'Freeze BCE Adjusted LR': '#d62728',
        'Joint': '#9467bd',
    }
    
    # Plot 1: Single-head accuracy comparison
    ax = axes[0, 0]
    methods = list(colors.keys())
    
    x = np.arange(len(methods))
    means = []
    stds = []
    
    for method in methods:
        if method in results:
            if method == 'Joint':
                accs = [np.mean(r['final']) * 100 for r in results[method]]
            else:
                accs = [np.mean(r['task_accs_history'][-1]) * 100 for r in results[method]]
            means.append(np.mean(accs))
            stds.append(np.std(accs))
        else:
            means.append(0)
            stds.append(0)
    
    bars = ax.bar(x, means, yerr=stds, capsize=3, 
                  color=[colors[m] for m in methods], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' ', '\n') for m in methods], fontsize=8)
    ax.set_ylabel('Single-head Accuracy (%)')
    ax.set_title('Method Comparison: Single-head Accuracy')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, means):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8)
    
    # Plot 2: Multi-head accuracy comparison
    ax = axes[0, 1]
    means = []
    stds = []
    
    for method in methods:
        if method in results:
            if method == 'Joint':
                accs = [np.mean(r['final_multi']) * 100 for r in results[method]]
            else:
                accs = [np.mean(r['task_accs_history_multihead'][-1]) * 100 for r in results[method]]
            means.append(np.mean(accs))
            stds.append(np.std(accs))
        else:
            means.append(0)
            stds.append(0)
    
    bars = ax.bar(x, means, yerr=stds, capsize=3,
                  color=[colors[m] for m in methods], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' ', '\n') for m in methods], fontsize=8)
    ax.set_ylabel('Multi-head Accuracy (%)')
    ax.set_title('Method Comparison: Multi-head Accuracy')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, means):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8)
    
    # Plot 3: Per-task final accuracies for best method
    ax = axes[0, 2]
    task_colors = plt.cm.tab10(np.arange(5))
    
    for method in ['Freeze BCE Adjusted LR', 'Freeze BCE Task-Only', 'Freeze CE']:
        if method in results and len(results[method]) > 0:
            final_accs = np.mean([r['task_accs_history'][-1] for r in results[method]], axis=0)
            ax.bar(np.arange(5) + 0.2 * list(colors.keys()).index(method), 
                   final_accs * 100, 0.2, label=method.replace('Freeze ', ''), 
                   color=colors[method], alpha=0.8)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Final Accuracy (%)')
    ax.set_title('Per-Task Final Accuracies (Freeze methods)')
    ax.set_xticks(np.arange(5) + 0.2)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Forgetting curves for Freeze BCE Adjusted LR
    ax = axes[1, 0]
    
    method = 'Freeze BCE Adjusted LR'
    if method in results and len(results[method]) > 0:
        # Use best seed
        final_accs = [np.mean(r['task_accs_history'][-1]) for r in results[method]]
        best_idx = np.argmax(final_accs)
        result = results[method][best_idx]
        
        for task_idx in range(5):
            x_vals = []
            accs = []
            for after_task in range(task_idx, 5):
                x_vals.append(after_task + 1)
                accs.append(result['task_accs_history'][after_task][task_idx])
            ax.plot(x_vals, [a*100 for a in accs], 'o-', color=task_colors[task_idx],
                   label=f'T{task_idx+1}', linewidth=2, markersize=6)
    
    ax.axvline(x=1.5, color='red', linestyle='--', alpha=0.5, label='Freeze point')
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Freeze BCE Adjusted LR: Forgetting Curves')
    ax.legend(fontsize=8, loc='lower left')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Class logit evolution
    ax = axes[1, 1]
    class_colors = plt.cm.tab10(np.arange(10))
    
    if method in results and len(results[method]) > 0 and 'class_stats_history' in results[method][best_idx]:
        result = results[method][best_idx]
        for c in range(10):
            logits = [result['class_stats_history'][t][c]['mean'] for t in range(5)]
            ax.plot(range(1, 6), logits, 'o-', color=class_colors[c],
                    label=f'Class {c}', linewidth=2, markersize=4)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(x=1.5, color='red', linestyle='--', alpha=0.5)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Mean Class Logit')
    ax.set_title('Freeze BCE Adjusted LR: Logit Evolution')
    ax.legend(fontsize=7, ncol=2, loc='lower left')
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Summary text
    ax = axes[1, 2]
    ax.axis('off')
    
    summary_lines = [
        "FREEZE AFTER TASK 1 - ABLATION STUDY\n",
        "-" * 45 + "\n\n",
        "Hypothesis: Adjusted LR formula should work\n",
        "better when backbone is frozen (matches the\n",
        "logistic regression assumptions).\n\n",
        f"{'Method':<25} {'Single':<10} {'Multi':<10}\n",
        "-" * 45 + "\n",
    ]
    
    for method in methods:
        if method in results:
            if method == 'Joint':
                single = np.mean([np.mean(r['final']) * 100 for r in results[method]])
                multi = np.mean([np.mean(r['final_multi']) * 100 for r in results[method]])
            else:
                single = np.mean([np.mean(r['task_accs_history'][-1]) * 100 for r in results[method]])
                multi = np.mean([np.mean(r['task_accs_history_multihead'][-1]) * 100 for r in results[method]])
            summary_lines.append(f"{method:<25} {single:>6.1f}%   {multi:>6.1f}%\n")
    
    ax.text(0.05, 0.95, ''.join(summary_lines), transform=ax.transAxes,
            fontsize=10, family='monospace', verticalalignment='top')
    
    plt.tight_layout()
    plot_path = output_dir / f'{experiment_basename}_results.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    
    return {'results': plot_path}


# =============================================================================
# Main Experiment
# =============================================================================

def run_experiment(config: Optional[ExperimentConfig] = None):
    """Run the complete experiment."""
    if config is None:
        config = ExperimentConfig()
    
    config.output_dir = Path(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    device = get_device()
    print(f"Using device: {device}")
    
    # Initialize wandb
    wandb_run = None
    if config.use_wandb and WANDB_AVAILABLE:
        wandb_run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            tags=['freeze_after_task1', 'ablation', 'continual_learning'],
            config={
                'epochs_per_task': config.epochs_per_task,
                'batch_size': config.batch_size,
                'lr': config.lr,
                'num_tasks': config.num_tasks,
                'num_seeds': config.num_seeds,
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    # Create tasks
    print("\nCreating Split MNIST tasks...")
    tasks = create_tasks(num_tasks=config.num_tasks)
    for i, task in enumerate(tasks):
        print(f"  Task {i+1}: classes {task.classes}, {len(task.train)} train, {len(task.test)} test")
    
    results = {}
    
    # Methods to run
    methods = [
        ('No Freeze CE', train_no_freeze_ce),
        ('Freeze CE', train_freeze_after_task1_ce),
        ('Freeze BCE', train_freeze_after_task1_bce),
        ('Freeze BCE Task-Only', train_freeze_after_task1_bce_task_only),
        ('Freeze BCE Adjusted LR', train_freeze_after_task1_bce_adjusted_lr),
    ]
    
    # Use SimpleMLP for this ablation
    model_class = SimpleMLP
    
    for method_name, train_fn in methods:
        print(f"\n{'='*70}")
        print(f"Method: {method_name}")
        print('='*70)
        
        results[method_name] = []
        for seed in range(config.num_seeds):
            result = train_fn(tasks, device, config, model_class, seed=seed)
            results[method_name].append(result)
            
            final_acc = np.mean(result['task_accs_history'][-1])
            final_multi = np.mean(result['task_accs_history_multihead'][-1])
            print(f"  Seed {seed}: Single={final_acc*100:.1f}%, Multi={final_multi*100:.1f}%")
    
    # Joint training (upper bound)
    print(f"\n{'='*70}")
    print("Method: Joint Training (Upper Bound)")
    print('='*70)
    
    results['Joint'] = []
    for seed in range(config.num_seeds):
        result = train_joint(tasks, device, config, model_class, seed=seed)
        results['Joint'].append(result)
        print(f"  Seed {seed}: {np.mean(result['final'])*100:.1f}%")
    
    # Visualization
    plot_paths = visualize_results(results, tasks, config.output_dir)
    
    # Upload to wandb
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({name: wandb.Image(str(path))})
        wandb_run.finish()
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY: Freeze After Task 1 Ablation")
    print("="*70)
    
    print(f"\n{'Method':<30} {'Single-head':<15} {'Multi-head':<15}")
    print("-"*60)
    
    for method_name in ['No Freeze CE', 'Freeze CE', 'Freeze BCE', 
                         'Freeze BCE Task-Only', 'Freeze BCE Adjusted LR', 'Joint']:
        if method_name in results:
            if method_name == 'Joint':
                single_accs = [np.mean(r['final']) * 100 for r in results[method_name]]
                multi_accs = [np.mean(r['final_multi']) * 100 for r in results[method_name]]
            else:
                single_accs = [np.mean(r['task_accs_history'][-1]) * 100 for r in results[method_name]]
                multi_accs = [np.mean(r['task_accs_history_multihead'][-1]) * 100 for r in results[method_name]]
            print(f"{method_name:<30} {np.mean(single_accs):5.1f}±{np.std(single_accs):4.1f}%  "
                  f"{np.mean(multi_accs):5.1f}±{np.std(multi_accs):4.1f}%")
    
    print("\n" + "="*70)
    print("KEY QUESTIONS")
    print("="*70)
    print("""
1. Does freezing after task 1 help compared to no freeze?
   → Compare 'No Freeze CE' vs 'Freeze CE'

2. Does BCE Adjusted LR work better when backbone is frozen?
   → Compare 'Freeze BCE Adjusted LR' vs 'Freeze BCE'

3. Is Task-Only still better than Adjusted LR even with frozen backbone?
   → Compare 'Freeze BCE Task-Only' vs 'Freeze BCE Adjusted LR'

4. How much does freezing hurt compared to joint training?
   → Compare 'Freeze' methods vs 'Joint'
""")
    
    # Clear device cache
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    return results


if __name__ == "__main__":
    results = run_experiment()

