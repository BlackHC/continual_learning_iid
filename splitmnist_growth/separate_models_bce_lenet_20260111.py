"""
Separate Models per Task: BCE-based Learning with LeNet

This experiment trains a completely separate model for each task in Split MNIST.
Instead of continual learning (one model learning sequentially), we train 5
independent models, each learning just 2 classes.

This establishes an upper bound for per-task performance and explores
model growth as an alternative to overcoming catastrophic forgetting.

Key aspects:
- 5 separate LeNet models, one per task
- Each model has 10 output classes (standard architecture)
- Each model is trained only on its 2 assigned classes
- BCE loss for training
- Baseline: one model trained on all data (joint training)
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

from tqdm import tqdm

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
    """Configuration for the separate models experiment."""
    # Training
    epochs_per_task: int = 4
    batch_size: int = 128
    lr_sgd: float = 0.1  # Higher LR for SGD with BCE
    lr_adam: float = 0.001
    num_tasks: int = 5
    num_seeds: int = 3
    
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
# Model
# =============================================================================

class LeNet(nn.Module):
    """
    LeNet-5 architecture adapted for MNIST.
    
    Classic convolutional architecture from LeCun et al.
    Input: 1x28x28 -> Output: num_classes logits
    """
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure 4D input [batch, channels, height, width]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
        
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Get embeddings from the penultimate layer (fc2)."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
        
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x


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
# Training utilities
# =============================================================================

def train_epoch_bce(model, dataloader, optimizer, device, num_classes=10):
    """Train for one epoch with BCE loss."""
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y_onehot)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


def train_epoch_bce_task_only(model, dataloader, optimizer, device, task_classes: list[int], num_classes=10):
    """Train for one epoch with BCE loss, but ONLY on the task's classes."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        optimizer.zero_grad()
        logits = model(x)
        
        logits_masked = logits[:, task_classes]
        targets_masked = y_onehot[:, task_classes]
        
        loss = F.binary_cross_entropy_with_logits(logits_masked, targets_masked)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate model accuracy using argmax over all classes."""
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
    """Evaluate task-aware (multi-head) accuracy - only consider task's classes."""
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


# =============================================================================
# Training Methods
# =============================================================================

@dataclass
class SeparateModelsResult:
    """Results from training separate models per task."""
    models: list[nn.Module]
    task_accs_single: list[float]  # Single-head accuracy for each task's model on its task
    task_accs_multi: list[float]   # Multi-head accuracy for each task's model on its task
    avg_acc_single: float
    avg_acc_multi: float
    method_name: str


def train_separate_models(
    tasks,
    device,
    lr: float,
    epochs_per_task: int,
    batch_size: int,
    use_adam: bool = False,
    bce_task_only: bool = False,
    verbose: bool = True,
) -> SeparateModelsResult:
    """Train a completely separate model for each task."""
    if bce_task_only:
        loss_type = "BCE-TaskOnly"
    else:
        loss_type = "BCE"
    opt_type = "Adam" if use_adam else "SGD"
    method_name = f"Separate {loss_type} + {opt_type}"
    
    models = []
    task_accs_single = []
    task_accs_multi = []
    
    for task_idx, task in enumerate(tasks):
        if verbose:
            print(f"\n  Training new model for Task {task_idx + 1} (classes {task.classes})...")
        
        # Create a fresh model for this task
        model = LeNet().to(device)
        
        if use_adam:
            optimizer = optim.Adam(model.parameters(), lr=lr)
        else:
            optimizer = optim.SGD(model.parameters(), lr=lr)
        
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(task.test, batch_size=batch_size, shuffle=False)
        
        # Train for specified epochs
        for epoch in range(epochs_per_task):
            if bce_task_only:
                loss, train_acc = train_epoch_bce_task_only(model, train_loader, optimizer, device, task.classes)
            else:
                loss, train_acc = train_epoch_bce(model, train_loader, optimizer, device)
            
            if verbose and (epoch + 1) % max(1, epochs_per_task // 2) == 0:
                print(f"    Epoch {epoch + 1}/{epochs_per_task}: loss={loss:.4f}, train_acc={train_acc*100:.1f}%")
        
        # Evaluate this model on its own task
        acc_single = evaluate(model, test_loader, device)
        acc_multi = evaluate_multihead(model, test_loader, device, task.classes)
        
        if verbose:
            print(f"    → Task {task_idx + 1} accuracy: single-head={acc_single*100:.1f}%, multi-head={acc_multi*100:.1f}%")
        
        models.append(model)
        task_accs_single.append(acc_single)
        task_accs_multi.append(acc_multi)
    
    return SeparateModelsResult(
        models=models,
        task_accs_single=task_accs_single,
        task_accs_multi=task_accs_multi,
        avg_acc_single=np.mean(task_accs_single),
        avg_acc_multi=np.mean(task_accs_multi),
        method_name=method_name,
    )


@dataclass
class JointResult:
    """Results from joint training (one model on all data)."""
    model: nn.Module
    task_accs_single: list[float]
    task_accs_multi: list[float]
    avg_acc_single: float
    avg_acc_multi: float
    method_name: str


def train_joint(
    tasks,
    device,
    lr: float,
    epochs: int,
    batch_size: int,
    use_adam: bool = False,
) -> JointResult:
    """Train jointly on all tasks (one model on all data)."""
    opt_type = "Adam" if use_adam else "SGD"
    method_name = f"Joint BCE + {opt_type}"
    
    model = LeNet().to(device)
    
    if use_adam:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
    
    for epoch in tqdm(range(epochs), desc=method_name):
        train_epoch_bce(model, train_loader, optimizer, device)
    
    task_accs_single = evaluate_all_tasks(model, tasks, device, batch_size)
    task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, batch_size)
    
    return JointResult(
        model=model,
        task_accs_single=task_accs_single,
        task_accs_multi=task_accs_multi,
        avg_acc_single=np.mean(task_accs_single),
        avg_acc_multi=np.mean(task_accs_multi),
        method_name=method_name,
    )


@dataclass
class ContinualResult:
    """Results from continual learning (for comparison)."""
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
    bce_task_only: bool = False,
    verbose: bool = True,
) -> ContinualResult:
    """Train continually (one model, sequential tasks) for comparison."""
    if bce_task_only:
        loss_type = "BCE-TaskOnly"
    else:
        loss_type = "BCE"
    opt_type = "Adam" if use_adam else "SGD"
    method_name = f"Continual {loss_type} + {opt_type}"
    
    model = LeNet().to(device)
    
    if use_adam:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        if verbose:
            print(f"  Task {task_idx + 1}: Training continually...")
        
        for epoch in range(epochs_per_task):
            if bce_task_only:
                train_epoch_bce_task_only(model, train_loader, optimizer, device, task.classes)
            else:
                train_epoch_bce(model, train_loader, optimizer, device)
        
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
        if verbose:
            accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
            print(f"    → {accs_str}")
    
    return ContinualResult(
        task_accs_history=task_accs_history,
        task_accs_history_multihead=task_accs_history_multihead,
        final_task_accs=task_accs_history[-1],
        final_avg_acc=np.mean(task_accs_history[-1]),
        final_task_accs_multihead=task_accs_history_multihead[-1],
        final_avg_acc_multihead=np.mean(task_accs_history_multihead[-1]),
        method_name=method_name,
    )


# =============================================================================
# Ensemble Evaluation
# =============================================================================

@torch.no_grad()
def evaluate_ensemble(models: list[nn.Module], tasks, device, batch_size=256):
    """
    Evaluate ensemble of separate models.
    
    For each input, we query all models and take the prediction from the model
    with the highest confidence (max logit).
    """
    for m in models:
        m.eval()
    
    # Combine all test data
    all_test = ConcatDataset([task.test for task in tasks])
    test_loader = DataLoader(all_test, batch_size=batch_size, shuffle=False)
    
    correct = 0
    total = 0
    
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        
        # Get logits from all models
        all_logits = torch.stack([model(x) for model in models], dim=0)  # [num_models, batch, 10]
        
        # Max pooling across models (take max logit for each class across all models)
        ensemble_logits, _ = all_logits.max(dim=0)  # [batch, 10]
        
        preds = ensemble_logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    
    return correct / total


@torch.no_grad()
def evaluate_oracle_ensemble(models: list[nn.Module], tasks, device, batch_size=256):
    """
    Oracle ensemble evaluation.
    
    For each input, use the model that was trained on that input's task.
    This is the upper bound for what the separate models can achieve.
    """
    for m in models:
        m.eval()
    
    total_correct = 0
    total = 0
    
    for task_idx, task in enumerate(tasks):
        test_loader = DataLoader(task.test, batch_size=batch_size, shuffle=False)
        model = models[task_idx]
        
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total += x.size(0)
    
    return total_correct / total


# =============================================================================
# Visualization
# =============================================================================

def visualize_results(results, tasks, output_dir, num_seeds):
    """Create and save visualization plots."""
    experiment_basename = Path(__file__).stem
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Separate Models vs Joint vs Continual (BCE + LeNet)', fontsize=14, fontweight='bold')
    
    colors = {
        'sep_sgd': '#e41a1c',
        'sep_adam': '#377eb8',
        'sep_task_sgd': '#ff7f00',
        'sep_task_adam': '#984ea3',
        'joint_sgd': '#4daf4a',
        'joint_adam': '#a65628',
        'cont_sgd': '#f781bf',
        'cont_adam': '#999999',
    }
    
    labels = {
        'sep_sgd': 'Separate BCE+SGD',
        'sep_adam': 'Separate BCE+Adam',
        'sep_task_sgd': 'Sep. BCE-Task+SGD',
        'sep_task_adam': 'Sep. BCE-Task+Adam',
        'joint_sgd': 'Joint BCE+SGD',
        'joint_adam': 'Joint BCE+Adam',
        'cont_sgd': 'Continual BCE+SGD',
        'cont_adam': 'Continual BCE+Adam',
    }
    
    all_methods = list(colors.keys())
    sep_methods = ['sep_sgd', 'sep_adam', 'sep_task_sgd', 'sep_task_adam']
    
    # Plot 1: Per-task accuracies for separate models (single-head)
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.2
    
    for i, method in enumerate(sep_methods):
        offset = (i - len(sep_methods)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in results[method]['task_accs_single']], width,
               label=f'{labels[method]} ({results[method]["avg_single"]*100:.1f}%)', 
               color=colors[method], alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Separate Models: Per-Task Accuracy (Single-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 2: Per-task accuracies (multi-head / task-aware)
    ax = axes[0, 1]
    
    for i, method in enumerate(sep_methods):
        offset = (i - len(sep_methods)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in results[method]['task_accs_multi']], width,
               label=f'{labels[method]} ({results[method]["avg_multi"]*100:.1f}%)', 
               color=colors[method], alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Separate Models: Per-Task Accuracy (Multi-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 3: Overall comparison (average accuracies)
    ax = axes[0, 2]
    method_names = [labels[m].replace(' BCE', '\nBCE').replace(' Sep', '\nSep') for m in all_methods]
    avgs_single = [results[m]['avg_single']*100 for m in all_methods]
    avgs_multi = [results[m]['avg_multi']*100 for m in all_methods]
    stds_single = [results[m].get('avg_single_std', 0)*100 for m in all_methods]
    stds_multi = [results[m].get('avg_multi_std', 0)*100 for m in all_methods]
    bar_colors = [colors[m] for m in all_methods]
    
    x_m = np.arange(len(all_methods))
    ax.bar(x_m - 0.2, avgs_single, 0.35, yerr=stds_single, capsize=3,
           color=bar_colors, alpha=0.4, label='Single-head', hatch='///')
    bars = ax.bar(x_m + 0.2, avgs_multi, 0.35, yerr=stds_multi, capsize=3,
                  color=bar_colors, alpha=0.8, label='Multi-head')
    
    ax.set_xticks(x_m)
    ax.set_xticklabels(method_names, fontsize=6)
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title(f'Summary (mean ± std over {num_seeds} seeds)')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, avgs_multi):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=6)
    
    # Plot 4: Ensemble vs Oracle evaluation
    ax = axes[1, 0]
    ensemble_methods = ['sep_adam', 'sep_task_adam']
    width_ens = 0.25
    
    for i, method in enumerate(ensemble_methods):
        offset = (i - len(ensemble_methods)/2 + 0.5) * width_ens
        ensemble_acc = results[method].get('ensemble_acc', 0) * 100
        oracle_acc = results[method].get('oracle_acc', 0) * 100
        ax.bar([0 + offset, 1 + offset], [ensemble_acc, oracle_acc], width_ens,
               label=labels[method], color=colors[method], alpha=0.7)
    
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Max-Pool Ensemble\n(no task ID)', 'Oracle Ensemble\n(task ID known)'])
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Ensemble Evaluation of Separate Models')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 5: Continual learning forgetting curves (for comparison)
    ax = axes[1, 1]
    task_colors = plt.cm.tab10(np.arange(5))
    
    if 'history' in results['cont_adam']:
        history = results['cont_adam']['history']
        for task_idx in range(5):
            x_vals = list(range(task_idx + 1, 6))
            accs = [history[after_task][task_idx] 
                    for after_task in range(task_idx, 5)]
            ax.plot(x_vals, [a*100 for a in accs], 'o-', color=task_colors[task_idx],
                    label=f'T{task_idx+1}', linewidth=2, markersize=6)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Continual Learning Forgetting Curves')
    ax.legend(fontsize=8, ncol=2, loc='lower left')
    ax.set_ylim(0, 105)
    ax.set_xticks(range(1, 6))
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Model capacity comparison
    ax = axes[1, 2]
    
    # Compare total parameters
    single_model_params = sum(p.numel() for p in LeNet().parameters())
    
    methods_cap = ['Separate (5 models)', 'Joint (1 model)', 'Continual (1 model)']
    params = [single_model_params * 5 / 1000, single_model_params / 1000, single_model_params / 1000]
    accs_cap = [
        results['sep_adam']['avg_multi'] * 100,
        results['joint_adam']['avg_multi'] * 100,
        results['cont_adam']['final_acc_multi'] * 100,
    ]
    
    x_cap = np.arange(len(methods_cap))
    ax2 = ax.twinx()
    
    bars1 = ax.bar(x_cap - 0.15, params, 0.3, color='steelblue', alpha=0.7, label='Parameters (K)')
    bars2 = ax2.bar(x_cap + 0.15, accs_cap, 0.3, color='coral', alpha=0.7, label='Accuracy (%)')
    
    ax.set_xticks(x_cap)
    ax.set_xticklabels(methods_cap, fontsize=9)
    ax.set_ylabel('Parameters (K)', color='steelblue')
    ax2.set_ylabel('Accuracy (%)', color='coral')
    ax.set_title('Capacity vs Accuracy Trade-off')
    ax2.set_ylim(0, 105)
    
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)
    
    for bar, val in zip(bars1, params):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.0f}K', ha='center', va='bottom', fontsize=8, color='steelblue')
    for bar, val in zip(bars2, accs_cap):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=8, color='coral')
    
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
    
    wandb_run = None
    if config.use_wandb and WANDB_AVAILABLE:
        wandb_run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            tags=['separate_models', 'splitmnist', 'lenet', 'bce', 'model_growth'],
            config={
                'epochs_per_task': config.epochs_per_task,
                'batch_size': config.batch_size,
                'lr_sgd': config.lr_sgd,
                'lr_adam': config.lr_adam,
                'num_tasks': config.num_tasks,
                'num_seeds': config.num_seeds,
                'model': 'LeNet',
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    print("\n" + "="*70)
    print("SEPARATE MODELS vs JOINT vs CONTINUAL (BCE + LeNet)")
    print("="*70)
    
    print("\nCreating Split MNIST tasks...")
    tasks = create_tasks(num_tasks=config.num_tasks)
    for i, task in enumerate(tasks):
        print(f"  Task {i + 1}: classes {task.classes}, {len(task.train)} train, {len(task.test)} test")
    
    total_epochs_joint = config.epochs_per_task * config.num_tasks
    
    all_results = {
        'sep_sgd': [],
        'sep_adam': [],
        'sep_task_sgd': [],
        'sep_task_adam': [],
        'joint_sgd': [],
        'joint_adam': [],
        'cont_sgd': [],
        'cont_adam': [],
    }
    
    for seed in range(config.num_seeds):
        print(f"\n{'#'*70}")
        print(f"# SEED {seed + 1}/{config.num_seeds}")
        print(f"{'#'*70}")
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        tasks = create_tasks(config.num_tasks)
        
        # === SEPARATE MODELS ===
        print("\n" + "="*60)
        print("SEPARATE MODELS: BCE + SGD")
        print("="*60)
        result = train_separate_models(
            tasks, device, lr=config.lr_sgd, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_adam=False, bce_task_only=False, verbose=True
        )
        ensemble_acc = evaluate_ensemble(result.models, tasks, device)
        oracle_acc = evaluate_oracle_ensemble(result.models, tasks, device)
        print(f"  → Ensemble: {ensemble_acc*100:.1f}%, Oracle: {oracle_acc*100:.1f}%")
        all_results['sep_sgd'].append({
            'task_accs_single': result.task_accs_single,
            'task_accs_multi': result.task_accs_multi,
            'avg_single': result.avg_acc_single,
            'avg_multi': result.avg_acc_multi,
            'ensemble_acc': ensemble_acc,
            'oracle_acc': oracle_acc,
        })
        
        print("\n" + "="*60)
        print("SEPARATE MODELS: BCE + ADAM")
        print("="*60)
        result = train_separate_models(
            tasks, device, lr=config.lr_adam, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_adam=True, bce_task_only=False, verbose=True
        )
        ensemble_acc = evaluate_ensemble(result.models, tasks, device)
        oracle_acc = evaluate_oracle_ensemble(result.models, tasks, device)
        print(f"  → Ensemble: {ensemble_acc*100:.1f}%, Oracle: {oracle_acc*100:.1f}%")
        all_results['sep_adam'].append({
            'task_accs_single': result.task_accs_single,
            'task_accs_multi': result.task_accs_multi,
            'avg_single': result.avg_acc_single,
            'avg_multi': result.avg_acc_multi,
            'ensemble_acc': ensemble_acc,
            'oracle_acc': oracle_acc,
        })
        
        print("\n" + "="*60)
        print("SEPARATE MODELS: BCE-TASK + SGD")
        print("="*60)
        result = train_separate_models(
            tasks, device, lr=config.lr_sgd, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_adam=False, bce_task_only=True, verbose=True
        )
        ensemble_acc = evaluate_ensemble(result.models, tasks, device)
        oracle_acc = evaluate_oracle_ensemble(result.models, tasks, device)
        print(f"  → Ensemble: {ensemble_acc*100:.1f}%, Oracle: {oracle_acc*100:.1f}%")
        all_results['sep_task_sgd'].append({
            'task_accs_single': result.task_accs_single,
            'task_accs_multi': result.task_accs_multi,
            'avg_single': result.avg_acc_single,
            'avg_multi': result.avg_acc_multi,
            'ensemble_acc': ensemble_acc,
            'oracle_acc': oracle_acc,
        })
        
        print("\n" + "="*60)
        print("SEPARATE MODELS: BCE-TASK + ADAM")
        print("="*60)
        result = train_separate_models(
            tasks, device, lr=config.lr_adam, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_adam=True, bce_task_only=True, verbose=True
        )
        ensemble_acc = evaluate_ensemble(result.models, tasks, device)
        oracle_acc = evaluate_oracle_ensemble(result.models, tasks, device)
        print(f"  → Ensemble: {ensemble_acc*100:.1f}%, Oracle: {oracle_acc*100:.1f}%")
        all_results['sep_task_adam'].append({
            'task_accs_single': result.task_accs_single,
            'task_accs_multi': result.task_accs_multi,
            'avg_single': result.avg_acc_single,
            'avg_multi': result.avg_acc_multi,
            'ensemble_acc': ensemble_acc,
            'oracle_acc': oracle_acc,
        })
        
        # === JOINT TRAINING ===
        print("\n" + "="*60)
        print("JOINT TRAINING: BCE + SGD")
        print("="*60)
        result = train_joint(
            tasks, device, lr=config.lr_sgd, epochs=total_epochs_joint,
            batch_size=config.batch_size, use_adam=False
        )
        print(f"  Final avg accuracy: single={result.avg_acc_single*100:.1f}%, multi={result.avg_acc_multi*100:.1f}%")
        all_results['joint_sgd'].append({
            'task_accs_single': result.task_accs_single,
            'task_accs_multi': result.task_accs_multi,
            'avg_single': result.avg_acc_single,
            'avg_multi': result.avg_acc_multi,
        })
        
        print("\n" + "="*60)
        print("JOINT TRAINING: BCE + ADAM")
        print("="*60)
        result = train_joint(
            tasks, device, lr=config.lr_adam, epochs=total_epochs_joint,
            batch_size=config.batch_size, use_adam=True
        )
        print(f"  Final avg accuracy: single={result.avg_acc_single*100:.1f}%, multi={result.avg_acc_multi*100:.1f}%")
        all_results['joint_adam'].append({
            'task_accs_single': result.task_accs_single,
            'task_accs_multi': result.task_accs_multi,
            'avg_single': result.avg_acc_single,
            'avg_multi': result.avg_acc_multi,
        })
        
        # === CONTINUAL LEARNING (for comparison) ===
        print("\n" + "="*60)
        print("CONTINUAL LEARNING: BCE + SGD")
        print("="*60)
        result = train_continual(
            tasks, device, lr=config.lr_sgd, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_adam=False, verbose=True
        )
        all_results['cont_sgd'].append({
            'task_accs_single': result.final_task_accs,
            'task_accs_multi': result.final_task_accs_multihead,
            'avg_single': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
        })
        
        print("\n" + "="*60)
        print("CONTINUAL LEARNING: BCE + ADAM")
        print("="*60)
        result = train_continual(
            tasks, device, lr=config.lr_adam, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_adam=True, verbose=True
        )
        all_results['cont_adam'].append({
            'task_accs_single': result.final_task_accs,
            'task_accs_multi': result.final_task_accs_multihead,
            'avg_single': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
        })
    
    # Aggregate results
    results = {}
    for method, runs in all_results.items():
        avgs_single = [r['avg_single'] for r in runs]
        avgs_multi = [r['avg_multi'] for r in runs]
        results[method] = {
            'avg_single': np.mean(avgs_single),
            'avg_single_std': np.std(avgs_single),
            'avg_multi': np.mean(avgs_multi),
            'avg_multi_std': np.std(avgs_multi),
            'task_accs_single': runs[-1]['task_accs_single'],
            'task_accs_multi': runs[-1]['task_accs_multi'],
        }
        
        # Add ensemble/oracle for separate models
        if 'ensemble_acc' in runs[-1]:
            ensemble_accs = [r['ensemble_acc'] for r in runs]
            oracle_accs = [r['oracle_acc'] for r in runs]
            results[method]['ensemble_acc'] = np.mean(ensemble_accs)
            results[method]['oracle_acc'] = np.mean(oracle_accs)
        
        # Add history for continual
        if 'history' in runs[-1]:
            results[method]['history'] = runs[-1]['history']
            results[method]['history_multi'] = runs[-1]['history_multi']
            results[method]['final_acc_multi'] = runs[-1]['avg_multi']
    
    plot_paths = visualize_results(results, tasks, config.output_dir, config.num_seeds)
    
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({name: wandb.Image(str(path))})
        wandb_run.finish()
    
    # Print summary
    print("\n" + "="*70)
    print(f"SUMMARY (mean ± std over {config.num_seeds} seeds)")
    print("="*70)
    
    print("\nPer-task accuracy (multi-head):")
    print(f"{'Method':<30} {'Avg Acc':<20}")
    print("-"*50)
    for method in all_results.keys():
        r = results[method]
        acc_str = f"{r['avg_multi']*100:.1f} ± {r['avg_multi_std']*100:.1f}%"
        print(f"{method:<30} {acc_str:<20}")
    
    print("\nEnsemble evaluation (separate models only):")
    print(f"{'Method':<30} {'Max-Pool Ensemble':<20} {'Oracle':<20}")
    print("-"*70)
    for method in ['sep_sgd', 'sep_adam', 'sep_task_sgd', 'sep_task_adam']:
        r = results[method]
        ens_str = f"{r['ensemble_acc']*100:.1f}%"
        ora_str = f"{r['oracle_acc']*100:.1f}%"
        print(f"{method:<30} {ens_str:<20} {ora_str:<20}")
    
    # Model capacity summary
    single_model_params = sum(p.numel() for p in LeNet().parameters())
    print("\nModel capacity:")
    print(f"  Single LeNet: {single_model_params:,} parameters")
    print(f"  Separate (5 models): {single_model_params * 5:,} parameters")
    
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    return results


if __name__ == "__main__":
    results = run_experiment()

