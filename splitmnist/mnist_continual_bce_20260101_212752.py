"""
Continual Learning with BCE Loss: Independent Binary Classifiers

Instead of training all classes together via cross-entropy loss, this experiment
trains each output neuron as an independent binary classifier using BCE loss.

Hypothesis: BCE loss may reduce interference between classes because:
1. Each output neuron gets gradient only for detecting its own class
2. The gradients for different classes are more independent
3. Learning one class's detector shouldn't strongly affect other detectors

The model has 10 output neurons, each trained with BCEWithLogitsLoss to detect
its corresponding digit (1 = digit present, 0 = digit absent).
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
    """Configuration for the BCE vs CrossEntropy experiment."""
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
    use_wandb: bool = False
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

def train_epoch_ce(model, dataloader, optimizer, device):
    """Train for one epoch with CrossEntropy loss."""
    model.train()
    criterion = nn.CrossEntropyLoss()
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


def train_epoch_bce(model, dataloader, optimizer, device, num_classes=10):
    """
    Train for one epoch with BCE loss.
    
    Each output neuron is trained as an independent binary classifier:
    - Output i should be high (1) when the input is digit i
    - Output i should be low (0) when the input is NOT digit i
    """
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        # Convert labels to one-hot for BCE
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y_onehot)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
        # For accuracy, still use argmax (which output is highest)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


def train_epoch_bce_task_only(model, dataloader, optimizer, device, task_classes: list[int], num_classes=10):
    """
    Train for one epoch with BCE loss, but ONLY on the task's classes.
    
    Other class outputs are not updated (no y=0 target for old classes).
    This avoids pushing old class outputs toward 0.
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    # Create mask for task classes
    task_mask = torch.zeros(num_classes, device=device)
    for c in task_classes:
        task_mask[c] = 1.0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        # Convert labels to one-hot for BCE
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        optimizer.zero_grad()
        logits = model(x)
        
        # Only compute BCE loss for task classes
        # Mask both logits and targets to only include task classes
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
    """Evaluate model accuracy using argmax."""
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
# Continual Learning Methods
# =============================================================================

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
    use_bce: bool = False,
    use_adam: bool = False,
    bce_task_only: bool = False,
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
        use_bce: If True, use BCE loss; otherwise use CrossEntropy
        use_adam: If True, use Adam; otherwise use SGD
        bce_task_only: If True and use_bce, only train on task's classes (no y=0 for others)
        verbose: Print progress
    """
    if bce_task_only:
        loss_type = "BCE-TaskOnly"
    elif use_bce:
        loss_type = "BCE"
    else:
        loss_type = "CE"
    opt_type = "Adam" if use_adam else "SGD"
    method_name = f"{loss_type} + {opt_type}"
    
    model = SimpleMLP().to(device)
    
    if use_adam:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        if verbose:
            print(f"  Task {task_idx + 1}: Training with {method_name}...")
        
        # Train on current task
        for epoch in range(epochs_per_task):
            if bce_task_only:
                train_epoch_bce_task_only(model, train_loader, optimizer, device, task.classes)
            elif use_bce:
                train_epoch_bce(model, train_loader, optimizer, device)
            else:
                train_epoch_ce(model, train_loader, optimizer, device)
        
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


def train_joint(
    tasks,
    device,
    lr: float,
    epochs: int,
    batch_size: int,
    use_bce: bool = False,
    use_adam: bool = False,
) -> JointResult:
    """Train jointly on all tasks (upper bound)."""
    loss_type = "BCE" if use_bce else "CE"
    opt_type = "Adam" if use_adam else "SGD"
    method_name = f"Joint {loss_type} + {opt_type}"
    
    model = SimpleMLP().to(device)
    
    if use_adam:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
    
    for epoch in tqdm(range(epochs), desc=method_name):
        if use_bce:
            train_epoch_bce(model, train_loader, optimizer, device)
        else:
            train_epoch_ce(model, train_loader, optimizer, device)
    
    joint_single = evaluate_all_tasks(model, tasks, device)
    joint_multi = evaluate_all_tasks_multihead(model, tasks, device)
    
    return JointResult(
        final_task_accs=joint_single,
        final_avg_acc=np.mean(joint_single),
        final_task_accs_multihead=joint_multi,
        final_avg_acc_multihead=np.mean(joint_multi),
        method_name=method_name,
    )


# =============================================================================
# Visualization
# =============================================================================

def visualize_results(results, tasks, output_dir, num_seeds):
    """Create and save visualization plots."""
    experiment_basename = Path(__file__).stem
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Define methods and colors
    continual_methods = ['ce_sgd', 'ce_adam', 'bce_sgd', 'bce_adam', 'bce_task_sgd', 'bce_task_adam']
    joint_methods = ['joint_ce_adam', 'joint_bce_adam']
    all_methods = continual_methods + joint_methods
    
    colors = {
        'ce_sgd': 'red',
        'ce_adam': 'purple',
        'bce_sgd': 'blue',
        'bce_adam': 'cyan',
        'bce_task_sgd': 'orange',
        'bce_task_adam': 'gold',
        'joint_ce_adam': 'green',
        'joint_bce_adam': 'darkgreen',
    }
    
    labels = {
        'ce_sgd': 'CE + SGD',
        'ce_adam': 'CE + Adam',
        'bce_sgd': 'BCE + SGD',
        'bce_adam': 'BCE + Adam',
        'bce_task_sgd': 'BCE-Task + SGD',
        'bce_task_adam': 'BCE-Task + Adam',
        'joint_ce_adam': 'Joint CE',
        'joint_bce_adam': 'Joint BCE',
    }
    
    # Plot 1: Final task accuracies (single-head) - Continual only
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.12
    
    for i, method in enumerate(continual_methods):
        offset = (i - len(continual_methods)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in results[method]['final']], width,
               label=f'{labels[method]} ({results[method]["avg"]*100:.1f}%)', 
               color=colors[method], alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Continual: Final Task Accuracies (Single-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 2: Final task accuracies (multi-head) - Continual only
    ax = axes[0, 1]
    
    for i, method in enumerate(continual_methods):
        offset = (i - len(continual_methods)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in results[method]['final_multi']], width,
               label=f'{labels[method]} ({results[method]["avg_multi"]*100:.1f}%)', 
               color=colors[method], alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Continual: Final Task Accuracies (Multi-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 3: Summary comparison (all methods)
    ax = axes[0, 2]
    method_names = [labels[m].replace(' + ', '\n') for m in all_methods]
    avgs_single = [results[m]['avg']*100 for m in all_methods]
    avgs_multi = [results[m]['avg_multi']*100 for m in all_methods]
    stds_single = [results[m].get('avg_std', 0)*100 for m in all_methods]
    stds_multi = [results[m].get('avg_multi_std', 0)*100 for m in all_methods]
    bar_colors = [colors[m] for m in all_methods]
    
    x_m = np.arange(len(all_methods))
    ax.bar(x_m - 0.2, avgs_single, 0.35, yerr=stds_single, capsize=3,
           color=bar_colors, alpha=0.4, label='Single-head', hatch='///')
    bars = ax.bar(x_m + 0.2, avgs_multi, 0.35, yerr=stds_multi, capsize=3,
                  color=bar_colors, alpha=0.8, label='Multi-head')
    
    ax.set_xticks(x_m)
    ax.set_xticklabels(method_names, fontsize=8)
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title(f'Summary (mean ± std over {num_seeds} seeds)')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, avgs_multi):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=7)
    
    # Plot 4: Forgetting curves - CE
    ax = axes[1, 0]
    task_colors = plt.cm.tab10(np.arange(5))
    
    # Use last run's history for forgetting curves
    if 'history' in results['ce_adam']:
        history_ce = results['ce_adam']['history']
        for task_idx in range(5):
            x_vals = list(range(task_idx + 1, 6))
            accs = [history_ce[after_task][task_idx] 
                    for after_task in range(task_idx, 5)]
            ax.plot(x_vals, [a*100 for a in accs], 'o-', color=task_colors[task_idx],
                    label=f'T{task_idx+1}', linewidth=2, markersize=6)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Forgetting Curves: CE + Adam')
    ax.legend(fontsize=8, ncol=2, loc='lower left')
    ax.set_ylim(0, 105)
    ax.set_xticks(range(1, 6))
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Forgetting curves - BCE
    ax = axes[1, 1]
    
    if 'history' in results['bce_adam']:
        history_bce = results['bce_adam']['history']
        for task_idx in range(5):
            x_vals = list(range(task_idx + 1, 6))
            accs = [history_bce[after_task][task_idx] 
                    for after_task in range(task_idx, 5)]
            ax.plot(x_vals, [a*100 for a in accs], 's-', color=task_colors[task_idx],
                    label=f'T{task_idx+1}', linewidth=2, markersize=6)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Forgetting Curves: BCE + Adam')
    ax.legend(fontsize=8, ncol=2, loc='lower left')
    ax.set_ylim(0, 105)
    ax.set_xticks(range(1, 6))
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Direct CE vs BCE comparison
    ax = axes[1, 2]
    
    # Compare forgetting (difference between final and peak accuracy)
    methods_to_compare = ['ce_adam', 'bce_adam', 'bce_task_adam', 'ce_sgd', 'bce_sgd', 'bce_task_sgd']
    
    forgetting_single = []
    forgetting_multi = []
    
    for method in methods_to_compare:
        if 'history' in results[method]:
            history = results[method]['history']
            history_multi = results[method]['history_multi']
            
            # Average forgetting across all tasks
            forget = []
            forget_multi = []
            for task_idx in range(5):
                if task_idx < len(history):
                    peak = history[task_idx][task_idx]  # Accuracy right after training
                    final = history[-1][task_idx]  # Final accuracy
                    forget.append(peak - final)
                    
                    peak_m = history_multi[task_idx][task_idx]
                    final_m = history_multi[-1][task_idx]
                    forget_multi.append(peak_m - final_m)
            
            forgetting_single.append(np.mean(forget) * 100)
            forgetting_multi.append(np.mean(forget_multi) * 100)
        else:
            forgetting_single.append(0)
            forgetting_multi.append(0)
    
    x_f = np.arange(len(methods_to_compare))
    bar_colors_f = [colors[m] for m in methods_to_compare]
    
    ax.bar(x_f - 0.2, forgetting_single, 0.35, 
           color=bar_colors_f, alpha=0.4, label='Single-head', hatch='///')
    ax.bar(x_f + 0.2, forgetting_multi, 0.35,
           color=bar_colors_f, alpha=0.8, label='Multi-head')
    
    ax.set_xticks(x_f)
    ax.set_xticklabels([labels[m].replace(' + ', '\n') for m in methods_to_compare], fontsize=9)
    ax.set_ylabel('Average Forgetting (%)')
    ax.set_title('Forgetting: Peak - Final Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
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
    """Run the complete experiment comparing CE and BCE loss."""
    if config is None:
        config = ExperimentConfig()
    
    config.output_dir = Path(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Initialize wandb
    wandb_run = None
    if config.use_wandb and WANDB_AVAILABLE:
        wandb_run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            tags=['bce_vs_ce', 'splitmnist'],
            config={
                'epochs_per_task': config.epochs_per_task,
                'batch_size': config.batch_size,
                'lr': config.lr,
                'num_tasks': config.num_tasks,
                'num_seeds': config.num_seeds,
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    # Create tasks (we'll recreate per seed for consistency)
    print("\nCreating Split MNIST tasks...")
    tasks = create_tasks(num_tasks=config.num_tasks)
    for i, task in enumerate(tasks):
        print(f"  Task {i + 1}: classes {task.classes}, {len(task.train)} train, {len(task.test)} test")
    
    # Settings
    total_epochs_joint = config.epochs_per_task * config.num_tasks
    
    # Results storage (aggregate across seeds)
    all_results = {
        'ce_sgd': [],
        'ce_adam': [],
        'bce_sgd': [],
        'bce_adam': [],
        'bce_task_sgd': [],
        'bce_task_adam': [],
        'joint_ce_adam': [],
        'joint_bce_adam': [],
    }
    
    for seed in range(config.num_seeds):
        print(f"\n{'#'*70}")
        print(f"# SEED {seed + 1}/{config.num_seeds}")
        print(f"{'#'*70}")
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        tasks = create_tasks(config.num_tasks)
        
        # =====================================================================
        # Continual Training
        # =====================================================================
        
        print("\n" + "="*60)
        print("CROSSENTROPY + SGD (Continual)")
        print("="*60)
        result = train_continual(
            tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_bce=False, use_adam=False, verbose=True
        )
        all_results['ce_sgd'].append({
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
        
        print("\n" + "="*60)
        print("CROSSENTROPY + ADAM (Continual)")
        print("="*60)
        result = train_continual(
            tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_bce=False, use_adam=True, verbose=True
        )
        all_results['ce_adam'].append({
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
        
        print("\n" + "="*60)
        print("BCE + SGD (Continual)")
        print("="*60)
        result = train_continual(
            tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_bce=True, use_adam=False, verbose=True
        )
        all_results['bce_sgd'].append({
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
        
        print("\n" + "="*60)
        print("BCE + ADAM (Continual)")
        print("="*60)
        result = train_continual(
            tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_bce=True, use_adam=True, verbose=True
        )
        all_results['bce_adam'].append({
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
        
        print("\n" + "="*60)
        print("BCE TASK-ONLY + SGD (Continual)")
        print("="*60)
        result = train_continual(
            tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_bce=True, use_adam=False, 
            bce_task_only=True, verbose=True
        )
        all_results['bce_task_sgd'].append({
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
        
        print("\n" + "="*60)
        print("BCE TASK-ONLY + ADAM (Continual)")
        print("="*60)
        result = train_continual(
            tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, use_bce=True, use_adam=True,
            bce_task_only=True, verbose=True
        )
        all_results['bce_task_adam'].append({
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
        
        # =====================================================================
        # Joint Training (Upper Bounds)
        # =====================================================================
        
        print("\n" + "="*60)
        print("JOINT CE + ADAM")
        print("="*60)
        result = train_joint(
            tasks, device, lr=config.lr, epochs=total_epochs_joint,
            batch_size=config.batch_size, use_bce=False, use_adam=True
        )
        print(f"  Final avg accuracy: {result.final_avg_acc*100:.1f}%")
        all_results['joint_ce_adam'].append({
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
        
        print("\n" + "="*60)
        print("JOINT BCE + ADAM")
        print("="*60)
        result = train_joint(
            tasks, device, lr=config.lr, epochs=total_epochs_joint,
            batch_size=config.batch_size, use_bce=True, use_adam=True
        )
        print(f"  Final avg accuracy: {result.final_avg_acc*100:.1f}%")
        all_results['joint_bce_adam'].append({
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
    
    # =========================================================================
    # Aggregate results
    # =========================================================================
    
    results = {}
    for method, runs in all_results.items():
        avgs = [r['avg'] for r in runs]
        avgs_multi = [r['avg_multi'] for r in runs]
        results[method] = {
            'avg': np.mean(avgs),
            'avg_std': np.std(avgs),
            'avg_multi': np.mean(avgs_multi),
            'avg_multi_std': np.std(avgs_multi),
            'final': runs[-1]['final'],  # Use last run for plotting
            'final_multi': runs[-1]['final_multi'],
        }
        # Include history if available (for forgetting curves)
        if 'history' in runs[-1]:
            results[method]['history'] = runs[-1]['history']
            results[method]['history_multi'] = runs[-1]['history_multi']
    
    # =========================================================================
    # Visualization
    # =========================================================================
    
    plot_paths = visualize_results(results, tasks, config.output_dir, config.num_seeds)
    
    # =========================================================================
    # Upload to wandb
    # =========================================================================
    
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({name: wandb.Image(str(path))})
        wandb_run.finish()
    
    # =========================================================================
    # Summary
    # =========================================================================
    
    print("\n" + "="*70)
    print(f"SUMMARY (mean ± std over {config.num_seeds} seeds)")
    print("="*70)
    
    print("\nSingle-head evaluation:")
    print(f"{'Method':<25} {'Avg Acc':<20}")
    print("-"*45)
    for method in all_results.keys():
        r = results[method]
        acc_str = f"{r['avg']*100:.1f} ± {r['avg_std']*100:.1f}%"
        print(f"{method:<25} {acc_str:<20}")
    
    print("\nMulti-head evaluation (task-aware oracle):")
    print(f"{'Method':<25} {'Avg Acc':<20}")
    print("-"*45)
    for method in all_results.keys():
        r = results[method]
        acc_str = f"{r['avg_multi']*100:.1f} ± {r['avg_multi_std']*100:.1f}%"
        print(f"{method:<25} {acc_str:<20}")
    
    print("\n" + "="*70)
    print("OBSERVATIONS")
    print("="*70)
    print("""
1. BCE vs CrossEntropy:
   - BCE loss trains each output neuron independently as a binary classifier
   - CrossEntropy creates competition between outputs via softmax normalization
   - BCE may reduce output interference because gradients are more independent

2. Expected Results:
   - If BCE reduces interference, we should see less forgetting on old tasks
   - The gap between single-head and multi-head should be smaller for BCE
   - Joint training performance may be similar (no sequential interference)

3. Trade-offs:
   - BCE doesn't enforce mutual exclusivity between classes
   - BCE requires balanced positive/negative examples (handled by one-hot encoding)
   - Final accuracy may differ due to different optimization landscapes
""")
    
    # Clear device cache
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    return results


if __name__ == "__main__":
    results = run_experiment()

