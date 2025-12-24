"""
Continual Learning on Split MNIST with Empirical LR Search

Instead of using a formula-based LR correction (which has no closed form for multiclass),
this approach empirically searches for the optimal LR at each task boundary.

Key idea:
1. Hold out a small validation set from each task
2. Before training on task T+1, search over candidate LRs
3. For each candidate LR, do a short "probe" training run
4. Evaluate on validation data from all tasks seen so far
5. Pick the LR that best balances old and new task performance

This is computationally more expensive but should be more accurate than formula-based approaches.
"""

import copy
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from tqdm import tqdm
from torch.utils.data import Dataset, Subset, random_split, ConcatDataset

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader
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
    """MLP with Layer Normalization."""
    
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
    val: Dataset  # Held-out validation for LR search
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


def create_tasks(num_tasks=5, val_fraction=0.1):
    """Create Split MNIST tasks with validation splits."""
    train_data = get_mnist(train=True)
    test_data = get_mnist(train=False)
    
    classes_per_task = 10 // num_tasks
    tasks = []
    
    for t in range(num_tasks):
        task_classes = list(range(t * classes_per_task, (t + 1) * classes_per_task))
        train_subset = split_by_class(train_data, task_classes)
        test_subset = split_by_class(test_data, task_classes)
        
        # Split train into train and validation
        n_val = int(len(train_subset) * val_fraction)
        n_train = len(train_subset) - n_val
        train_split, val_split = random_split(
            train_subset, [n_train, n_val],
            generator=torch.Generator().manual_seed(42 + t)
        )
        
        tasks.append(Task(
            classes=task_classes,
            train=train_split,
            val=val_split,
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


def train_steps(model, dataloader, optimizer, criterion, device, n_steps: int):
    """Train for a fixed number of steps (for probing)."""
    model.train()
    step = 0
    data_iter = iter(dataloader)
    
    while step < n_steps:
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            x, y = next(data_iter)
        
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        step += 1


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


def evaluate_all_tasks(model, tasks, device, batch_size=256, use_val=False) -> list[float]:
    """Evaluate on all tasks."""
    results = []
    for task in tasks:
        data = task.val if use_val else task.test
        loader = DataLoader(data, batch_size=batch_size, shuffle=False)
        results.append(evaluate(model, loader, device))
    return results


# ============================================================================
# Empirical LR Search
# ============================================================================

@dataclass
class LRSearchResult:
    """Result of LR search."""
    best_lr: float
    all_lrs: list[float]
    all_scores: list[float]
    old_task_accs: list[float]  # Accuracy on old tasks for each LR
    new_task_acc: list[float]   # Accuracy on new task for each LR


def empirical_lr_search(
    model: nn.Module,
    new_task: Task,
    old_tasks: list[Task],
    device: torch.device,
    candidate_lrs: list[float],
    probe_steps: int = 100,
    batch_size: int = 128,
    objective: str = 'avg',  # 'avg', 'min', 'harmonic'
) -> LRSearchResult:
    """
    Search for the best LR by probing with different candidates.
    
    For each candidate LR:
    1. Copy the current model
    2. Train for probe_steps on the new task
    3. Evaluate on validation sets of all tasks (old + new)
    4. Score based on objective
    
    Objectives:
    - 'avg': Average accuracy across all tasks
    - 'min': Minimum accuracy (ensures no task is completely forgotten)
    - 'harmonic': Harmonic mean (penalizes low outliers)
    - 'weighted': Weight old tasks more to prevent forgetting
    """
    criterion = nn.CrossEntropyLoss()
    # drop_last=True to avoid BatchNorm issues with single-sample batches
    new_loader = DataLoader(new_task.train, batch_size=batch_size, shuffle=True, drop_last=True)
    
    all_scores = []
    old_accs_per_lr = []
    new_accs_per_lr = []
    
    for lr in candidate_lrs:
        # Copy model
        probe_model = copy.deepcopy(model)
        probe_model.to(device)
        optimizer = optim.SGD(probe_model.parameters(), lr=lr)
        
        # Probe training
        train_steps(probe_model, new_loader, optimizer, criterion, device, probe_steps)
        
        # Evaluate on all tasks (validation sets)
        all_tasks = old_tasks + [new_task]
        val_accs = evaluate_all_tasks(probe_model, all_tasks, device, batch_size, use_val=True)
        
        old_accs = val_accs[:-1] if old_tasks else []
        new_acc = val_accs[-1]
        
        old_accs_per_lr.append(old_accs)
        new_accs_per_lr.append(new_acc)
        
        # Compute score based on objective
        if objective == 'avg':
            score = np.mean(val_accs)
        elif objective == 'min':
            score = np.min(val_accs)
        elif objective == 'harmonic':
            score = len(val_accs) / sum(1.0 / (a + 1e-10) for a in val_accs)
        elif objective == 'weighted':
            # Weight old tasks proportionally to their count
            n_old = len(old_tasks)
            n_new = 1
            if n_old > 0:
                old_weight = n_old / (n_old + n_new)
                new_weight = n_new / (n_old + n_new)
                score = old_weight * np.mean(old_accs) + new_weight * new_acc
            else:
                score = new_acc
        else:
            score = np.mean(val_accs)
        
        all_scores.append(score)
        
        # Clean up
        del probe_model
    
    # Find best LR
    best_idx = np.argmax(all_scores)
    best_lr = candidate_lrs[best_idx]
    
    return LRSearchResult(
        best_lr=best_lr,
        all_lrs=candidate_lrs,
        all_scores=all_scores,
        old_task_accs=old_accs_per_lr,
        new_task_acc=new_accs_per_lr,
    )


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
    lrs_used: list = field(default_factory=list)
    lr_search_results: list = field(default_factory=list)


def train_continual_empirical(
    tasks: list[Task],
    device: torch.device,
    base_lr: float,
    epochs_per_task: int,
    batch_size: int,
    model_class,
    model_name: str,
    use_lr_search: bool = False,
    probe_steps: int = 100,
    n_lr_candidates: int = 10,
    objective: str = 'avg',
    verbose: bool = True,
) -> ContinualResult:
    """Train continually with optional empirical LR search."""
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    
    task_accs_history = []
    lrs_used = []
    lr_search_results = []
    
    for task_idx, task in enumerate(tasks):
        # drop_last=True to avoid BatchNorm issues with single-sample batches
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True, drop_last=True)
        
        # Determine LR
        if use_lr_search and task_idx > 0:
            # Generate candidate LRs (log-spaced from very small to base_lr)
            candidate_lrs = np.geomspace(base_lr * 0.01, base_lr, n_lr_candidates).tolist()
            
            old_tasks = tasks[:task_idx]
            search_result = empirical_lr_search(
                model, task, old_tasks, device,
                candidate_lrs=candidate_lrs,
                probe_steps=probe_steps,
                batch_size=batch_size,
                objective=objective,
            )
            lr = search_result.best_lr
            lr_search_results.append(search_result)
            
            if verbose:
                print(f"  Task {task_idx + 1}: classes {task.classes}")
                print(f"    LR search: best={lr:.6f} (searched {n_lr_candidates} candidates)")
                print(f"    Scores: {[f'{s:.3f}' for s in search_result.all_scores]}")
        else:
            lr = base_lr
            lr_search_results.append(None)
            if verbose:
                print(f"  Task {task_idx + 1}: classes {task.classes}, LR={lr:.6f}")
        
        lrs_used.append(lr)
        
        # Create optimizer and train
        optimizer = optim.SGD(model.parameters(), lr=lr)
        
        for epoch in range(epochs_per_task):
            train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Evaluate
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
        lrs_used=lrs_used,
        lr_search_results=lr_search_results,
    )


def train_joint(tasks, device, lr, epochs, batch_size, model_class, name=""):
    """Train jointly on all tasks (upper bound)."""
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    # drop_last=True to avoid BatchNorm issues with single-sample batches
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True, drop_last=True)
    
    for epoch in tqdm(range(epochs), desc=f"Joint {name}"):
        train_epoch(model, train_loader, optimizer, criterion, device)
    
    return evaluate_all_tasks(model, tasks, device)


# ============================================================================
# Main Experiment
# ============================================================================

def run_experiment():
    """Compare constant LR vs empirical LR search in continual learning."""
    # Device setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Create tasks with validation splits
    print("\nCreating Split MNIST tasks (with validation splits)...")
    tasks = create_tasks(num_tasks=5, val_fraction=0.1)
    for i, task in enumerate(tasks):
        print(f"  Task {i + 1}: classes {task.classes}, "
              f"{len(task.train)} train, {len(task.val)} val, {len(task.test)} test")
    
    # Settings
    base_lr = 0.01
    epochs_per_task = 2
    batch_size = 128
    probe_steps = 200  # Steps for probing each LR candidate
    n_lr_candidates = 15
    
    # Configurations: (name, model_class, use_lr_search, objective)
    configs = [
        ('Simple (const)', SimpleMLP, False, None),
        ('Simple (emp-avg)', SimpleMLP, True, 'avg'),
        ('Simple (emp-weighted)', SimpleMLP, True, 'weighted'),
        ('BatchNorm (const)', MLPWithBatchNorm, False, None),
        ('BatchNorm (emp-avg)', MLPWithBatchNorm, True, 'avg'),
        ('BatchNorm (emp-weighted)', MLPWithBatchNorm, True, 'weighted'),
        ('LayerNorm (const)', MLPWithLayerNorm, False, None),
        ('LayerNorm (emp-avg)', MLPWithLayerNorm, True, 'avg'),
        ('LayerNorm (emp-weighted)', MLPWithLayerNorm, True, 'weighted'),
    ]
    
    results = {}
    
    for name, model_class, use_search, objective in configs:
        print(f"\n{'='*70}")
        print(f"Config: {name}")
        print('='*70)
        
        result = train_continual_empirical(
            tasks, device,
            base_lr=base_lr,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            model_class=model_class,
            model_name=name,
            use_lr_search=use_search,
            probe_steps=probe_steps,
            n_lr_candidates=n_lr_candidates,
            objective=objective if objective else 'avg',
            verbose=True,
        )
        results[name] = result
    
    # Joint training baselines
    print("\n" + "="*70)
    print("JOINT TRAINING BASELINES (Upper Bound)")
    print("="*70)
    
    joint_results = {}
    for name, model_class in [('Simple', SimpleMLP), ('BatchNorm', MLPWithBatchNorm), ('LayerNorm', MLPWithLayerNorm)]:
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
    
    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    
    task_colors = plt.cm.tab10(np.arange(5))
    config_colors = {
        'Simple (const)': '#1f77b4',
        'Simple (emp-avg)': '#1f77b4',
        'Simple (emp-weighted)': '#1f77b4',
        'BatchNorm (const)': '#ff7f0e',
        'BatchNorm (emp-avg)': '#ff7f0e',
        'BatchNorm (emp-weighted)': '#ff7f0e',
        'LayerNorm (const)': '#2ca02c',
        'LayerNorm (emp-avg)': '#2ca02c',
        'LayerNorm (emp-weighted)': '#2ca02c',
    }
    linestyles = ['-', '--', ':']
    
    # Plot 1: Simple MLP forgetting curves
    ax = axes[0, 0]
    simple_configs = ['Simple (const)', 'Simple (emp-avg)', 'Simple (emp-weighted)']
    
    for cfg_idx, cfg in enumerate(simple_configs):
        if cfg not in results:
            continue
        result = results[cfg]
        for task_idx in range(5):
            x_vals = []
            accs = []
            for after_task in range(task_idx, 5):
                x_vals.append(after_task + 1)
                accs.append(result.task_accs_history[after_task][task_idx])
            label = f'T{task_idx+1}' if cfg_idx == 0 else None
            ax.plot(x_vals, [a*100 for a in accs], linestyles[cfg_idx], 
                   color=task_colors[task_idx], linewidth=2, 
                   label=label, alpha=0.8)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Simple MLP: const(-) / emp-avg(--) / emp-wt(:)')
    ax.legend(fontsize=8, loc='lower left')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: BatchNorm forgetting curves
    ax = axes[0, 1]
    bn_configs = ['BatchNorm (const)', 'BatchNorm (emp-avg)', 'BatchNorm (emp-weighted)']
    
    for cfg_idx, cfg in enumerate(bn_configs):
        if cfg not in results:
            continue
        result = results[cfg]
        for task_idx in range(5):
            x_vals = []
            accs = []
            for after_task in range(task_idx, 5):
                x_vals.append(after_task + 1)
                accs.append(result.task_accs_history[after_task][task_idx])
            label = f'T{task_idx+1}' if cfg_idx == 0 else None
            ax.plot(x_vals, [a*100 for a in accs], linestyles[cfg_idx], 
                   color=task_colors[task_idx], linewidth=2, 
                   label=label, alpha=0.8)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('BatchNorm: const(-) / emp-avg(--) / emp-wt(:)')
    ax.legend(fontsize=8, loc='lower left')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: LayerNorm forgetting curves
    ax = axes[0, 2]
    ln_configs = ['LayerNorm (const)', 'LayerNorm (emp-avg)', 'LayerNorm (emp-weighted)']
    
    for cfg_idx, cfg in enumerate(ln_configs):
        if cfg not in results:
            continue
        result = results[cfg]
        for task_idx in range(5):
            x_vals = []
            accs = []
            for after_task in range(task_idx, 5):
                x_vals.append(after_task + 1)
                accs.append(result.task_accs_history[after_task][task_idx])
            label = f'T{task_idx+1}' if cfg_idx == 0 else None
            ax.plot(x_vals, [a*100 for a in accs], linestyles[cfg_idx], 
                   color=task_colors[task_idx], linewidth=2, 
                   label=label, alpha=0.8)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('LayerNorm: const(-) / emp-avg(--) / emp-wt(:)')
    ax.legend(fontsize=8, loc='lower left')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: LR schedules
    ax = axes[1, 0]
    for name, result in results.items():
        if 'emp' in name and result.lrs_used:
            marker = 'o' if 'Simple' in name else ('s' if 'BatchNorm' in name else '^')
            linestyle = '--' if 'avg' in name else ':'
            ax.plot(range(1, 6), result.lrs_used, marker=marker, linestyle=linestyle,
                   label=name, color=config_colors.get(name, 'gray'), 
                   linewidth=2, markersize=5, alpha=0.8)
    ax.axhline(y=base_lr, color='gray', linestyle='-', linewidth=2, label='Base LR')
    ax.set_xlabel('Task #')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Empirically Selected LRs')
    ax.legend(fontsize=5, loc='upper right', ncol=2)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 5: LR search landscape example (for one task)
    ax = axes[1, 1]
    # Pick a result that has search results (one per model type)
    for name, result in results.items():
        if 'emp-weighted' in name and result.lr_search_results and result.lr_search_results[1] is not None:
            sr = result.lr_search_results[1]  # Task 2 search
            ax.semilogx(sr.all_lrs, sr.all_scores, 'o-', 
                       label=name.replace(' (emp-weighted)', ''), 
                       color=config_colors.get(name, 'gray'),
                       linewidth=2, markersize=5)
            ax.axvline(x=sr.best_lr, color=config_colors.get(name, 'gray'),
                      linestyle='--', alpha=0.5)
    ax.axvline(x=base_lr, color='gray', linestyle='-', alpha=0.3, label='Base LR')
    ax.set_xlabel('Learning Rate')
    ax.set_ylabel('Score (validation accuracy)')
    ax.set_title('LR Search Landscape (Task 2)')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Per-task accuracy breakdown
    ax = axes[1, 2]
    bar_width = 0.12
    x = np.arange(5)
    
    configs_to_show = ['Simple (const)', 'Simple (emp-weighted)', 
                       'BatchNorm (const)', 'BatchNorm (emp-weighted)',
                       'LayerNorm (const)', 'LayerNorm (emp-weighted)']
    for i, cfg in enumerate(configs_to_show):
        if cfg in results:
            accs = [a * 100 for a in results[cfg].final_task_accs]
            ax.bar(x + i * bar_width, accs, bar_width, 
                  label=cfg.replace(' (', '\n('), color=config_colors.get(cfg, 'gray'),
                  alpha=0.5 if 'const' in cfg else 0.9)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Final Accuracy (%)')
    ax.set_title('Per-Task Final Accuracy')
    ax.set_xticks(x + bar_width * 2.5)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=5, loc='upper right', ncol=2)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 7: Summary bar chart
    ax = axes[2, 0]
    
    names = list(results.keys())
    avg_accs = [r.final_avg_acc * 100 for r in results.values()]
    bar_colors = [config_colors.get(n, 'gray') for n in names]
    alphas = [0.5 if 'const' in n else 0.9 for n in names]
    
    x_pos = np.arange(len(names))
    bars = ax.bar(x_pos, avg_accs, color=bar_colors, alpha=0.7)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)
    
    # Joint training baselines
    if 'Simple' in joint_results:
        ax.axhline(y=np.mean(joint_results['Simple'])*100, 
                   color=config_colors['Simple (const)'], linestyle='--', linewidth=2,
                   label=f'Simple Joint ({np.mean(joint_results["Simple"])*100:.1f}%)')
    if 'BatchNorm' in joint_results:
        ax.axhline(y=np.mean(joint_results['BatchNorm'])*100, 
                   color=config_colors['BatchNorm (const)'], linestyle='--', linewidth=2,
                   label=f'BN Joint ({np.mean(joint_results["BatchNorm"])*100:.1f}%)')
    if 'LayerNorm' in joint_results:
        ax.axhline(y=np.mean(joint_results['LayerNorm'])*100, 
                   color=config_colors['LayerNorm (const)'], linestyle='--', linewidth=2,
                   label=f'LN Joint ({np.mean(joint_results["LayerNorm"])*100:.1f}%)')
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels([n.replace(' (', '\n(') for n in names], fontsize=5, rotation=45, ha='right')
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Summary: Average Accuracy')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=5, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 8: T1 retention comparison
    ax = axes[2, 1]
    t1_accs = [r.final_task_accs[0] * 100 for r in results.values()]
    bars = ax.bar(x_pos, t1_accs, color=bar_colors, alpha=0.7)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels([n.replace(' (', '\n(') for n in names], fontsize=5, rotation=45, ha='right')
    ax.set_ylabel('Task 1 Accuracy (%)')
    ax.set_title('Retention of First Task')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 9: T5 (newest task) comparison
    ax = axes[2, 2]
    t5_accs = [r.final_task_accs[4] * 100 for r in results.values()]
    bars = ax.bar(x_pos, t5_accs, color=bar_colors, alpha=0.7)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels([n.replace(' (', '\n(') for n in names], fontsize=5, rotation=45, ha='right')
    ax.set_ylabel('Task 5 Accuracy (%)')
    ax.set_title('Performance on Newest Task')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, avg_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontsize=7)
    
    plt.tight_layout()
    plt.savefig('splitmnist/mnist_continual_empirical_lr.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nVisualization saved to splitmnist/mnist_continual_empirical_lr.png")
    
    # ========================================================================
    # Summary
    # ========================================================================
    
    print("\n" + "="*70)
    print("SUMMARY: Empirical LR Search for Continual Learning")
    print("="*70)
    
    print("\nFinal Results:")
    print(f"{'Configuration':<30} {'Avg Acc':>10} {'T1 Acc':>10} {'T5 Acc':>10}")
    print("-"*65)
    for name, result in results.items():
        print(f"{name:<30} {result.final_avg_acc*100:>10.1f} "
              f"{result.final_task_accs[0]*100:>10.1f} "
              f"{result.final_task_accs[4]*100:>10.1f}")
    
    print("\nJoint training baselines:")
    for name, accs in joint_results.items():
        print(f"  {name}: {np.mean(accs)*100:.1f}%")
    
    print("\nLR schedules (empirical methods):")
    for name, result in results.items():
        if 'emp' in name:
            lrs_str = ", ".join([f"{lr:.5f}" for lr in result.lrs_used])
            print(f"  {name}: [{lrs_str}]")
    
    print("\n" + "="*70)
    print("KEY OBSERVATIONS")
    print("="*70)
    
    const_simple = results.get('Simple (const)')
    emp_simple = results.get('Simple (emp-weighted)')
    const_bn = results.get('BatchNorm (const)')
    emp_bn = results.get('BatchNorm (emp-weighted)')
    const_ln = results.get('LayerNorm (const)')
    emp_ln = results.get('LayerNorm (emp-weighted)')
    
    if const_simple and emp_simple:
        diff_simple = (emp_simple.final_avg_acc - const_simple.final_avg_acc) * 100
        print(f"\n1. SIMPLE MLP:")
        print(f"   Constant LR: {const_simple.final_avg_acc*100:.1f}%")
        print(f"   Empirical:   {emp_simple.final_avg_acc*100:.1f}% ({diff_simple:+.1f}%)")
        print(f"   T1 retention: const={const_simple.final_task_accs[0]*100:.1f}%, "
              f"emp={emp_simple.final_task_accs[0]*100:.1f}%")
    
    if const_bn and emp_bn:
        diff_bn = (emp_bn.final_avg_acc - const_bn.final_avg_acc) * 100
        print(f"\n2. BATCHNORM:")
        print(f"   Constant LR: {const_bn.final_avg_acc*100:.1f}%")
        print(f"   Empirical:   {emp_bn.final_avg_acc*100:.1f}% ({diff_bn:+.1f}%)")
        print(f"   T1 retention: const={const_bn.final_task_accs[0]*100:.1f}%, "
              f"emp={emp_bn.final_task_accs[0]*100:.1f}%")
    
    if const_ln and emp_ln:
        diff_ln = (emp_ln.final_avg_acc - const_ln.final_avg_acc) * 100
        print(f"\n3. LAYERNORM:")
        print(f"   Constant LR: {const_ln.final_avg_acc*100:.1f}%")
        print(f"   Empirical:   {emp_ln.final_avg_acc*100:.1f}% ({diff_ln:+.1f}%)")
        print(f"   T1 retention: const={const_ln.final_task_accs[0]*100:.1f}%, "
              f"emp={emp_ln.final_task_accs[0]*100:.1f}%")
    
    print(f"""
4. EMPIRICAL SEARCH APPROACH:
   - Uses validation data to find LR that balances old/new tasks
   - More expensive than formula-based (probes {n_lr_candidates} LRs per task)
   - But more accurate for multiclass (no closed-form formula exists)
   
5. OBJECTIVES COMPARED:
   - 'avg': Maximize average accuracy across tasks
   - 'weighted': Weight old tasks proportionally (prevents forgetting)
""")


if __name__ == "__main__":
    run_experiment()

