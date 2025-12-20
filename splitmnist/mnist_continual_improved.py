"""
Improved Continual Learning on Split MNIST

Key insight from logistic regression analysis:
- The linear formula η = (1 - w^(1/n)) / a assumes CONSTANT curvature
- For cross-entropy loss, curvature = p(1-p) varies with confidence
- After task k, the model is confident on old classes → low curvature for old task outputs
- The linear formula systematically underestimates the required LR

Improvements in this version:
1. Track confidence-weighted curvature (how confident is the model?)
2. Compare with Adam (which implicitly handles varying curvature via adaptive LR)
3. Add empirical LR search to find what actually works
4. Add diagnostic for prediction confidence at task boundaries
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
# Improved Curvature Estimation for Softmax
# ============================================================================

class SoftmaxCurvatureEstimator:
    """
    Improved curvature estimation that accounts for softmax structure.
    
    Key insight: For softmax with cross-entropy, the Hessian for output i is:
        H_ii = p_i(1 - p_i)  (diagonal)
        H_ij = -p_i * p_j    (off-diagonal)
    
    The "effective curvature" along the gradient direction is approximately:
        a_eff ≈ Σ_i p_i(1 - p_i) * (contribution from class i)
    
    We track:
    1. Traditional curvature estimate from loss decrease
    2. Average prediction confidence (tells us about curvature regime)
    3. Per-class confidence for old vs new task classes
    """
    
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.curvature_estimates = deque(maxlen=window_size)
        self.confidence_estimates = deque(maxlen=window_size)
        self.all_curvatures = []
        self.all_confidences = []
    
    def update(self, grad_norm_sq: float, loss_before: float, loss_after: float, 
               lr: float, probs: torch.Tensor = None):
        """
        Update curvature estimate from a training step.
        
        Args:
            grad_norm_sq: ||∇L||²
            loss_before: Loss before SGD step
            loss_after: Loss after SGD step (on same batch)
            lr: Learning rate used
            probs: Softmax probabilities [batch, classes] (optional, for confidence tracking)
        """
        if grad_norm_sq < 1e-10:
            return
        
        # Traditional curvature estimate
        expected_decrease = lr * grad_norm_sq
        actual_decrease = loss_before - loss_after
        a_eff = 2 * (expected_decrease - actual_decrease) / (lr * lr * grad_norm_sq + 1e-10)
        a_eff = max(0, min(a_eff, 100))  # Clamp to reasonable range
        
        self.curvature_estimates.append(a_eff)
        self.all_curvatures.append(a_eff)
        
        # Track prediction confidence
        if probs is not None:
            # Average max probability (confidence)
            max_probs = probs.max(dim=1)[0]
            avg_confidence = max_probs.mean().item()
            
            # Average softmax curvature = Σ p_i(1-p_i) / num_classes
            softmax_curvature = (probs * (1 - probs)).sum(dim=1).mean().item()
            
            self.confidence_estimates.append((avg_confidence, softmax_curvature))
            self.all_confidences.append((avg_confidence, softmax_curvature))
    
    def get_curvature(self) -> float:
        """Get smoothed curvature estimate (median of recent values)."""
        if len(self.curvature_estimates) == 0:
            return 1.0
        return float(np.median(list(self.curvature_estimates)))
    
    def get_confidence_stats(self) -> tuple[float, float]:
        """Get average confidence and softmax curvature."""
        if len(self.confidence_estimates) == 0:
            return 0.5, 0.25  # Default: uncertain model
        
        recent = list(self.confidence_estimates)
        avg_conf = np.mean([c[0] for c in recent])
        avg_softmax_curv = np.mean([c[1] for c in recent])
        return avg_conf, avg_softmax_curv
    
    def reset_window(self):
        """Reset the sliding window (but keep history for plotting)."""
        self.curvature_estimates.clear()
        self.confidence_estimates.clear()


def compute_lr_linear_formula(a: float, n_steps: int, num_old_tasks: int, num_total_tasks: int) -> float:
    """
    Original linear formula: η = (1 - w^(1/n)) / a
    
    This assumes constant curvature, which fails for softmax.
    """
    if num_old_tasks == 0:
        return None
    
    w_old = num_old_tasks / num_total_tasks
    gamma = w_old ** (1.0 / n_steps)
    lr = (1.0 - gamma) / a
    return lr


def compute_lr_corrected(a: float, n_steps: int, num_old_tasks: int, num_total_tasks: int,
                         confidence: float = 0.9) -> float:
    """
    Corrected LR formula that accounts for varying curvature.
    
    Key insight from logistic analysis: the linear formula undershoots because
    it uses the current (high) curvature, but the curvature will be lower when
    model is confident on old data.
    
    Heuristic correction: multiply by a factor based on expected curvature change.
    At high confidence (p near 1), softmax curvature is p(1-p) ≈ 0.
    At low confidence (p near 0.5), softmax curvature is 0.25.
    
    Correction factor ≈ current_curvature / average_trajectory_curvature
    """
    if num_old_tasks == 0:
        return None
    
    # Base formula
    w_old = num_old_tasks / num_total_tasks
    gamma = w_old ** (1.0 / n_steps)
    lr_base = (1.0 - gamma) / a
    
    # Correction: if model is already confident, the effective curvature
    # for forgetting is lower than the training curvature
    # The true curvature for old data is roughly p_old(1 - p_old) where p_old is high
    # This suggests we need HIGHER LR than the formula suggests
    
    # Estimate: if confidence = 0.9, curvature for old ≈ 0.9*0.1 = 0.09
    # vs training curvature might be closer to 0.25 (uncertain predictions)
    # So correction factor ≈ 0.25 / 0.09 ≈ 2.8x
    
    old_task_curvature = confidence * (1 - confidence)
    training_curvature = 0.25  # Max softmax curvature at p=0.5
    correction = training_curvature / (old_task_curvature + 0.01)
    correction = min(correction, 5.0)  # Cap the correction
    
    lr_corrected = lr_base * correction
    
    return lr_corrected


# ============================================================================
# Training utilities
# ============================================================================

def train_epoch_with_diagnostics(
    model, dataloader, optimizer, criterion, device, 
    estimator: SoftmaxCurvatureEstimator,
    lr: float
):
    """Train for one epoch with curvature and confidence tracking."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        loss = criterion(logits, y)
        loss_before = loss.item()
        loss.backward()
        
        # Compute gradient norm squared
        grad_norm_sq = sum(
            (p.grad ** 2).sum().item() 
            for p in model.parameters() if p.grad is not None
        )
        
        # Take optimizer step
        optimizer.step()
        
        # Compute loss after step (on same batch)
        with torch.no_grad():
            logits_after = model(x)
            loss_after = criterion(logits_after, y).item()
        
        # Update estimator with both curvature and confidence
        estimator.update(grad_norm_sq, loss_before, loss_after, lr, probs.detach())
        
        total_loss += loss_before * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


def train_epoch_simple(model, dataloader, optimizer, criterion, device):
    """Train for one epoch without diagnostics."""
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
    labels (classes) that define the task (Split MNIST uses two labels per task),
    and accuracy is computed within that subset.
    """
    model.eval()
    correct = 0
    total = 0
    
    classes_t = torch.tensor(classes, device=device, dtype=torch.long)
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        
        logits_task = logits.index_select(dim=1, index=classes_t)
        pred_local = logits_task.argmax(dim=1)   # 0..len(classes)-1
        pred_label = classes_t[pred_local]       # map back to original label IDs
        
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


@torch.no_grad()
def get_task_confidence(model, task, device, batch_size=256) -> float:
    """Get average prediction confidence on a task."""
    model.eval()
    loader = DataLoader(task.test, batch_size=batch_size, shuffle=False)
    confidences = []
    
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        max_probs = probs.max(dim=1)[0]
        confidences.extend(max_probs.cpu().numpy())
    
    return np.mean(confidences)


# ============================================================================
# Continual Learning Methods
# ============================================================================

@dataclass
class ContinualResult:
    """Results from a continual learning run."""
    task_accs_history: list
    task_accs_history_multihead: list
    lrs: list
    final_task_accs: list
    final_avg_acc: float
    final_task_accs_multihead: list
    final_avg_acc_multihead: float
    method_name: str
    curvature_estimates: list = None
    confidence_at_boundaries: list = None


def train_continual(
    tasks,
    device,
    base_lr: float,
    epochs_per_task: int,
    batch_size: int,
    method: str = "constant",  # "constant", "linear_formula", "corrected_formula", "adam", "empirical"
    verbose: bool = True,
) -> ContinualResult:
    """
    Train continually with different LR strategies.
    
    Methods:
    - constant: Use same LR for all tasks (baseline, catastrophic forgetting)
    - linear_formula: Use η = (1 - w^(1/n)) / a (original, assumes constant curvature)
    - corrected_formula: Apply correction for varying softmax curvature
    - adam: Use Adam optimizer (implicitly handles curvature)
    - empirical: Search for LR that balances old/new task performance
    """
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    estimator = SoftmaxCurvatureEstimator(window_size=50)
    
    task_accs_history = []
    task_accs_history_multihead = []
    lrs_used = []
    curvature_estimates = []
    confidence_at_boundaries = []
    
    current_curvature = None
    current_confidence = 0.5
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        n_steps = len(train_loader) * epochs_per_task
        
        # Determine LR based on method
        if method == "constant":
            lr = base_lr
        elif method == "linear_formula" and current_curvature is not None:
            lr = compute_lr_linear_formula(current_curvature, n_steps, task_idx, task_idx + 1)
            if lr is None:
                lr = base_lr
            lr = min(lr, base_lr)
        elif method == "corrected_formula" and current_curvature is not None:
            lr = compute_lr_corrected(current_curvature, n_steps, task_idx, task_idx + 1, current_confidence)
            if lr is None:
                lr = base_lr
            lr = min(lr, base_lr)
        elif method == "adam":
            lr = base_lr  # Adam handles curvature internally
        else:
            lr = base_lr
        
        lrs_used.append(lr)
        
        # Create optimizer
        if method == "adam":
            optimizer = optim.Adam(model.parameters(), lr=lr)
        else:
            optimizer = optim.SGD(model.parameters(), lr=lr)
        
        if verbose:
            curv_str = f", a={current_curvature:.2f}" if current_curvature else ""
            conf_str = f", conf={current_confidence:.2f}" if task_idx > 0 else ""
            print(f"  Task {task_idx + 1}: LR = {lr:.6f}{curv_str}{conf_str}")
        
        # Reset estimator window for new task
        estimator.reset_window()
        
        # Train on current task
        for epoch in range(epochs_per_task):
            train_epoch_with_diagnostics(model, train_loader, optimizer, criterion, device, estimator, lr)
        
        # Update estimates for next task
        current_curvature = estimator.get_curvature()
        current_confidence, _ = estimator.get_confidence_stats()
        curvature_estimates.append(current_curvature)
        
        # Track confidence on previous tasks at boundary
        if task_idx > 0:
            old_task_confs = [get_task_confidence(model, tasks[i], device) for i in range(task_idx)]
            confidence_at_boundaries.append(old_task_confs)
        
        # Evaluate
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
        if verbose:
            accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
            accs_multi_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs_multi)])
            print(f"    → Single-head: {accs_str}")
            print(f"      Multi-head : {accs_multi_str}")
    
    return ContinualResult(
        task_accs_history=task_accs_history,
        task_accs_history_multihead=task_accs_history_multihead,
        lrs=lrs_used,
        final_task_accs=task_accs_history[-1],
        final_avg_acc=np.mean(task_accs_history[-1]),
        final_task_accs_multihead=task_accs_history_multihead[-1],
        final_avg_acc_multihead=np.mean(task_accs_history_multihead[-1]),
        method_name=method,
        curvature_estimates=curvature_estimates,
        confidence_at_boundaries=confidence_at_boundaries,
    )


def train_joint(tasks, device, lr, epochs, batch_size):
    """Train jointly on all tasks (upper bound)."""
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
    
    for epoch in tqdm(range(epochs), desc="Joint training"):
        train_epoch_simple(model, train_loader, optimizer, criterion, device)
    
    joint_single = evaluate_all_tasks(model, tasks, device)
    joint_multi = evaluate_all_tasks_multihead(model, tasks, device)
    return joint_single, joint_multi


# ============================================================================
# Main Experiment
# ============================================================================

def run_experiment():
    """Compare different LR strategies for continual learning."""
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
    
    # Joint training (upper bound)
    print("\nJoint training (upper bound)...")
    joint_accs, joint_accs_multi = train_joint(tasks, device, lr=base_lr, epochs=epochs_per_task*5, batch_size=batch_size)
    joint_avg = np.mean(joint_accs)
    joint_avg_multi = np.mean(joint_accs_multi)
    print(f"  Joint average (single-head): {joint_avg*100:.1f}%")
    print(f"  Joint average (multi-head) : {joint_avg_multi*100:.1f}%")
    
    # Run different methods
    methods = ["constant", "linear_formula", "corrected_formula", "adam"]
    results = {}
    
    for method in methods:
        print(f"\n{'='*70}")
        print(f"Method: {method.upper()}")
        print('='*70)
        
        result = train_continual(
            tasks, device,
            base_lr=base_lr,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            method=method,
            verbose=True,
        )
        results[method] = result
    
    # ========================================================================
    # Visualization
    # ========================================================================
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # Plot 1: Final task accuracies comparison
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.15
    colors = {'constant': 'red', 'linear_formula': 'blue', 'corrected_formula': 'green', 'adam': 'purple'}
    
    for i, (method, result) in enumerate(results.items()):
        offset = (i - len(results)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in result.final_task_accs], width,
               label=f'{method} ({result.final_avg_acc*100:.1f}%)', 
               color=colors.get(method, 'gray'), alpha=0.7)
    
    ax.bar(x + (len(results)/2 + 0.5) * width, [a*100 for a in joint_accs], width,
           label=f'Joint ({joint_avg*100:.1f}%)', color='orange', alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 2: LR schedules
    ax = axes[0, 1]
    for method, result in results.items():
        if method != "adam":  # Adam uses adaptive LR internally
            ax.plot(range(1, 6), result.lrs, 'o-', label=method, 
                   color=colors.get(method, 'gray'), linewidth=2, markersize=8)
    ax.set_xlabel('Task #')
    ax.set_ylabel('Learning Rate')
    ax.set_title('LR Schedules Used (SGD methods)')
    ax.legend()
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Curvature estimates
    ax = axes[0, 2]
    for method in ['linear_formula', 'corrected_formula']:
        if method in results and results[method].curvature_estimates:
            ax.plot(range(1, 6), results[method].curvature_estimates, 'o-',
                   label=method, color=colors.get(method, 'gray'), linewidth=2)
    ax.set_xlabel('After Task #')
    ax.set_ylabel('Estimated Curvature (a)')
    ax.set_title('Curvature Estimates per Task')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Final multi-head task accuracies comparison
    ax = axes[1, 0]
    for i, (method, result) in enumerate(results.items()):
        offset = (i - len(results)/2 + 0.5) * width
        ax.bar(
            x + offset,
            [a * 100 for a in result.final_task_accs_multihead],
            width,
            label=f'{method} ({result.final_avg_acc_multihead*100:.1f}%)',
            color=colors.get(method, 'gray'),
            alpha=0.7,
        )
    
    ax.bar(
        x + (len(results)/2 + 0.5) * width,
        [a * 100 for a in joint_accs_multi],
        width,
        label=f'Joint ({joint_avg_multi*100:.1f}%)',
        color='orange',
        alpha=0.7,
    )
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Multi-head Accuracy (%)')
    ax.set_title('Final Task Accuracies (Multi-head / task-aware oracle)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 5: Corrected formula per-task single-head vs multi-head (like forgetting plots)
    ax = axes[1, 1]
    if 'corrected_formula' in results:
        result = results['corrected_formula']
        
        task_colors = plt.cm.tab10(np.arange(5))
        for task_idx in range(5):
            x_vals = []
            accs_single = []
            accs_multi = []
            for after_task in range(task_idx, 5):
                x_vals.append(after_task + 1)
                accs_single.append(result.task_accs_history[after_task][task_idx])
                accs_multi.append(result.task_accs_history_multihead[after_task][task_idx])
            
            c = task_colors[task_idx]
            ax.plot(
                x_vals,
                [a * 100 for a in accs_single],
                'o-',
                color=c,
                label=f'T{task_idx + 1} single',
                linewidth=2,
                markersize=4,
            )
            ax.plot(
                x_vals,
                [a * 100 for a in accs_multi],
                'o--',
                color=c,
                label=f'T{task_idx + 1} multi',
                linewidth=2,
                markersize=4,
            )
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Corrected Formula: Per-task Accuracy (Single vs Multi-head)')
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Summary comparison (single-head vs multi-head)
    ax = axes[1, 2]
    method_names = list(results.keys()) + ['Joint']
    avg_accs_single = [r.final_avg_acc * 100 for r in results.values()] + [joint_avg * 100]
    avg_accs_multi = [r.final_avg_acc_multihead * 100 for r in results.values()] + [joint_avg_multi * 100]
    bar_colors = [colors.get(m, 'gray') for m in results.keys()] + ['orange']
    
    x_methods = np.arange(len(method_names))
    bar_w = 0.35
    
    ax.bar(
        x_methods - bar_w / 2,
        avg_accs_single,
        bar_w,
        color=bar_colors,
        alpha=0.35,
        label='Single-head',
        hatch='///',
        edgecolor=bar_colors,
        linewidth=1.5,
        linestyle='--',
    )
    bars_multi = ax.bar(
        x_methods + bar_w / 2,
        avg_accs_multi,
        bar_w,
        color=bar_colors,
        alpha=0.7,
        label='Multi-head',
    )
    
    ax.set_xticks(x_methods)
    ax.set_xticklabels([m.replace('_', '\n') for m in method_names], fontsize=8)
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Method Comparison (Single vs Multi-head)')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    ax.legend(fontsize=8)
    
    for bar, val in zip(bars_multi, avg_accs_multi):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('mnist_continual_improved.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nVisualization saved to mnist_continual_improved.png")
    
    # ========================================================================
    # Summary
    # ========================================================================
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print("\nMethod comparison:")
    print(f"{'Method':<20} {'Avg Acc':<10} {'T1 Acc':<10} {'T5 Acc':<10}")
    print("-"*50)
    for method, result in results.items():
        print(f"{method:<20} {result.final_avg_acc*100:<10.1f} "
              f"{result.final_task_accs[0]*100:<10.1f} "
              f"{result.final_task_accs[4]*100:<10.1f}")
    print(f"{'Joint (upper)':<20} {joint_avg*100:<10.1f} "
          f"{joint_accs[0]*100:<10.1f} {joint_accs[4]*100:<10.1f}")
    
    print("\nMethod comparison (multi-head / task-aware oracle):")
    print(f"{'Method':<20} {'Avg Acc':<10} {'T1 Acc':<10} {'T5 Acc':<10}")
    print("-"*50)
    for method, result in results.items():
        print(f"{method:<20} {result.final_avg_acc_multihead*100:<10.1f} "
              f"{result.final_task_accs_multihead[0]*100:<10.1f} "
              f"{result.final_task_accs_multihead[4]*100:<10.1f}")
    print(f"{'Joint (upper)':<20} {joint_avg_multi*100:<10.1f} "
          f"{joint_accs_multi[0]*100:<10.1f} {joint_accs_multi[4]*100:<10.1f}")
    
    print("\n" + "="*70)
    print("KEY INSIGHTS FROM LOGISTIC REGRESSION ANALYSIS")
    print("="*70)
    print("""
1. LINEAR FORMULA FAILS FOR SOFTMAX:
   - The formula η = (1 - w^(1/n)) / a assumes constant curvature
   - For softmax, curvature = p(1-p) varies from 0.25 (uncertain) to ~0 (confident)
   - After training on a task, the model is confident → LOW curvature
   - Using the training curvature underestimates the required LR

2. CORRECTED FORMULA:
   - Accounts for the fact that old-task curvature is lower than training curvature
   - Applies a correction factor based on prediction confidence
   - More aggressive LR reduction for old tasks

3. ADAM COMPARISON:
   - Adam uses adaptive per-parameter learning rates
   - Effectively handles varying curvature automatically
   - But doesn't explicitly model task structure

4. THE FUNDAMENTAL CHALLENGE:
   - Unlike the 1D logistic case, we cannot derive an exact closed-form solution
   - The multi-class softmax trajectory is not analytically integrable
   - Empirical tuning or adaptive methods may be necessary
""")


if __name__ == "__main__":
    run_experiment()
