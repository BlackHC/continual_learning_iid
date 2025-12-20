"""
Continual Learning on Split MNIST: EWC and RWalk baselines

This script is intentionally very close in style/structure to:
  - mnist_continual_improved.py

Baselines implemented:
- EWC (Elastic Weight Consolidation): penalize deviation from previous-task
  parameters using a diagonal Fisher approximation.
- RWalk (Riemannian Walk): combines an EWC-like Fisher term with a
  Synaptic-Intelligence-style path integral importance estimate.

Notes / implementation choices (kept simple and explicit):
- We use an *online* consolidation: after each task we update a single
  (theta_star, importance) pair rather than storing per-task constraints.
- Fisher diagonal is estimated from squared gradients of NLL on the task data.
- RWalk path integral uses w += -Δθ ⊙ g (g from CE loss) during training on the
  current task; omega = w / (Δθ_total^2 + eps) at the end of the task.

Evaluation note:
- This script reports both *single-head* accuracy (argmax over all 10 classes)
  and a *multi-head / task-aware oracle* accuracy (argmax restricted to the
  labels of the current task at test time). Split MNIST is often reported in
  the task-aware setting; single-head is the harder class-incremental setting.

Dependencies:
  uv add torch torchvision

Output:
  - Saves a figure: mnist_continual_ewc_rwalk.png
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Optional

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Subset, ConcatDataset
    from torchvision import datasets, transforms
except ImportError:
    print("PyTorch and torchvision required. Install with:")
    print("  uv add torch torchvision")
    exit(1)


# ==========================================================================
# Model
# ==========================================================================


class SimpleMLP(nn.Module):
    """Simple MLP for MNIST classification."""

    def __init__(self, hidden_sizes: Optional[list[int]] = None, num_classes: int = 10):
        super().__init__()
        layers: list[nn.Module] = []
        if hidden_sizes is None:
            hidden_sizes = [400, 200]
        in_size = 784

        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h

        layers.append(nn.Linear(in_size, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.net(x)


# ==========================================================================
# Data utilities (mirrors mnist_continual_improved.py)
# ==========================================================================


@dataclass
class Task:
    classes: list[int]
    train: torch.utils.data.Dataset
    test: torch.utils.data.Dataset


def get_mnist(train: bool = True):
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    return datasets.MNIST("./data", train=train, download=True, transform=transform)


def split_by_class(dataset, classes: list[int]):
    indices = [i for i, (_, label) in enumerate(dataset) if label in classes]
    return Subset(dataset, indices)


def create_tasks(num_tasks: int = 5) -> list[Task]:
    train_data = get_mnist(train=True)
    test_data = get_mnist(train=False)

    classes_per_task = 10 // num_tasks
    tasks: list[Task] = []

    for t in range(num_tasks):
        task_classes = list(range(t * classes_per_task, (t + 1) * classes_per_task))
        train_subset = split_by_class(train_data, task_classes)
        test_subset = split_by_class(test_data, task_classes)
        tasks.append(Task(classes=task_classes, train=train_subset, test=test_subset))

    return tasks


# ==========================================================================
# Evaluation helpers
# ==========================================================================


@torch.no_grad()
def evaluate(model: nn.Module, dataloader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)

    return correct / total if total > 0 else 0.0


def evaluate_all_tasks(
    model: nn.Module, tasks: list[Task], device: torch.device, batch_size: int = 256
) -> list[float]:
    return [
        evaluate(model, DataLoader(task.test, batch_size=batch_size, shuffle=False), device)
        for task in tasks
    ]


@torch.no_grad()
def evaluate_multihead(
    model: nn.Module, dataloader: DataLoader, device: torch.device, classes: list[int]
) -> float:
    """
    Task-aware (multi-head) accuracy with oracle task identity at test time.

    We restrict predictions to the logits corresponding to `classes` and compute
    accuracy within that subset (Split MNIST uses 2 labels per task).
    """
    model.eval()
    correct = 0
    total = 0

    classes_t = torch.tensor(classes, device=device, dtype=torch.long)
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        logits_task = logits.index_select(dim=1, index=classes_t)
        pred_local = logits_task.argmax(dim=1)  # 0..len(classes)-1
        pred_label = classes_t[pred_local]      # map back to original label IDs
        correct += (pred_label == y).sum().item()
        total += x.size(0)

    return correct / total if total > 0 else 0.0


def evaluate_all_tasks_multihead(
    model: nn.Module, tasks: list[Task], device: torch.device, batch_size: int = 256
) -> list[float]:
    return [
        evaluate_multihead(
            model,
            DataLoader(task.test, batch_size=batch_size, shuffle=False),
            device,
            task.classes,
        )
        for task in tasks
    ]


def train_epoch_simple(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    criterion: nn.Module,
):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


# ==========================================================================
# EWC + RWalk machinery
# ==========================================================================


def _clone_named_params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _zeros_like_named_params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: torch.zeros_like(p, device=p.device) for n, p in model.named_parameters()}


@torch.no_grad()
def _named_param_delta(
    model: nn.Module, params_before: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        out[n] = p.detach() - params_before[n]
    return out


def _add_named_tensors(
    a: Optional[dict[str, torch.Tensor]],
    b: dict[str, torch.Tensor],
    *,
    alpha_a: float = 1.0,
    alpha_b: float = 1.0,
) -> dict[str, torch.Tensor]:
    if a is None:
        return {k: (alpha_b * v).detach().clone() for k, v in b.items()}

    out: dict[str, torch.Tensor] = {}
    for k, v in b.items():
        out[k] = alpha_a * a[k] + alpha_b * v
    return out


def _named_tensor_stats(x: dict[str, torch.Tensor]) -> dict[str, float]:
    """Cheap scalar stats for debugging magnitudes."""
    flat = torch.cat([v.detach().flatten().abs().to("cpu") for v in x.values() if v.numel() > 0])
    if flat.numel() == 0:
        return {"mean_abs": 0.0, "max_abs": 0.0, "l2": 0.0}
    return {
        "mean_abs": float(flat.mean().item()),
        "max_abs": float(flat.max().item()),
        "l2": float(flat.norm(p=2).item()),
    }


def quadratic_penalty(
    model: nn.Module,
    theta_star: Optional[dict[str, torch.Tensor]],
    importance: Optional[dict[str, torch.Tensor]],
    lam: float,
) -> torch.Tensor:
    if theta_star is None or importance is None or lam <= 0:
        # Keep it on the correct device/dtype for autograd safety.
        return torch.zeros((), device=next(model.parameters()).device)

    penalty = torch.zeros((), device=next(model.parameters()).device)
    for n, p in model.named_parameters():
        if n not in importance:
            continue
        penalty = penalty + (importance[n] * (p - theta_star[n]) ** 2).sum()

    return 0.5 * lam * penalty


def compute_fisher_diag(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    *,
    num_batches: Optional[int] = 100,
) -> dict[str, torch.Tensor]:
    """Diagonal Fisher approximation from squared gradients of NLL."""

    model.eval()
    criterion = nn.CrossEntropyLoss()

    fisher = _zeros_like_named_params(model)
    total_samples = 0

    for bidx, (x, y) in enumerate(dataloader):
        if num_batches is not None and bidx >= num_batches:
            break

        x, y = x.to(device), y.to(device)

        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()

        bs = x.size(0)
        total_samples += bs
        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            # Defensive: if training diverged, grads can be non-finite; avoid
            # poisoning Fisher with NaNs/Infs.
            g = torch.nan_to_num(p.grad.detach(), nan=0.0, posinf=0.0, neginf=0.0)
            fisher[n] = fisher[n] + (g**2) * bs

    denom = max(total_samples, 1)
    for n in fisher:
        fisher[n] = fisher[n] / denom
        fisher[n] = torch.nan_to_num(fisher[n], nan=0.0, posinf=0.0, neginf=0.0)

    return fisher


def compute_si_omega(
    w: dict[str, torch.Tensor],
    theta_start: dict[str, torch.Tensor],
    theta_end: dict[str, torch.Tensor],
    *,
    eps: float = 1e-3,
    min_denom: float = 1e-2,
    omega_max: float = 10.0,
) -> dict[str, torch.Tensor]:
    omega: dict[str, torch.Tensor] = {}
    for n in theta_end:
        delta = theta_end[n] - theta_start[n]
        # Think of (delta^2 + eps) as a crude curvature proxy; clamping from below
        # prevents huge "inverse curvature" when parameters barely moved.
        denom = (delta**2 + eps).clamp(min=min_denom)
        om = w[n] / denom
        om = torch.nan_to_num(om, nan=0.0, posinf=0.0, neginf=0.0)
        om = torch.clamp(om, min=0.0, max=omega_max)
        omega[n] = om
    return omega


# ==========================================================================
# Continual learning runs
# ==========================================================================


@dataclass
class ContinualResult:
    task_accs_history: list[list[float]]
    task_accs_history_multihead: list[list[float]]
    final_task_accs: list[float]
    final_avg_acc: float
    final_task_accs_multihead: list[float]
    final_avg_acc_multihead: float
    method_name: str


def train_continual(
    tasks: list[Task],
    device: torch.device,
    *,
    base_lr: float,
    epochs_per_task: int,
    batch_size: int,
    method: str,  # "constant", "ewc", "rwalk"
    lam: float = 1000.0,
    fisher_num_batches: int = 100,
    si_eps: float = 1e-3,
    si_min_denom: float = 1e-2,
    si_omega_max: float = 10.0,
    grad_clip_norm: Optional[float] = 5.0,
    verbose: bool = True,
) -> ContinualResult:
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()

    # Online consolidation state for both EWC and RWalk.
    theta_star: Optional[dict[str, torch.Tensor]] = None
    importance: Optional[dict[str, torch.Tensor]] = None

    task_accs_history: list[list[float]] = []
    task_accs_history_multihead: list[list[float]] = []

    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        fisher_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)

        optimizer = optim.SGD(model.parameters(), lr=base_lr)

        if verbose:
            reg = "" if task_idx == 0 else f" (lam={lam:g})"
            print(f"  Task {task_idx + 1}/{len(tasks)}: LR={base_lr:g}, method={method}{reg}")

        if method == "rwalk":
            theta_start = _clone_named_params(model)
            w = _zeros_like_named_params(model)

        # Train on current task
        for _epoch in range(epochs_per_task):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)

                if method == "constant":
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = criterion(logits, y)
                    loss.backward()
                    optimizer.step()
                    continue

                if method == "ewc":
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x)
                    ce = criterion(logits, y)
                    reg = quadratic_penalty(model, theta_star, importance, lam)
                    loss = ce + reg
                    loss.backward()
                    if grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
                    continue

                if method == "rwalk":
                    # 1) CE gradient for path-integral importance
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x)
                    ce = criterion(logits, y)
                    ce.backward(retain_graph=False)

                    grad_ce: dict[str, torch.Tensor] = {}
                    for n, p in model.named_parameters():
                        if p.grad is None:
                            grad_ce[n] = torch.zeros_like(p)
                        else:
                            grad_ce[n] = torch.nan_to_num(
                                p.grad.detach(), nan=0.0, posinf=0.0, neginf=0.0
                            ).clone()

                    # 2) Add regularization gradient (from previous tasks)
                    reg = quadratic_penalty(model, theta_star, importance, lam)
                    if reg.requires_grad:
                        reg.backward()
                    if grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

                    params_before = _clone_named_params(model)
                    optimizer.step()

                    # 3) Path integral accumulation: w += -Δθ ⊙ g_ce
                    deltas = _named_param_delta(model, params_before)
                    for n in w:
                        d = torch.nan_to_num(deltas[n], nan=0.0, posinf=0.0, neginf=0.0)
                        w[n] = w[n] + (-d * grad_ce[n])
                    continue

                raise ValueError(f"Unknown method: {method}")

        # Consolidate after finishing the task
        if method in {"ewc", "rwalk"}:
            fisher = compute_fisher_diag(
                model, fisher_loader, device, num_batches=fisher_num_batches
            )
            if verbose:
                fs = _named_tensor_stats(fisher)
                print(
                    f"    fisher stats: mean|.|={fs['mean_abs']:.2e}, max|.|={fs['max_abs']:.2e}, l2={fs['l2']:.2e}"
                )

            if method == "ewc":
                importance = _add_named_tensors(importance, fisher, alpha_a=1.0, alpha_b=1.0)
                theta_star = _clone_named_params(model)
                if verbose and importance is not None:
                    ims = _named_tensor_stats(importance)
                    print(
                        f"    importance stats (online): mean|.|={ims['mean_abs']:.2e}, max|.|={ims['max_abs']:.2e}, l2={ims['l2']:.2e}"
                    )

            elif method == "rwalk":
                theta_end = _clone_named_params(model)
                omega = compute_si_omega(
                    w,
                    theta_start,
                    theta_end,
                    eps=si_eps,
                    min_denom=si_min_denom,
                    omega_max=si_omega_max,
                )
                imp_task = _add_named_tensors(fisher, omega, alpha_a=1.0, alpha_b=1.0)

                importance = _add_named_tensors(importance, imp_task, alpha_a=1.0, alpha_b=1.0)
                theta_star = theta_end
                if verbose:
                    os = _named_tensor_stats(omega)
                    ims = _named_tensor_stats(importance) if importance is not None else {"mean_abs": 0.0, "max_abs": 0.0, "l2": 0.0}
                    print(
                        f"    omega stats: mean|.|={os['mean_abs']:.2e}, max|.|={os['max_abs']:.2e}, l2={os['l2']:.2e}"
                    )
                    print(
                        f"    importance stats (online): mean|.|={ims['mean_abs']:.2e}, max|.|={ims['max_abs']:.2e}, l2={ims['l2']:.2e}"
                    )

        # Evaluate
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size=256)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, batch_size=256)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)

        if verbose:
            accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
            print(f"    → Accuracies: {accs_str}")
            accs_multi_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs_multi)])
            print(f"      Multi-head : {accs_multi_str}")

    final_task_accs = task_accs_history[-1]
    final_task_accs_multi = task_accs_history_multihead[-1]
    return ContinualResult(
        task_accs_history=task_accs_history,
        task_accs_history_multihead=task_accs_history_multihead,
        final_task_accs=final_task_accs,
        final_avg_acc=float(np.mean(final_task_accs)),
        final_task_accs_multihead=final_task_accs_multi,
        final_avg_acc_multihead=float(np.mean(final_task_accs_multi)),
        method_name=method,
    )


def train_joint(tasks: list[Task], device: torch.device, *, lr: float, epochs: int, batch_size: int):
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)

    for _epoch in range(epochs):
        train_epoch_simple(model, train_loader, optimizer, device, criterion)

    return evaluate_all_tasks(model, tasks, device)


# ==========================================================================
# Main experiment (mirrors mnist_continual_improved.py)
# ==========================================================================


def run_experiment():
    # Device setup (CUDA / MPS / CPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Create tasks
    print("\nCreating Split MNIST tasks...")
    tasks = create_tasks(num_tasks=5)
    for i, task in enumerate(tasks):
        print(f"  Task {i + 1}: classes {task.classes}, {len(task.train)} train, {len(task.test)} test")

    # Settings (kept similar to mnist_continual_improved.py)
    base_lr = 0.01
    epochs_per_task = 2
    batch_size = 128

    # Regularization hyperparams
    lam = 1000.0
    fisher_num_batches = 100
    si_eps = 1e-3

    # Joint training (upper bound)
    print("\nJoint training (upper bound)...")
    joint_accs = train_joint(
        tasks,
        device,
        lr=base_lr,
        epochs=epochs_per_task * len(tasks),
        batch_size=batch_size,
    )
    joint_avg = float(np.mean(joint_accs))
    print(f"  Joint average: {joint_avg*100:.1f}%")

    # Run methods
    methods = ["constant", "ewc", "rwalk"]
    results: dict[str, ContinualResult] = {}

    for method in methods:
        print(f"\n{'='*70}")
        print(f"Method: {method.upper()}")
        print("=" * 70)

        result = train_continual(
            tasks,
            device,
            base_lr=base_lr,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            method=method,
            lam=lam,
            fisher_num_batches=fisher_num_batches,
            si_eps=si_eps,
            verbose=True,
        )
        results[method] = result

    # ======================================================================
    # Visualization (kept close to mnist_continual_improved.py)
    # ======================================================================

    _, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Plot 1: Final task accuracies comparison
    ax = axes[0, 0]
    x = np.arange(len(tasks))
    width = 0.18
    colors = {"constant": "red", "ewc": "blue", "rwalk": "purple"}

    for i, (method, result) in enumerate(results.items()):
        offset = (i - len(results) / 2 + 0.5) * width
        ax.bar(
            x + offset,
            [a * 100 for a in result.final_task_accs],
            width,
            label=f"{method} ({result.final_avg_acc*100:.1f}%)",
            color=colors.get(method, "gray"),
            alpha=0.7,
        )

    ax.bar(
        x + (len(results) / 2 + 0.5) * width,
        [a * 100 for a in joint_accs],
        width,
        label=f"Joint ({joint_avg*100:.1f}%)",
        color="orange",
        alpha=0.7,
    )

    ax.set_xlabel("Task")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Final Task Accuracies")
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i+1}" for i in range(len(tasks))])
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 105)

    # Plot 2: Forgetting curves (per method)
    ax = axes[0, 1]
    for method, result in results.items():
        # Plot accuracy of Task 1 over time as a quick forgetting proxy
        t1_acc = [accs[0] for accs in result.task_accs_history]
        ax.plot(range(1, len(t1_acc) + 1), [a * 100 for a in t1_acc], "o-", label=method, linewidth=2)
    ax.set_xlabel("After Training on Task #")
    ax.set_ylabel("Task 1 Accuracy (%)")
    ax.set_title("Forgetting Proxy (Task 1 over time)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Plot 3: Full forgetting curves for EWC
    ax = axes[1, 0]
    if "ewc" in results:
        result = results["ewc"]
        for task_idx in range(len(tasks)):
            accs = []
            for after_task, all_accs in enumerate(result.task_accs_history):
                if task_idx <= after_task:
                    accs.append(all_accs[task_idx])
            if accs:
                x_vals = list(range(task_idx + 1, task_idx + 1 + len(accs)))
                ax.plot(x_vals, [a * 100 for a in accs], "o-", label=f"Task {task_idx + 1}", linewidth=2)
    ax.set_xlabel("After Training on Task #")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Forgetting (EWC)")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    # Plot 4: Summary comparison
    ax = axes[1, 1]
    method_names = list(results.keys()) + ["Joint"]
    avg_accs = [r.final_avg_acc * 100 for r in results.values()] + [joint_avg * 100]
    bar_colors = [colors.get(m, "gray") for m in results.keys()] + ["orange"]

    bars = ax.bar(range(len(method_names)), avg_accs, color=bar_colors, alpha=0.7)
    ax.set_xticks(range(len(method_names)))
    ax.set_xticklabels([m.replace("_", "\n") for m in method_names], fontsize=9)
    ax.set_ylabel("Average Accuracy (%)")
    ax.set_title("Method Comparison")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis="y")

    for bar, val in zip(bars, avg_accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    plt.savefig("mnist_continual_ewc_rwalk.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nVisualization saved to mnist_continual_ewc_rwalk.png")


if __name__ == "__main__":
    run_experiment()

