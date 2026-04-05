"""
Ablation Ladder: Cumulative Impact of Each Design Decision

Runs Split MNIST continual learning with progressively more improvements,
isolating each decision's contribution.

Ladder (each step adds one thing on top of the previous):
  Step 0: Baseline — Sequential CE + Adam (worst optimizer)         → ~19% SH, ~71% MH
  Step 1: + SGD instead of Adam (optimizer choice)                  → ~19% SH, ~97% MH
  Step 2: + BCE Task-Only (only train current task outputs)         → ~59% SH
  Step 3: + Prototype functional regularization (CE + KL-div)       → ~90% SH
  Step 4: + BCE (scaled ×C) instead of CE                           → ~90.4% SH
  Step 5: + 4 epochs instead of 2                                   → ~91% SH
  Upper bound: Joint training on all tasks simultaneously           → ~95% SH

Key insight from v1: CE Task-Only doesn't work (~19%) because softmax
competition still pushes old class probabilities down even when gradients
are masked. The original ~59% result was BCE Task-Only, where sigmoid
outputs are truly independent.

Each step is run with multiple seeds. Results are plotted as a bar chart
showing the cumulative ladder of improvements.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, ConcatDataset, Dataset
from torchvision import datasets, transforms
from tqdm import tqdm


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class Config:
    num_tasks: int = 5
    num_classes: int = 10
    batch_size: int = 128
    num_seeds: int = 3
    hidden_sizes: list = field(default_factory=lambda: [400, 200])
    # Prototype settings
    n_components: int = 10
    n_prototype_samples: int = 100
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)


CFG = Config()


# =============================================================================
# Device
# =============================================================================

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# =============================================================================
# Model
# =============================================================================

class SimpleMLP(nn.Module):
    def __init__(self, hidden_sizes=(400, 200), num_classes=10):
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


# =============================================================================
# Data
# =============================================================================

@dataclass
class Task:
    classes: list[int]
    train: Dataset
    test: Dataset


def get_mnist(train=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    return datasets.MNIST('./data', train=train, download=True, transform=transform)


def split_by_class(dataset, classes):
    indices = [i for i, (_, label) in enumerate(dataset) if label in classes]
    return Subset(dataset, indices)


def create_tasks(num_tasks=5):
    train_data = get_mnist(train=True)
    test_data = get_mnist(train=False)
    cpg = 10 // num_tasks
    tasks = []
    for t in range(num_tasks):
        cs = list(range(t * cpg, (t + 1) * cpg))
        tasks.append(Task(
            classes=cs,
            train=split_by_class(train_data, cs),
            test=split_by_class(test_data, cs),
        ))
    return tasks


def get_class_samples(dataset, target_class):
    samples = []
    for x, y in dataset:
        if y == target_class:
            samples.append(x.view(-1).numpy())
    return np.array(samples)


# =============================================================================
# Prototype Store (reused from prototype experiments)
# =============================================================================

@dataclass
class ClassPrototype:
    class_id: int
    mean: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray
    residual_variance: float
    n_samples: int


class PrototypeStore:
    def __init__(self, n_components: int = 10):
        self.n_components = n_components
        self.prototypes: dict[int, ClassPrototype] = {}
        self.total_samples: int = 0

    def compute_and_store(self, class_id: int, samples: np.ndarray):
        n = len(samples)
        self.total_samples += n
        mean = samples.mean(axis=0)
        centered = samples - mean
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        eigenvalues = (S ** 2) / (n - 1)
        k = min(self.n_components, len(eigenvalues))
        self.prototypes[class_id] = ClassPrototype(
            class_id=class_id,
            mean=mean,
            components=Vt[:k] * np.sqrt(eigenvalues[:k])[:, np.newaxis],
            eigenvalues=eigenvalues[:k],
            residual_variance=eigenvalues[k:].sum() if k < len(eigenvalues) else 0.0,
            n_samples=n,
        )

    def generate_samples(self, class_id: int, n_samples: int) -> np.ndarray:
        proto = self.prototypes[class_id]
        z = np.random.randn(n_samples, len(proto.eigenvalues))
        return proto.mean + z @ proto.components

    def get_samples_before_task(self, current_task_classes: list[int]) -> int:
        return sum(p.n_samples for cid, p in self.prototypes.items()
                   if cid not in current_task_classes)

    def get_all_seen_classes(self) -> list[int]:
        return list(self.prototypes.keys())


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    correct = total = 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)
    return correct / total if total else 0


@torch.no_grad()
def evaluate_multihead(model, dataloader, device, classes):
    model.eval()
    classes_t = torch.tensor(classes, device=device, dtype=torch.long)
    correct = total = 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits_task = model(x).index_select(1, classes_t)
        correct += (classes_t[logits_task.argmax(1)] == y).sum().item()
        total += x.size(0)
    return correct / total if total else 0


def eval_all(model, tasks, device, bs=256):
    sh = [evaluate(model, DataLoader(t.test, batch_size=bs), device) for t in tasks]
    mh = [evaluate_multihead(model, DataLoader(t.test, batch_size=bs), device, t.classes) for t in tasks]
    return sh, mh


# =============================================================================
# Training building blocks
# =============================================================================

def train_epoch_ce(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()


def train_epoch_bce_task_only(model, loader, optimizer, device, task_classes, num_classes=10):
    """BCE but only compute loss on current task's class outputs (freeze old heads)."""
    model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        y_oh = F.one_hot(y, num_classes).float()
        optimizer.zero_grad()
        logits = model(x)
        # Only compute BCE on current task's outputs — old class logits get no gradient
        logits_masked = logits[:, task_classes]
        targets_masked = y_oh[:, task_classes]
        # No scaling — matches original BCE Task-Only experiments
        loss = F.binary_cross_entropy_with_logits(logits_masked, targets_masked)
        loss.backward()
        optimizer.step()


def train_epoch_bce(model, loader, optimizer, device, num_classes=10):
    model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        y_oh = F.one_hot(y, num_classes).float()
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x), y_oh) * num_classes
        loss.backward()
        optimizer.step()


def train_epoch_ce_with_proto_reg(
    model, loader, optimizer, device,
    prototype_store, current_task_classes,
    stored_probs, stored_samples,
    samples_in_task,
):
    """CE + KL-div functional regularization on prototype samples."""
    model.train()
    criterion = nn.CrossEntropyLoss()

    samples_before = prototype_store.get_samples_before_task(current_task_classes)
    w = samples_before / (samples_before + samples_in_task) if samples_before > 0 else 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        ce_loss = criterion(model(x), y)

        reg_loss = torch.tensor(0.0, device=device)
        if stored_probs and w > 0:
            for cid, target_p in stored_probs.items():
                if cid in current_task_classes:
                    continue
                cur_logits = model(stored_samples[cid])
                reg_loss = reg_loss + F.kl_div(
                    F.log_softmax(cur_logits, dim=-1), target_p, reduction='batchmean')

        (ce_loss + w * reg_loss).backward()
        optimizer.step()


def train_epoch_bce_with_proto_reg(
    model, loader, optimizer, device,
    num_classes, prototype_store, current_task_classes,
    stored_probs, stored_samples, classes_seen_at_capture,
    samples_in_task,
):
    """Scaled BCE + BCE functional regularization on prototype samples."""
    model.train()

    samples_before = prototype_store.get_samples_before_task(current_task_classes)
    w = samples_before / (samples_before + samples_in_task) if samples_before > 0 else 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        y_oh = F.one_hot(y, num_classes).float()
        optimizer.zero_grad()
        bce_loss = F.binary_cross_entropy_with_logits(model(x), y_oh) * num_classes

        reg_loss = torch.tensor(0.0, device=device)
        if stored_probs and w > 0:
            for cid, captured_p in stored_probs.items():
                if cid in current_task_classes:
                    continue
                cur_probs = torch.sigmoid(model(stored_samples[cid]))
                target_p = torch.zeros_like(cur_probs)
                for c in range(num_classes):
                    if c in classes_seen_at_capture[cid]:
                        target_p[:, c] = captured_p[:, c]
                reg_loss = reg_loss + F.binary_cross_entropy(
                    cur_probs, target_p, reduction='mean') * num_classes

        (bce_loss + w * reg_loss).backward()
        optimizer.step()


# =============================================================================
# Ablation step runners
# =============================================================================

@dataclass
class StepResult:
    name: str
    single_head: float   # mean over seeds
    multi_head: float
    single_head_std: float
    multi_head_std: float
    per_task: list[float]  # mean per-task single-head


def _run_seeds(run_fn, num_seeds, tasks, device):
    """Run a function over multiple seeds and aggregate."""
    sh_all, mh_all, pt_all = [], [], []
    for seed in range(num_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        sh, mh = run_fn(tasks, device, seed)
        sh_all.append(np.mean(sh))
        mh_all.append(np.mean(mh))
        pt_all.append(sh)
    return StepResult(
        name="", single_head=np.mean(sh_all), multi_head=np.mean(mh_all),
        single_head_std=np.std(sh_all), multi_head_std=np.std(mh_all),
        per_task=np.mean(pt_all, axis=0).tolist(),
    )


# --- Step 0: CE + Adam (worst optimizer) ---

def run_step0(tasks, device, seed):
    model = SimpleMLP().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    for task in tasks:
        loader = DataLoader(task.train, batch_size=CFG.batch_size, shuffle=True)
        for _ in range(2):
            train_epoch_ce(model, loader, optimizer, device)
    return eval_all(model, tasks, device)


# --- Step 1: CE + SGD (better optimizer) ---

def run_step1(tasks, device, seed):
    model = SimpleMLP().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    for task in tasks:
        loader = DataLoader(task.train, batch_size=CFG.batch_size, shuffle=True)
        for _ in range(2):
            train_epoch_ce(model, loader, optimizer, device)
    return eval_all(model, tasks, device)


# --- Step 2: BCE Task-Only + SGD (output protection) ---

def run_step2(tasks, device, seed):
    model = SimpleMLP().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    for task in tasks:
        loader = DataLoader(task.train, batch_size=CFG.batch_size, shuffle=True)
        for _ in range(2):
            train_epoch_bce_task_only(model, loader, optimizer, device, task.classes)
    return eval_all(model, tasks, device)


# --- Step 3: CE + SGD + Prototype Reg (the big jump) ---

def run_step3(tasks, device, seed):
    model = SimpleMLP().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    proto_store = PrototypeStore(CFG.n_components)
    stored_samples, stored_probs = {}, {}
    train_data_full = get_mnist(train=True)

    for task_idx, task in enumerate(tasks):
        loader = DataLoader(task.train, batch_size=CFG.batch_size, shuffle=True)
        for _ in range(2):
            if task_idx == 0 or not stored_probs:
                train_epoch_ce(model, loader, optimizer, device)
            else:
                train_epoch_ce_with_proto_reg(
                    model, loader, optimizer, device,
                    proto_store, task.classes, stored_probs, stored_samples,
                    samples_in_task=len(task.train))

        # Store prototypes
        for cid in task.classes:
            proto_store.compute_and_store(cid, get_class_samples(train_data_full, cid))

        # Capture probs on generated samples for all seen classes
        for cid in proto_store.get_all_seen_classes():
            gen = proto_store.generate_samples(cid, CFG.n_prototype_samples)
            t = torch.tensor(gen, dtype=torch.float32).to(device)
            stored_samples[cid] = t
            model.eval()
            with torch.no_grad():
                stored_probs[cid] = F.softmax(model(t), dim=-1)

    return eval_all(model, tasks, device)


# --- Step 4: BCE (scaled) + SGD + Prototype Reg ---

def run_step4(tasks, device, seed):
    nc = CFG.num_classes
    model = SimpleMLP(num_classes=nc).to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    proto_store = PrototypeStore(CFG.n_components)
    stored_samples, stored_probs = {}, {}
    classes_seen_at_capture: dict[int, set[int]] = {}
    all_seen: set[int] = set()
    train_data_full = get_mnist(train=True)

    for task_idx, task in enumerate(tasks):
        loader = DataLoader(task.train, batch_size=CFG.batch_size, shuffle=True)
        for _ in range(2):
            if task_idx == 0 or not stored_probs:
                train_epoch_bce(model, loader, optimizer, device, nc)
            else:
                train_epoch_bce_with_proto_reg(
                    model, loader, optimizer, device, nc,
                    proto_store, task.classes, stored_probs, stored_samples,
                    classes_seen_at_capture, samples_in_task=len(task.train))

        all_seen.update(task.classes)
        for cid in task.classes:
            proto_store.compute_and_store(cid, get_class_samples(train_data_full, cid))

        for cid in proto_store.get_all_seen_classes():
            gen = proto_store.generate_samples(cid, CFG.n_prototype_samples)
            t = torch.tensor(gen, dtype=torch.float32).to(device)
            stored_samples[cid] = t
            model.eval()
            with torch.no_grad():
                stored_probs[cid] = torch.sigmoid(model(t))
            classes_seen_at_capture[cid] = set(all_seen)

    return eval_all(model, tasks, device)


# --- Step 5: BCE (scaled) + SGD + Prototype Reg + 4 epochs ---

def run_step5(tasks, device, seed):
    nc = CFG.num_classes
    model = SimpleMLP(num_classes=nc).to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    proto_store = PrototypeStore(CFG.n_components)
    stored_samples, stored_probs = {}, {}
    classes_seen_at_capture: dict[int, set[int]] = {}
    all_seen: set[int] = set()
    train_data_full = get_mnist(train=True)

    for task_idx, task in enumerate(tasks):
        loader = DataLoader(task.train, batch_size=CFG.batch_size, shuffle=True)
        for _ in range(4):  # 4 epochs instead of 2
            if task_idx == 0 or not stored_probs:
                train_epoch_bce(model, loader, optimizer, device, nc)
            else:
                train_epoch_bce_with_proto_reg(
                    model, loader, optimizer, device, nc,
                    proto_store, task.classes, stored_probs, stored_samples,
                    classes_seen_at_capture, samples_in_task=len(task.train))

        all_seen.update(task.classes)
        for cid in task.classes:
            proto_store.compute_and_store(cid, get_class_samples(train_data_full, cid))

        for cid in proto_store.get_all_seen_classes():
            gen = proto_store.generate_samples(cid, CFG.n_prototype_samples)
            t = torch.tensor(gen, dtype=torch.float32).to(device)
            stored_samples[cid] = t
            model.eval()
            with torch.no_grad():
                stored_probs[cid] = torch.sigmoid(model(t))
            classes_seen_at_capture[cid] = set(all_seen)

    return eval_all(model, tasks, device)


# --- Upper bound: Joint training ---

def run_joint(tasks, device, seed):
    model = SimpleMLP().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    all_train = ConcatDataset([t.train for t in tasks])
    loader = DataLoader(all_train, batch_size=CFG.batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    for _ in range(10):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            optimizer.step()
    return eval_all(model, tasks, device)


# =============================================================================
# Visualization
# =============================================================================

def plot_ladder(results: list[StepResult], output_dir: Path):
    basename = Path(__file__).stem

    # --- Bar chart: cumulative ladder ---
    fig, ax = plt.subplots(figsize=(12, 6))
    names = [r.name for r in results]
    vals = [r.single_head * 100 for r in results]
    stds = [r.single_head_std * 100 for r in results]

    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(results)))
    bars = ax.bar(range(len(results)), vals, yerr=stds, capsize=4,
                  color=colors, edgecolor='black', linewidth=0.5)

    # Add value labels
    for bar, v, s in zip(bars, vals, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 1,
                f'{v:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Add delta annotations between consecutive bars
    for i in range(1, len(results)):
        delta = vals[i] - vals[i - 1]
        if abs(delta) > 0.3:
            sign = '+' if delta > 0 else ''
            mid_y = (vals[i - 1] + vals[i]) / 2
            ax.annotate(f'{sign}{delta:.1f}pp',
                        xy=(i - 0.5, mid_y), fontsize=8, color='red',
                        ha='center', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7))

    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Single-Head Accuracy (%)')
    ax.set_title('Ablation Ladder: Cumulative Impact of Each Decision\n(Split MNIST, 5 tasks)')
    ax.set_ylim(0, 105)
    ax.axhline(y=results[-1].single_head * 100, color='gray', linestyle='--', alpha=0.3,
               label=f'Joint upper bound: {results[-1].single_head * 100:.1f}%')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_dir / f'{basename}_ladder.png', dpi=150)
    plt.close(fig)
    print(f"Saved: {output_dir / f'{basename}_ladder.png'}")

    # --- Per-task breakdown ---
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(CFG.num_tasks)
    width = 0.8 / len(results)
    for i, r in enumerate(results):
        offset = (i - len(results) / 2 + 0.5) * width
        ax.bar(x + offset, [a * 100 for a in r.per_task], width,
               label=r.name, color=colors[i], edgecolor='black', linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([f'Task {i+1}\n({i*2},{i*2+1})' for i in range(CFG.num_tasks)])
    ax.set_ylabel('Single-Head Accuracy (%)')
    ax.set_title('Per-Task Accuracy Across Ablation Steps')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_dir / f'{basename}_per_task.png', dpi=150)
    plt.close(fig)
    print(f"Saved: {output_dir / f'{basename}_per_task.png'}")

    # --- Multi-head comparison ---
    fig, ax = plt.subplots(figsize=(12, 5))
    sh_vals = [r.single_head * 100 for r in results]
    mh_vals = [r.multi_head * 100 for r in results]
    x = np.arange(len(results))
    w = 0.35
    ax.bar(x - w/2, sh_vals, w, label='Single-Head', color='steelblue', edgecolor='black', linewidth=0.5)
    ax.bar(x + w/2, mh_vals, w, label='Multi-Head', color='coral', edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Single-Head vs Multi-Head Accuracy')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_dir / f'{basename}_sh_vs_mh.png', dpi=150)
    plt.close(fig)
    print(f"Saved: {output_dir / f'{basename}_sh_vs_mh.png'}")


def print_table(results: list[StepResult]):
    print("\n" + "=" * 85)
    print(f"{'Step':<45} {'Single-Head':>12} {'Multi-Head':>12} {'Delta':>10}")
    print("=" * 85)
    prev = 0.0
    for r in results:
        delta = r.single_head * 100 - prev
        d_str = f"+{delta:.1f}pp" if prev > 0 else "—"
        print(f"{r.name:<45} {r.single_head*100:>8.1f}% ± {r.single_head_std*100:.1f}"
              f"  {r.multi_head*100:>8.1f}% ± {r.multi_head_std*100:.1f}"
              f"  {d_str:>10}")
        prev = r.single_head * 100
    print("=" * 85)


# =============================================================================
# Main
# =============================================================================

def main():
    device = get_device()
    print(f"Device: {device}")

    tasks = create_tasks(CFG.num_tasks)
    print(f"Created {len(tasks)} Split MNIST tasks\n")

    steps = [
        ("Step 0: CE + Adam\n(worst baseline)", run_step0),
        ("Step 1: CE + SGD\n(optimizer fix)", run_step1),
        ("Step 2: BCE Task-Only\n+ SGD", run_step2),
        ("Step 3: CE + SGD\n+ Proto-Reg", run_step3),
        ("Step 4: BCE (scaled)\n+ SGD + Proto-Reg", run_step4),
        ("Step 5: BCE (scaled)\n+ SGD + Proto-Reg\n+ 4 epochs", run_step5),
        ("Upper Bound:\nJoint Training", run_joint),
    ]

    results: list[StepResult] = []
    for name, fn in steps:
        print(f"Running: {name.replace(chr(10), ' ')} ...")
        r = _run_seeds(fn, CFG.num_seeds, tasks, device)
        r.name = name
        results.append(r)
        print(f"  → Single-head: {r.single_head*100:.1f}% ± {r.single_head_std*100:.1f}")
        print(f"  → Multi-head:  {r.multi_head*100:.1f}% ± {r.multi_head_std*100:.1f}")
        print()

    print_table(results)
    plot_ladder(results, CFG.output_dir)
    print("\nDone!")


if __name__ == "__main__":
    main()
