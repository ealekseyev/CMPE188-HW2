"""
Train a LeNet-style CNN with data augmentation, LR scheduling, and confusion-matrix viz.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ── metadata / utils ─────────────────────────────────────────────────

def get_task_metadata():
    return {
        "task_name": "lenet_mnist",
        "task_type": "classification",
        "num_classes": 10,
        "input_shape": [1, 28, 28],
        "description": "LeNet-5 CNN trained on MNIST with augmentation",
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return DEVICE


# ── data

def make_dataloaders(batch_size=64, val_frac=0.15, num_workers=0):
    """MNIST with random-affine augmentation for training"""
    aug_tf = transforms.Compose([
        transforms.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    plain_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    full_ds = datasets.MNIST(root="./data", train=True, download=True, transform=aug_tf)
    n_val = int(len(full_ds) * val_frac)
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))

    # for val/eval we want no augmentation
    plain_ds = datasets.MNIST(root="./data", train=True, download=True, transform=plain_tf)

    # eval loaders (no augmentation)
    train_eval_ds = Subset(plain_ds, train_ds.indices)
    val_eval_ds   = Subset(plain_ds, val_ds.indices)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_eval_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False,
                                   num_workers=num_workers, pin_memory=True)

    print(f"  Train: {n_train}  Val: {n_val}")
    return train_loader, val_loader, train_eval_loader


# ── model ─────────────────────────────────────────────────────────────

class LeNet5(nn.Module):
    """Classic LeNet-5 adapted for 28x28 single-channel input."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2),   # -> 6x28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                  # -> 6x14x14
            nn.Conv2d(6, 16, 5),              # -> 16x10x10
            nn.ReLU(),
            nn.MaxPool2d(2),                  # -> 16x5x5
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def build_model(num_classes=10):
    model = LeNet5(num_classes).to(DEVICE)
    print(f"  LeNet5 params: {sum(p.numel() for p in model.parameters())}")
    return model



def train(model, train_loader, val_loader, epochs=20, lr=1e-3, wd=1e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for ep in range(1, epochs + 1):
        model.train()
        run_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            run_loss += loss.item()
        scheduler.step()

        avg_loss = run_loss / len(train_loader)
        val_m = evaluate(model, val_loader)
        history["train_loss"].append(avg_loss)
        history["val_loss"].append(val_m["loss"])
        history["val_acc"].append(val_m["accuracy"])

        print(f"  Ep {ep:2d}/{epochs}  train_loss={avg_loss:.4f}  "
              f"val_loss={val_m['loss']:.4f}  val_acc={val_m['accuracy']:.4f}")

    return history



def evaluate(model, loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    tot_loss, preds, targets = 0.0, [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out = model(imgs)
            tot_loss += criterion(out, labels).item()
            preds.extend(out.argmax(1).cpu().numpy())
            targets.extend(labels.cpu().numpy())
    return {
        "loss": tot_loss / len(loader),
        "accuracy": accuracy_score(targets, preds),
        "preds": np.array(preds),
        "targets": np.array(targets),
    }


def predict(model, loader):
    model.eval()
    preds, probs = [], []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(DEVICE)
            out = model(imgs)
            preds.extend(out.argmax(1).cpu().numpy())
            probs.extend(torch.softmax(out, 1).cpu().numpy())
    return np.array(preds), np.array(probs)


# ── artifacts ─────────────────────────────────────────────────────────

def save_artifacts(model, metrics, preds, targets, out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)

    # model weights
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pth"))

    # metrics json (exclude numpy arrays)
    saveable = {k: v for k, v in metrics.items()
                if not isinstance(v, np.ndarray)}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(saveable, f, indent=2)

    # confusion matrix image
    cm = confusion_matrix(targets, preds)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix — MNIST")
    ticks = range(10)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    thresh = cm.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=120)
    plt.close(fig)

    print(f"  Artifacts -> {out_dir}/")


# ── main ──────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print(" LeNet-5 on MNIST")
    print("=" * 55)
    meta = get_task_metadata()
    set_seed(42)

    print("\n--- Data ---")
    train_loader, val_loader, train_eval_loader = make_dataloaders(batch_size=64)

    print("\n--- Model ---")
    model = build_model(num_classes=meta["num_classes"])

    print("\n--- Training ---")
    history = train(model, train_loader, val_loader, epochs=20, lr=1e-3)

    print("\n--- Final Eval ---")
    tr = evaluate(model, train_eval_loader)
    vl = evaluate(model, val_loader)
    print(f"  Train acc={tr['accuracy']:.4f}  loss={tr['loss']:.4f}")
    print(f"  Val   acc={vl['accuracy']:.4f}  loss={vl['loss']:.4f}")

    save_artifacts(model, {**{"train_acc": tr["accuracy"], "train_loss": tr["loss"],
                               "val_acc": vl["accuracy"], "val_loss": vl["loss"]},
                           **{f"hist_{k}": v for k, v in history.items()}},
                   vl["preds"], vl["targets"])

    # quality checks
    print("\n--- Quality Checks ---")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        s = "PASS" if cond else "FAIL"
        print(f"  [{s}] {msg}")
        ok = ok and cond

    chk(tr["accuracy"] > 0.98,  f"train acc > 0.98  ({tr['accuracy']:.4f})")
    chk(vl["accuracy"] > 0.98,  f"val   acc > 0.98  ({vl['accuracy']:.4f})")
    chk(vl["loss"] < 0.05,      f"val  loss < 0.05  ({vl['loss']:.4f})")
    gap = abs(tr["accuracy"] - vl["accuracy"])
    chk(gap < 0.02,             f"acc gap   < 0.02  ({gap:.4f})")

    print()
    if ok:
        print("All checks passed!")
        return 0
    else:
        print("Some checks FAILED.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
