"""
MLP Classifier with BatchNorm and Dropout
Uses nn.Module + autograd on synthetic 3-class data with non-linear boundaries.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_task_metadata():
    return {
        "task_name": "mlp_autograd_modules",
        "task_type": "classification",
        "input_type": "tabular",
        "output_type": "multiclass",
        "description": "MLP with dropout/batchnorm on synthetic 3-class data",
        "metrics": ["accuracy", "precision", "recall", "f1", "loss"],
        "default_epochs": 50,
        "default_lr": 1e-3,
    }


def set_seed(seed=42):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Return the current compute device."""
    return DEVICE


#  data

def make_dataloaders(n_samples=1000, n_features=20, n_classes=3,
                     batch_size=64, val_split=0.2):
    """
    Generate synthetic classification data with non-linear decision boundaries
    and return train/val DataLoaders.
    """
    X = np.random.randn(n_samples, n_features).astype(np.float32)

    # non-linear scoring function using several features
    scores = (
        0.6 * X[:, 0]
        + 0.4 * X[:, 1] ** 2
        - 0.3 * X[:, 2] * X[:, 3]
        + 0.25 * np.sin(X[:, 4] * 2)
        + 0.15 * np.abs(X[:, 5])
        + np.random.randn(n_samples) * 0.1
    )

    # bucket into 3 classes
    y = np.digitize(scores, bins=[-0.8, 0.8]) 	# yields 0, 1, or 2

    # standardize features
    mu, sigma = X.mean(axis=0), X.std(axis=0) + 1e-8
    X = (X - mu) / sigma

    # shuffle and split
    idx = np.random.permutation(n_samples)
    cut = int(n_samples * (1 - val_split))
    train_idx, val_idx = idx[:cut], idx[cut:]

    train_ds = TensorDataset(torch.from_numpy(X[train_idx]),
                             torch.from_numpy(y[train_idx]).long())
    val_ds = TensorDataset(torch.from_numpy(X[val_idx]),
                           torch.from_numpy(y[val_idx]).long())

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(f"  Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
    for c in range(n_classes):
        cnt = int((y[train_idx] == c).sum())
        print(f"  Class {c} in train: {cnt}")

    return train_dl, val_dl



class MLPClassifier(nn.Module):
    #Configurable MLP with BatchNorm + Dropout.

    def __init__(self, in_features, hidden_sizes, n_classes,
                 drop_rate=0.4, use_bn=True):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            if use_bn:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(drop_rate))
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(in_features=20, hidden_sizes=None, n_classes=3,
                drop_rate=0.4, use_bn=True, lr=1e-3):
    """Instantiate model + optimizer and move to device"""
    if hidden_sizes is None:
        hidden_sizes = [128, 64, 32]

    model = MLPClassifier(in_features, hidden_sizes, n_classes,
                          drop_rate=drop_rate, use_bn=use_bn).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params}")
    return model, optimizer



def train(model, loader, optimizer, criterion, epochs=50, log_every=10):
    """Train the model and return per-epoch loss list."""
    loss_hist = []
    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        n_batch = 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running += loss.item()
            n_batch += 1
        avg = running / n_batch
        loss_hist.append(avg)
        if ep % log_every == 0:
            print(f"  Epoch {ep:3d}/{epochs} — loss {avg:.4f}")
    return loss_hist



def evaluate(model, loader, criterion):
    """Evaluate model; return dict of metrics."""
    model.eval()
    total_loss = 0.0
    preds_all, labels_all = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            total_loss += criterion(out, yb).item()
            preds_all.extend(out.argmax(1).cpu().numpy())
            labels_all.extend(yb.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc = np.mean(np.array(preds_all) == np.array(labels_all))
    prec = precision_score(labels_all, preds_all, average="weighted", zero_division=0)
    rec = recall_score(labels_all, preds_all, average="weighted", zero_division=0)
    f1 = f1_score(labels_all, preds_all, average="weighted", zero_division=0)

    return {"loss": avg_loss, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1}



def predict(model, X_np):
    """Return predicted class labels for a numpy array."""
    model.eval()
    t = torch.from_numpy(X_np).float().to(DEVICE)
    with torch.no_grad():
        return model(t).argmax(1).cpu().numpy()



def save_artifacts(model, metrics, out_dir="output"):
    """Persist model weights, metrics json, and architecture summary."""
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), p / "model.pt")
    with open(p / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(p / "architecture.txt", "w") as f:
        f.write(str(model))
    print(f"  Artifacts saved to {p}")


def main():
    print("=" * 55)
    print(" MLP Classifier — BatchNorm + Dropout (autograd)")
    print("=" * 55)

    meta = get_task_metadata()
    print(f"Task: {meta['task_name']}  |  Type: {meta['task_type']}")
    set_seed(42)

    # hyperparams
    N_SAMPLES, N_FEAT, N_CLS = 1000, 20, 3
    HIDDEN = [128, 64, 32]
    BATCH, EPOCHS, LR, DROP = 64, 50, 1e-3, 0.4

    print("\n Data ")
    train_dl, val_dl = make_dataloaders(
        n_samples=N_SAMPLES, n_features=N_FEAT, n_classes=N_CLS,
        batch_size=BATCH, val_split=0.2)

    print("\n--- Model ---")
    model, optimizer = build_model(
        in_features=N_FEAT, hidden_sizes=HIDDEN, n_classes=N_CLS,
        drop_rate=DROP, lr=LR)

    criterion = nn.CrossEntropyLoss()

    print("\n--- Training ---")
    losses = train(model, train_dl, optimizer, criterion,
                   epochs=EPOCHS, log_every=10)

    print("\n--- Evaluation ---")
    tr = evaluate(model, train_dl, criterion)
    vl = evaluate(model, val_dl, criterion)

    for label, m in [("Train", tr), ("Val", vl)]:
        print(f"  {label}  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}  loss={m['loss']:.4f}")

    # save
    save_artifacts(model, {"train": tr, "val": vl})

    # ── quality checks ────────────────────────────────────────────────
    print("\n--- Quality Checks ---")
    ok = True

    def check(cond, msg):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {msg}")
        ok = ok and cond

    check(tr["accuracy"] > 0.80,
          f"train acc > 0.80  ({tr['accuracy']:.4f})")
    check(vl["accuracy"] > 0.70,
          f"val   acc > 0.70  ({vl['accuracy']:.4f})")
    check(vl["f1"] > 0.70,
          f"val   f1  > 0.70  ({vl['f1']:.4f})")
    check(vl["accuracy"] >= tr["accuracy"] - 0.15,
          f"no severe overfit ({vl['accuracy']:.4f} >= {tr['accuracy'] - 0.15:.4f})")
    check(losses[-1] < losses[0],
          f"loss decreased ({losses[0]:.4f} -> {losses[-1]:.4f})")

    print()
    if ok:
        print("All checks passed!")
        return 0
    else:
        print("Some checks FAILED.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
