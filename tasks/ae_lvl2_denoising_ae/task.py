"""
Convolutional Denoising Autoencoder on MNIST
Adds Gaussian noise, trains Conv encoder/decoder, evaluates with MSE & R2.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("xpu" if torch.xpu.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ── metadata / utils ─────────────────────────────────────────────────

def get_task_metadata():
    return {
        "task_name": "denoising_autoencoder",
        "task_type": "reconstruction",
        "input_shape": [1, 28, 28],
        "description": "Convolutional denoising autoencoder for MNIST",
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def get_device():
    return DEVICE


# ── noise helper ──────────────────────────────────────────────────────

def corrupt(images, noise_factor=0.5):
    """Add Gaussian noise and clamp to [0, 1]."""
    return torch.clamp(images + noise_factor * torch.randn_like(images), 0.0, 1.0)


# ── data ──────────────────────────────────────────────────────────────

def make_dataloaders(batch_size=128, val_frac=0.2):
    tf = transforms.ToTensor()  # no normalisation — we need pixel values in [0,1]

    full_ds = datasets.MNIST(root="./data", train=True, download=True, transform=tf)
    n = len(full_ds)
    idx = np.random.permutation(n)
    split = int(n * val_frac)
    val_idx, train_idx = idx[:split], idx[split:]

    train_dl = DataLoader(Subset(full_ds, train_idx), batch_size=batch_size,
                          shuffle=True, num_workers=0)
    val_dl   = DataLoader(Subset(full_ds, val_idx), batch_size=batch_size,
                          shuffle=False, num_workers=0)
    print(f"  Train: {len(train_idx)}, Val: {len(val_idx)}")
    return train_dl, val_dl


# ── model ─────────────────────────────────────────────────────────────

class ConvDAE(nn.Module):
    """Conv encoder -> ConvTranspose decoder with sigmoid output."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),   # 28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                   # 14x14
            nn.Conv2d(32, 64, 3, padding=1),   # 14x14
            nn.ReLU(),
            nn.MaxPool2d(2),                   # 7x7
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2),  # 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 2, stride=2),   # 28x28
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def build_model():
    model = ConvDAE().to(DEVICE)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"  ConvDAE params: {n_p}")
    return model


# ── training ──────────────────────────────────────────────────────────

def train(model, train_dl, val_dl, epochs=20, lr=1e-3, noise_factor=0.5):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    t_losses, v_losses = [], []

    for ep in range(1, epochs + 1):
        # train
        model.train()
        run = 0.0
        for imgs, _ in train_dl:
            imgs = imgs.to(DEVICE)
            noisy = corrupt(imgs, noise_factor)
            optimizer.zero_grad()
            loss = criterion(model(noisy), imgs)
            loss.backward()
            optimizer.step()
            run += loss.item()
        t_losses.append(run / len(train_dl))

        # val
        model.eval()
        vr = 0.0
        with torch.no_grad():
            for imgs, _ in val_dl:
                imgs = imgs.to(DEVICE)
                noisy = corrupt(imgs, noise_factor)
                vr += criterion(model(noisy), imgs).item()
        v_losses.append(vr / len(val_dl))

        print(f"  Ep {ep:2d}/{epochs}  train_loss={t_losses[-1]:.4f}  "
              f"val_loss={v_losses[-1]:.4f}")

    return t_losses, v_losses


# ── evaluation ────────────────────────────────────────────────────────

def evaluate(model, loader, noise_factor=0.5):
    """Return metrics dict and collected arrays (noisy, recon, clean)."""
    model.eval()
    all_clean, all_recon = [], []
    tot_loss = 0.0
    criterion = nn.MSELoss()

    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(DEVICE)
            noisy = corrupt(imgs, noise_factor)
            recon = model(noisy)
            tot_loss += criterion(recon, imgs).item()
            all_clean.append(imgs.cpu().numpy())
            all_recon.append(recon.cpu().numpy())

    clean = np.concatenate(all_clean)
    recon = np.concatenate(all_recon)
    mse = mean_squared_error(clean.flatten(), recon.flatten())
    r2  = r2_score(clean.flatten(), recon.flatten())

    return {"loss": tot_loss / len(loader), "mse": mse, "r2": r2}


# ── prediction ────────────────────────────────────────────────────────

def predict(model, loader, noise_factor=0.5, n=8):
    """Return first n (noisy, reconstructed, clean) image tensors."""
    model.eval()
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(DEVICE)
            noisy = corrupt(imgs, noise_factor)
            recon = model(noisy)
            return noisy[:n].cpu(), recon[:n].cpu(), imgs[:n].cpu()


# ── artifacts ─────────────────────────────────────────────────────────

def save_artifacts(model, t_losses, v_losses, metrics,
                   noisy, recon, clean, out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pth"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # image grid: noisy | recon | clean  (side by side per row)
    rows = []
    for i in range(min(8, noisy.size(0))):
        rows.append(torch.cat([noisy[i], recon[i], clean[i]], dim=2))
    grid = torch.cat(rows, dim=1)
    save_image(grid, os.path.join(out_dir, "denoising_grid.png"))

    # loss curves
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_losses, label="Train")
    ax.plot(v_losses, label="Val")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.legend(); ax.set_title("Training Curves")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=100)
    plt.close(fig)

    print(f"  Artifacts -> {out_dir}/")


# ── main ──────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print(" Convolutional Denoising Autoencoder — MNIST")
    print("=" * 55)
    set_seed(42)

    NOISE = 0.5
    EPOCHS = 20

    print("\n--- Data ---")
    train_dl, val_dl = make_dataloaders(batch_size=128)

    print("\n--- Model ---")
    model = build_model()

    print("\n--- Training ---")
    t_losses, v_losses = train(model, train_dl, val_dl,
                               epochs=EPOCHS, noise_factor=NOISE)

    print("\n--- Evaluation ---")
    tr = evaluate(model, train_dl, NOISE)
    vl = evaluate(model, val_dl, NOISE)
    for tag, m in [("Train", tr), ("Val", vl)]:
        print(f"  {tag}  mse={m['mse']:.4f}  r2={m['r2']:.4f}")

    noisy, recon, clean = predict(model, val_dl, NOISE)
    save_artifacts(model, t_losses, v_losses, vl, noisy, recon, clean)

    # quality checks
    print("\n--- Quality Checks ---")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        tag = "PASS" if cond else "FAIL"
        print(f"  [{tag}] {msg}")
        ok = ok and cond

    chk(tr["r2"] > 0.80, f"train R2 > 0.80  ({tr['r2']:.4f})")
    chk(vl["r2"] > 0.70, f"val   R2 > 0.70  ({vl['r2']:.4f})")
    chk(vl["mse"] < 0.10, f"val  MSE < 0.10  ({vl['mse']:.4f})")
    chk(t_losses[-1] < t_losses[0],
        f"loss decreased ({t_losses[0]:.4f} -> {t_losses[-1]:.4f})")
    r2_gap = abs(tr["r2"] - vl["r2"])
    chk(r2_gap < 0.15, f"R2 gap < 0.15  ({r2_gap:.4f})")

    print()
    if ok:
        print("All checks passed!")
        return 0
    else:
        print("Some checks FAILED.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
