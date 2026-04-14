"""
Bidirectional LSTM Sentiment Classifier
Embedding, BiLSTM, FC with custom vocabulary, padding, and early stopping.
Uses a small hardcoded dataset of movie-review sentences.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from pathlib import Path

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_task_metadata():
    return {
        "task_name": "lstm_sentiment",
        "task_type": "binary_classification",
        "input_type": "text",
        "output_type": "binary",
        "description": "Bidirectional LSTM sentiment classifier with custom tokenizer",
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return DEVICE



class Vocab:
    """Minimal word-level vocabulary with <PAD> and <UNK> tokens."""

    PAD, UNK = "<PAD>", "<UNK>"

    def __init__(self, max_words=5000, min_count=1):
        self.max_words = max_words
        self.min_count = min_count
        self.w2i = {self.PAD: 0, self.UNK: 1}
        self.i2w = {0: self.PAD, 1: self.UNK}

    # simple whitespace tokenizer
    @staticmethod
    def tokenize(text):
        return text.lower().split()

    def fit(self, texts):
        """Build vocab from a list of raw strings."""
        counts = Counter()
        for t in texts:
            counts.update(self.tokenize(t))
        for word, freq in sorted(counts.items(), key=lambda x: -x[1]):
            if freq < self.min_count:
                continue
            if len(self.w2i) >= self.max_words:
                break
            idx = len(self.w2i)
            self.w2i[word] = idx
            self.i2w[idx] = word

    def encode(self, text, max_len):
        """Encode text -> list[int] with truncation & padding."""
        ids = [self.w2i.get(w, 1) for w in self.tokenize(text)]
        ids = ids[:max_len]
        ids += [0] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.w2i)



class ReviewDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=50):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        ids = self.vocab.encode(self.texts[i], self.max_len)
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(self.labels[i], dtype=torch.float32))



_POSITIVE = [
    "This movie was absolutely fantastic and I loved every moment of it",
    "Great performances and a very engaging storyline throughout",
    "One of the best films this year with stunning visuals",
    "An incredible experience that left me wanting more",
    "The acting was superb and the direction was flawless",
    "Truly a wonderful movie with a heartfelt message",
    "A beautiful story told with amazing cinematography",
    "Outstanding cast and brilliant writing from start to finish",
    "I was completely absorbed by the plot and characters",
    "Highly recommend this film to anyone who loves drama",
    "The soundtrack perfectly complemented the emotional scenes",
    "A masterpiece of modern cinema that deserves all the praise",
    "Captivating from the opening scene to the credits",
    "A joyful and uplifting film that made me smile",
    "Excellent pacing and wonderful character development",
]

_NEGATIVE = [
    "This was one of the worst movies I have ever watched",
    "Terrible acting combined with a boring predictable plot",
    "A complete waste of time and money at the cinema",
    "The script was awful and the pacing was painfully slow",
    "I could not stay awake through this dull disaster",
    "Very disappointing with absolutely no redeeming qualities",
    "Poor direction and weak performances from the entire cast",
    "The worst movie experience I have had in a long time",
    "Dreadful from beginning to end with no saving grace",
    "I regret spending my evening on this terrible film",
    "Lazy writing and uninspired direction ruined any potential",
    "An absolute mess that fails on every level possible",
    "Boring characters and a plot that goes absolutely nowhere",
    "So bad that I walked out halfway through the movie",
    "A painful and cringe-worthy attempt at filmmaking",
]


def make_dataloaders(batch_size=8, max_len=50, train_ratio=0.8):
    """Build vocab and return train/val loaders plus the vocab object."""
    texts = _POSITIVE + _NEGATIVE
    labels = [1] * len(_POSITIVE) + [0] * len(_NEGATIVE)

    # shuffle deterministically
    idx = np.random.permutation(len(texts))
    texts = [texts[i] for i in idx]
    labels = [labels[i] for i in idx]

    vocab = Vocab(max_words=1000, min_count=1)
    vocab.fit(texts)

    split = int(len(texts) * train_ratio)
    train_ds = ReviewDataset(texts[:split], labels[:split], vocab, max_len)
    val_ds   = ReviewDataset(texts[split:], labels[split:], vocab, max_len)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(f"  Vocab size: {len(vocab)}")
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}")
    return train_dl, val_dl, vocab



class SentimentLSTM(nn.Module):
    """Embedding -> Bidirectional LSTM -> Dropout -> FC -> Sigmoid."""

    def __init__(self, vocab_size, emb_dim=64, hidden_dim=128,
                 n_layers=2, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=n_layers,
                            batch_first=True, dropout=drop if n_layers > 1 else 0,
                            bidirectional=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        embedded = self.emb(x)
        _, (h, _) = self.lstm(embedded)
        # concat last forward + last backward hidden states
        cat = torch.cat([h[-2], h[-1]], dim=1)
        return torch.sigmoid(self.fc(self.drop(cat))).squeeze(-1)


def build_model(vocab_size):
    model = SentimentLSTM(vocab_size, emb_dim=64, hidden_dim=128,
                          n_layers=2, drop=0.3).to(DEVICE)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_p}")
    return model


#training phase
def train(model, train_dl, val_dl, epochs=30, lr=1e-3, patience=6):
    """Train with early stopping on val F1."""
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_f1, stale = 0.0, 0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        run_loss = 0.0
        for tokens, labels in train_dl:
            tokens, labels = tokens.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(tokens), labels)
            loss.backward()
            optimizer.step()
            run_loss += loss.item()

        avg_loss = run_loss / len(train_dl)
        vm = evaluate(model, val_dl)
        history["train_loss"].append(avg_loss)
        history["val_loss"].append(vm["loss"])
        history["val_acc"].append(vm["accuracy"])
        history["val_f1"].append(vm["f1"])

        print(f"  Ep {ep:2d}/{epochs}  loss={avg_loss:.4f}  "
              f"val_loss={vm['loss']:.4f}  val_f1={vm['f1']:.4f}")

        if vm["f1"] > best_f1:
            best_f1 = vm["f1"]
            stale = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                print(f"  Early stopping at epoch {ep}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(DEVICE)

    return history



def evaluate(model, loader):
    model.eval()
    criterion = nn.BCELoss()
    tot_loss = 0.0
    tp = fp = fn = correct = total = 0

    with torch.no_grad():
        for tokens, labels in loader:
            tokens, labels = tokens.to(DEVICE), labels.to(DEVICE)
            out = model(tokens)
            tot_loss += criterion(out, labels).item()
            pred = (out >= 0.5).float()
            correct += (pred == labels).sum().item()
            total += labels.size(0)
            tp += ((pred == 1) & (labels == 1)).sum().item()
            fp += ((pred == 1) & (labels == 0)).sum().item()
            fn += ((pred == 0) & (labels == 1)).sum().item()

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    return {"loss": tot_loss / max(len(loader), 1),
            "accuracy": correct / max(total, 1),
            "precision": prec, "recall": rec, "f1": f1}



def predict(model, texts, vocab, max_len=50):
    """Return sentiment scores for raw text strings."""
    model.eval()
    scores = []
    with torch.no_grad():
        for t in texts:
            ids = torch.tensor(vocab.encode(t, max_len), dtype=torch.long)
            ids = ids.unsqueeze(0).to(DEVICE)
            scores.append(model(ids).item())
    return scores



def save_artifacts(model, vocab, history, out_dir="output"):
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), p / "model.pt")
    with open(p / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(p / "vocab.json", "w") as f:
        json.dump(vocab.w2i, f)
    print(f"  Artifacts -> {p}/")



def main():
    print("=" * 55)
    print(" Bidirectional LSTM — Sentiment Classification")
    print("=" * 55)
    set_seed(42)
    meta = get_task_metadata()
    print(f"Task: {meta['task_name']}")

    print("\n--- Data ---")
    train_dl, val_dl, vocab = make_dataloaders(batch_size=8, max_len=50)

    print("\n--- Model ---")
    model = build_model(vocab_size=len(vocab))

    print("\n--- Training ---")
    history = train(model, train_dl, val_dl, epochs=30, lr=1e-3, patience=6)

    print("\n--- Evaluation ---")
    tr = evaluate(model, train_dl)
    vl = evaluate(model, val_dl)
    for tag, m in [("Train", tr), ("Val", vl)]:
        print(f"  {tag}  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}")

    # quick sanity predictions
    print("\n--- Sample Predictions ---")
    samples = ["This movie was great!", "Terrible film, a total waste."]
    scores = predict(model, samples, vocab)
    for txt, s in zip(samples, scores):
        label = "positive" if s >= 0.5 else "negative"
        print(f"  [{s:.3f} -> {label}] {txt}")

    save_artifacts(model, vocab, history)

    # quality checks (lenient because dataset is tiny)
    print("\n--- Quality Checks ---")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        tag = "PASS" if cond else "FAIL"
        print(f"  [{tag}] {msg}")
        ok = ok and cond

    losses = history["train_loss"]
    chk(losses[-1] < losses[0],
        f"training loss decreased ({losses[0]:.4f} -> {losses[-1]:.4f})")
    chk(tr["accuracy"] > 0.60,
        f"train acc > 0.60  ({tr['accuracy']:.4f})")

    print()
    if ok:
        print("All checks passed!")
        return 0
    else:
        print("Some checks FAILED.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
