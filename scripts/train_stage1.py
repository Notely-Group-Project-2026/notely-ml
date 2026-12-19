"""Skrypt treningowy dla Etapu 1: klasyfikacja pojedynczych nut fortepianowych + ciszy."""

from pathlib import Path
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.datasets.note_dataset import PianoNoteDataset
from ml.models.note_cnn import PianoNoteCNN


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = loss_fn(logits, y)

            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie treningowe: {device}")

    metadata_csv = Path("data/stage1/metadata.csv")
    checkpoint_path = Path("checkpoints/stage1_best.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = 15
    batch_size = 32
    lr = 1e-3

    train_ds = PianoNoteDataset(metadata_csv, split="train", augment=True)
    val_ds = PianoNoteDataset(metadata_csv, split="val", augment=False)

    use_pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=use_pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=use_pin,
    )

    model = PianoNoteCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(
        f"Start treningu: {epochs} epok | train={len(train_ds)} próbek | "
        f"val={len(val_ds)} próbek (niewidziany SoundFont)"
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        scheduler.step()
        elapsed = time.time() - t0

        saved_marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            saved_marker = "  [*] BEST"

        print(
            f"Epoch {epoch:02d}/{epochs} ({elapsed:4.1f}s) | "
            f"train_loss={train_loss:.4f} train_acc={train_acc * 100:5.1f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc * 100:5.1f}%{saved_marker}"
        )

    total_time = time.time() - start_time
    print(f"\nTrening zakończony w {total_time:.1f}s.")
    print(
        f"Najlepszy checkpoint (TimGM6mb.sf2): val_loss={best_val_loss:.4f}, "
        f"val_acc={best_val_acc * 100:.2f}% -> zapisano w {checkpoint_path}"
    )


if __name__ == "__main__":
    main()
