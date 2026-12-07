import argparse
import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.model import SimpleClassifier
from src.utils import get_device, save_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTorch Training Template")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--save-dir", type=str, default=None, help="Override checkpoint directory")
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> dict:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.save_dir is not None:
        cfg["train"]["save_dir"] = args.save_dir
    return cfg


def build_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader]:
    data_cfg = cfg["data"]
    x = torch.randn(data_cfg["num_samples"], data_cfg["input_dim"])
    y = torch.randint(0, data_cfg["num_classes"], (data_cfg["num_samples"],))
    dataset = TensorDataset(x, y)

    val_size = int(len(dataset) * data_cfg["val_split"])
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 0),
    )
    return train_loader, val_loader


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, correct / total


def main() -> None:
    args = parse_args()
    cfg = load_config(args)

    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    print(f"Using device: {device}")

    train_loader, val_loader = build_dataloaders(cfg)
    model = SimpleClassifier(
        input_dim=cfg["data"]["input_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_classes=cfg["data"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    writer = SummaryWriter(log_dir=cfg["train"]["log_dir"])

    best_val_acc = 0.0
    epochs = cfg["train"]["epochs"]

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, epoch)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            ckpt_path = save_checkpoint(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "val_acc": val_acc, "config": cfg},
                save_dir=cfg["train"]["save_dir"],
                filename="best.pt",
            )
            print(f"  -> Saved best checkpoint to {ckpt_path} (val_acc={val_acc:.4f})")

    writer.close()
    print(f"Training complete. Best Val Acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
