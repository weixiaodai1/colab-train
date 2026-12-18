import argparse
from contextlib import nullcontext
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from tqdm import tqdm

from src.model import build_model
from src.utils import get_device, load_checkpoint, save_checkpoint, set_seed

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10 ResNet Training Script")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override initial learning rate")
    parser.add_argument("--save-dir", type=str, default=None, help="Override checkpoint directory")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")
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
    if args.no_amp:
        cfg["train"]["use_amp"] = False
    return cfg


def build_dataloaders(cfg: dict, pin_memory: bool) -> tuple[DataLoader, DataLoader]:
    data_cfg = cfg["data"]
    if data_cfg.get("dataset", "cifar10").lower() != "cifar10":
        raise ValueError(f"Unsupported dataset: {data_cfg.get('dataset')}")

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_ds = datasets.CIFAR10(
        root=data_cfg["data_dir"], train=True, download=True, transform=train_transform
    )
    val_ds = datasets.CIFAR10(
        root=data_cfg["data_dir"], train=False, download=True, transform=val_transform
    )

    num_workers = data_cfg.get("num_workers", 2)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


class _NoOpGradScaler:
    """Minimal GradScaler fallback when AMP is disabled (e.g. CPU/MPS)."""

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        pass

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state_dict: dict) -> None:
        pass


def make_grad_scaler(device: torch.device, enabled: bool):
    if not enabled:
        return _NoOpGradScaler()
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device.type, enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast_context(device, use_amp):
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
    use_amp = bool(cfg["train"].get("use_amp", True) and device.type == "cuda")
    print(f"Using device: {device} | AMP: {use_amp}")

    train_loader, val_loader = build_dataloaders(cfg, pin_memory=(device.type == "cuda"))

    model_cfg = cfg["model"]
    model = build_model(
        arch=model_cfg.get("arch", "resnet18"),
        num_classes=cfg["data"]["num_classes"],
        pretrained=model_cfg.get("pretrained", False),
        cifar_stem=model_cfg.get("cifar_stem", True),
    ).to(device)

    train_cfg = cfg["train"]
    epochs = train_cfg["epochs"]
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=train_cfg["lr"],
        momentum=train_cfg.get("momentum", 0.9),
        weight_decay=train_cfg.get("weight_decay", 5e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = make_grad_scaler(device, use_amp)

    start_epoch = 1
    best_val_acc = 0.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if scheduler.T_max != epochs:
                scheduler.T_max = epochs
        if "scaler_state_dict" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_acc = ckpt.get("best_val_acc", ckpt.get("val_acc", 0.0))
        print(f"Resumed from {args.resume} (starting at epoch {start_epoch}, best_val_acc={best_val_acc:.4f})")

    writer = SummaryWriter(log_dir=train_cfg["log_dir"])

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, use_amp)
        current_lr = optimizer.param_groups[0]["lr"]

        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | LR: {current_lr:.5f} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        checkpoint_state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "val_acc": val_acc,
            "best_val_acc": max(best_val_acc, val_acc),
            "config": cfg,
        }
        save_checkpoint(checkpoint_state, save_dir=train_cfg["save_dir"], filename="last.pt")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            ckpt_path = save_checkpoint(
                checkpoint_state,
                save_dir=train_cfg["save_dir"],
                filename="best.pt",
            )
            print(f"  -> Saved best checkpoint to {ckpt_path} (val_acc={val_acc:.4f})")

    writer.close()
    print(f"Training complete. Best Val Acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
