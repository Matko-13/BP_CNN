import csv
import random
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from src.cnn import CNN
from src.fast_scnn import FSCN
from src.rellis import MAX_DEPTH as RELLIS_MAX_DEPTH
from src.rellis import RELLISDataset

N_CLASSES = 20
IN_CHANNELS = 4
MAX_DEPTH = 80.0
IMAGE_SIZE = (1024, 640)
EPOCHS = 1000
LR = 1e-3
BATCH_SIZE = 8
PATIENCE = 10


def build_model(mod):
    if mod == 1:
        return CNN(IN_CHANNELS, N_CLASSES), Path("results/UNET_4CH")
    if mod == 4:
        return FSCN(N_CLASSES, in_ch=IN_CHANNELS), Path("results/FSCN_4CH")
    raise ValueError(f"Neznámy model mod={mod}")


def prepare_lidar_channel(lidar: np.ndarray) -> np.ndarray:
    """Prevedie hĺbkovú mapu z RELLISDataset na normalizovaný kanál [0, 1]."""
    depth = np.asarray(lidar, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    if MAX_DEPTH != RELLIS_MAX_DEPTH:
        mask = depth > 0.0
        z_est = (1.0 - depth) * RELLIS_MAX_DEPTH
        scaled = np.zeros_like(depth, dtype=np.float32)
        scaled[mask] = np.clip(1.0 - z_est[mask] / MAX_DEPTH, 0.0, 1.0)
        return scaled
    return np.clip(depth, 0.0, 1.0)


def collate_batch(batch, *, augment: bool):
    inputs, targets = [], []
    for sample in batch:
        img = sample["image"]
        ann = sample["annotation"]
        depth = prepare_lidar_channel(sample["lidar"])

        x = np.concatenate([img.astype(np.float32) / 255.0, depth[..., None]], axis=-1)

        if augment:
            if random.random() < 0.5:
                x, ann = x[:, ::-1], ann[:, ::-1]
            h, w = ann.shape[:2]
            crop_h, crop_w = 480, 720
            if h >= crop_h and w >= crop_w:
                top = random.randint(0, h - crop_h)
                left = random.randint(0, w - crop_w)
                x = x[top:top + crop_h, left:left + crop_w]
                ann = ann[top:top + crop_h, left:left + crop_w]

        inputs.append(np.ascontiguousarray(x))
        targets.append(np.ascontiguousarray(ann))

    x_tensor = torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2)  # B, C, H, W
    y_tensor = torch.from_numpy(np.stack(targets))
    return x_tensor, y_tensor


def to_device(images, targets, device):
    non_blocking = device.type == "cuda"
    images = images.to(device, non_blocking=non_blocking).float()
    targets = targets.to(device, non_blocking=non_blocking).long()
    return images, targets


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    conf = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long, device=device)
    loss_sum = 0.0

    for images, targets in loader:
        images, targets = to_device(images, targets, device)
        outputs = model(images)
        loss_sum += F.cross_entropy(outputs, targets).item()
        preds = outputs.argmax(1)
        conf += torch.bincount(
            (targets * N_CLASSES + preds).flatten(),
            minlength=N_CLASSES ** 2,
        ).view(N_CLASSES, N_CLASSES)

    model.train()

    tp = conf.diag().float()
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    iou = tp / (tp + fp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)

    return {
        "loss": loss_sum / len(loader),
        "accuracy": (tp.sum() / conf.sum()).item() * 100,
        "miou": iou.nanmean().item() * 100,
        "f1": f1.nanmean().item() * 100,
    }


def train(mod):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")

    train_set = RELLISDataset(split="train", size=IMAGE_SIZE, center_crop=False)
    test_set = RELLISDataset(split="test", size=IMAGE_SIZE, center_crop=True)
    val_set = RELLISDataset(split="val", size=IMAGE_SIZE, center_crop=True)
    print(f"Training samples: {len(train_set)}, test samples: {len(test_set)}")

    workers = 0 if device.type == "cpu" else 4
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_set,
        BATCH_SIZE,
        shuffle=True,
        collate_fn=partial(collate_batch, augment=True),
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        BATCH_SIZE,
        shuffle=False,
        collate_fn=partial(collate_batch, augment=False),
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        BATCH_SIZE,
        shuffle=False,
        collate_fn=partial(collate_batch, augment=False),
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )

    model, out_dir = build_model(mod)
    model = model.to(device)
    model_eval, _ = build_model(mod)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"metrics_{datetime.now():%Y%m%d_%H%M%S}.csv"
    fieldnames = ["epoch", "train_loss", "test_loss", "accuracy", "miou", "f1", "epoch_seconds"]

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    best_loss = float("inf")
    wait = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, EPOCHS + 1):
            start = time.perf_counter()
            train_loss = 0.0

            for images, targets in train_loader:
                images, targets = to_device(images, targets, device)
                loss = F.cross_entropy(model(images), targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            epoch_time = time.perf_counter() - start
            train_loss /= len(train_loader)
            m = evaluate(model, test_loader, device)

            print(
                f"Epoch {epoch}/{EPOCHS} | train loss {train_loss:.4f} | test loss {m['loss']:.4f} | "
                f"acc {m['accuracy']:.2f}% | mIoU {m['miou']:.2f}% | F1 {m['f1']:.2f}% | "
                f"time {epoch_time:.1f}s"
            )

            writer.writerow({
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "test_loss": round(m["loss"], 6),
                "accuracy": round(m["accuracy"], 4),
                "miou": round(m["miou"], 4),
                "f1": round(m["f1"], 4),
                "epoch_seconds": round(epoch_time, 2),
            })
            f.flush()

            # Early stopping podľa test loss
            if m["loss"] < best_loss:
                best_loss = m["loss"]
                wait = 0
                torch.save(model.state_dict(), out_dir / "best_model.pt")
            else:
                wait += 1
                if wait >= PATIENCE:
                    print(f"Stopping at epoch {epoch}")
                    break

        model_eval.load_state_dict(torch.load(out_dir / "best_model.pt", map_location="cpu"))
        model_eval.to(device)
        m = evaluate(model_eval, val_loader, device)

        writer.writerow({
            "epoch": "final_test",
            "train_loss": round(train_loss, 6),
            "test_loss": round(m["loss"], 6),
            "accuracy": round(m["accuracy"], 4),
            "miou": round(m["miou"], 4),
            "f1": round(m["f1"], 4),
            "epoch_seconds": round(epoch_time, 2),
        })

    torch.save(model.state_dict(), out_dir / "last_model.pt")
    print(f"CSV uložené do: {csv_path}")


if __name__ == "__main__":
    train(4)
    train(1)