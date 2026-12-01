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

from src.cnn_v1 import CNN_1
from src.fast_scnn import FSCN
from src.rellis import (
    ORIG_H,
    ORIG_W,
    RELLISDataset,
    load_K,
    load_T_cam_lidar,
    load_scan_points,
    project,
)

N_CLASSES = 20
IN_CHANNELS = 4  
MAX_DEPTH = 80.0
LIDAR_OFFSET = 0
IMAGE_SIZE = (1024, 640)

def build_model(mod):
    if mod == 1:
        return CNN_1(IN_CHANNELS, N_CLASSES), Path("results/UNET_4CH")
    if mod == 4:
        return FSCN(N_CLASSES, in_ch=IN_CHANNELS), Path("results/FSCN_4CH")
    raise ValueError(f"Neznámy model mod={mod}")


def build_depth_map(seq: str, frame: int, w: int, h: int, k_cache: dict, lidar_offset: int = 0) -> np.ndarray:
    depth = np.zeros((h, w), dtype=np.float32)
    try:
        pts = load_scan_points(seq, frame + lidar_offset)
    except FileNotFoundError:
        return depth

    if len(pts) == 0:
        return depth

    if seq not in k_cache:
        sx, sy = w / ORIG_W, h / ORIG_H
        k_base = load_K(seq, scale=1.0)
        k_scaled = k_base.copy()
        k_scaled[0, 0] *= sx
        k_scaled[0, 2] *= sx
        k_scaled[1, 1] *= sy
        k_scaled[1, 2] *= sy
        k_cache[seq] = k_scaled

    u, v, z, _ = project(pts, load_T_cam_lidar(seq), k_cache[seq], w, h)
    if len(z) == 0:
        return depth

    ui = np.clip(u.astype(np.int32), 0, w - 1)
    vi = np.clip(v.astype(np.int32), 0, h - 1)
    z_clip = np.clip(z.astype(np.float32), 0.0, MAX_DEPTH)

    z_buf = np.full((h, w), MAX_DEPTH, dtype=np.float32)
    np.minimum.at(z_buf, (vi, ui), z_clip)

    hit = np.zeros((h, w), dtype=bool)
    hit[vi, ui] = True
    depth[hit] = z_buf[hit] / MAX_DEPTH
    return depth


def collate_batch(batch, *, augment: bool, k_cache: dict):
    inputs, targets = [], []
    for sample in batch:
        img, ann = sample["image"], sample["annotation"]
        depth = build_depth_map(
            sample["seq"], int(sample["frame"]), img.shape[1], img.shape[0], k_cache, LIDAR_OFFSET
        )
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

    x_tensor = torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2)  # B,C,H,W
    y_tensor = torch.from_numpy(np.stack(targets))
    return x_tensor, y_tensor


def to_device(images, targets, device):
    return images.to(device).float(), targets.to(device).long()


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
    num_epochs = 45
    lr = 1e-3
    batch_size = 8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")

    train_set = RELLISDataset(split="train", size=IMAGE_SIZE)
    test_set = RELLISDataset(split="test",  size=IMAGE_SIZE)
    val_set = RELLISDataset(split="val", size=IMAGE_SIZE)
    print(f"Training samples: {len(train_set)}, test samples: {len(test_set)}")

    train_k_cache = {}
    test_k_cache = {}
    val_k_cache = {}

    workers = 0 if device.type == "cpu" else 4
    train_loader = DataLoader(
        train_set,
        batch_size,
        shuffle=True,
        collate_fn=partial(collate_batch, augment=True, k_cache=train_k_cache),
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size,
        shuffle=False,
        collate_fn=partial(collate_batch, augment=False, k_cache=test_k_cache),
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size,
        shuffle=False,
        collate_fn=partial(collate_batch, augment=False, k_cache=val_k_cache),
        num_workers=workers,
        persistent_workers=workers > 0,
    )

    model, out_dir = build_model(mod)
    model = model.to(device)
    model_eval, _ = build_model(mod)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"metrics_{datetime.now():%Y%m%d_%H%M%S}.csv"
    fieldnames = ["epoch", "train_loss", "test_loss", "accuracy", "miou", "f1", "epoch_seconds"]

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_miou = -1.0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, num_epochs + 1):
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
                f"Epoch {epoch}/{num_epochs} | train loss {train_loss:.4f} | test loss {m['loss']:.4f} | "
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

            if m["miou"] > best_miou:
                best_miou = m["miou"]
                torch.save(model.state_dict(), out_dir / "best_model.pt")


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
