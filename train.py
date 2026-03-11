"""
3_train.py — MX130-safe training script
=========================================
All verbose output goes to training.log
CMD only shows one clean line per epoch — no freezing, no tqdm conflicts.

HOW TO RUN:
-----------
    python 3_train.py

MONITOR PROGRESS (open second CMD window):
-------------------------------------------
    type training.log
"""

import os
import sys
import random
import logging
import numpy as np
from PIL import Image
from datetime import datetime

# Force Python stdout to be unbuffered on Windows
sys.stdout.reconfigure(line_buffering=True)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import torchvision.models.segmentation as seg_models

from loss import PartialCELoss, PartialFocalLoss


# =============================================================================
# CONFIG
# =============================================================================

IGNORE_INDEX = 255
NUM_CLASSES  = 7
CROP_SIZE    = 256
BATCH_SIZE   = 1
EPOCHS       = 5
LR           = 1e-4
DATA_ROOT    = "LoveDA"
CKPT_DIR     = "checkpoints"
NUM_WORKERS  = 0
LOG_FILE     = "training.log"

CLASS_NAMES = [
    "Background", "Building", "Road",
    "Water", "Barren", "Forest", "Agriculture"
]

# EXPERIMENTS = [
#     {"name": "CE_rate1pct",    "loss": "ce",    "sample_rate": 0.01},
#     {"name": "Focal_rate1pct", "loss": "focal", "sample_rate": 0.01},
# ]
EXPERIMENTS = [
    {"name": "CE_rate5pct",    "loss": "ce",    "sample_rate": 0.05},
    {"name": "Focal_rate5pct", "loss": "focal", "sample_rate": 0.05},
]

# =============================================================================
# LOGGING — file only, no tqdm, no progress bars
# =============================================================================

def setup_logger():
    logger = logging.getLogger("train")
    logger.setLevel(logging.DEBUG)
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(fh)
    return logger

log = setup_logger()

def cmd(msg):
    """Write to log file only."""
    log.info(msg)

def logonly(msg):
    """Write to log file only — never shown on CMD."""
    log.info(msg)


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# =============================================================================
# POINT LABEL SIMULATION
# =============================================================================

def simulate_point_labels(mask, sample_rate=0.01, min_points=5):
    point_mask = np.full(mask.shape, IGNORE_INDEX, dtype=np.int64)
    for class_id in np.unique(mask):
        if class_id == IGNORE_INDEX:
            continue
        locations = np.argwhere(mask == class_id)
        n = max(min_points, int(len(locations) * sample_rate))
        n = min(n, len(locations))
        if n > 0:
            idx    = np.random.choice(len(locations), n, replace=False)
            chosen = locations[idx]
            point_mask[chosen[:, 0], chosen[:, 1]] = class_id
    return point_mask


# =============================================================================
# DATASETS
# =============================================================================

class LoveDATrainDataset(Dataset):
    def __init__(self, root, sample_rate=0.01):
        self.sample_rate = sample_rate
        self.samples = []
        for scene in ["Urban", "Rural"]:
            img_dir  = os.path.join(root, "Train", scene, "images_png")
            mask_dir = os.path.join(root, "Train", scene, "masks_png")
            if not os.path.exists(img_dir):
                continue
            for fname in sorted(os.listdir(img_dir)):
                mask_path = os.path.join(mask_dir, fname)
                if os.path.exists(mask_path):
                    self.samples.append((os.path.join(img_dir, fname), mask_path))
        self.mean = [0.485, 0.456, 0.406]
        self.std  = [0.229, 0.224, 0.225]
        if not self.samples:
            raise FileNotFoundError(f"No training images found in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image    = Image.open(img_path).convert("RGB")
        mask_raw = np.array(Image.open(mask_path))
        mask     = np.where(mask_raw == 0, IGNORE_INDEX, mask_raw - 1).astype(np.int64)

        W, H  = image.size
        x0    = random.randint(0, W - CROP_SIZE)
        y0    = random.randint(0, H - CROP_SIZE)
        image = image.crop((x0, y0, x0 + CROP_SIZE, y0 + CROP_SIZE))
        mask  = mask[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE]

        if random.random() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask  = np.fliplr(mask).copy()

        point_mask   = simulate_point_labels(mask, self.sample_rate)
        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, self.mean, self.std)

        return (image_tensor,
                torch.from_numpy(point_mask).long(),
                torch.from_numpy(mask).long())


class LoveDAValDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        for scene in ["Urban", "Rural"]:
            img_dir  = os.path.join(root, "Val", scene, "images_png")
            mask_dir = os.path.join(root, "Val", scene, "masks_png")
            if not os.path.exists(img_dir):
                continue
            for fname in sorted(os.listdir(img_dir)):
                mask_path = os.path.join(mask_dir, fname)
                if os.path.exists(mask_path):
                    self.samples.append((os.path.join(img_dir, fname), mask_path))
        self.mean = [0.485, 0.456, 0.406]
        self.std  = [0.229, 0.224, 0.225]
        if not self.samples:
            raise FileNotFoundError(f"No val images found in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image    = Image.open(img_path).convert("RGB")
        mask_raw = np.array(Image.open(mask_path))
        mask     = np.where(mask_raw == 0, IGNORE_INDEX, mask_raw - 1).astype(np.int64)

        W, H  = image.size
        x0    = (W - CROP_SIZE) // 2
        y0    = (H - CROP_SIZE) // 2
        image = image.crop((x0, y0, x0 + CROP_SIZE, y0 + CROP_SIZE))
        mask  = mask[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE]

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, self.mean, self.std)

        return image_tensor, torch.from_numpy(mask).long()


# =============================================================================
# MODEL
# =============================================================================

def build_model():
    model = seg_models.deeplabv3_resnet50(
        weights="DeepLabV3_ResNet50_Weights.DEFAULT"
    )
    model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
            m.requires_grad_(False)
    return model


# =============================================================================
# METRICS
# =============================================================================

def compute_miou(preds, targets):
    iou_list = []
    preds   = preds.cpu().numpy()
    targets = targets.cpu().numpy()
    for cls in range(NUM_CLASSES):
        p     = (preds == cls)
        t     = (targets == cls) & (targets != IGNORE_INDEX)
        inter = (p & t).sum()
        union = (p | t).sum()
        if union == 0:
            continue
        iou_list.append(inter / union)
    return float(np.mean(iou_list)) if iou_list else 0.0


def compute_per_class_iou(preds, targets):
    ious    = {}
    preds   = preds.cpu().numpy()
    targets = targets.cpu().numpy()
    for cls in range(NUM_CLASSES):
        p     = (preds == cls)
        t     = (targets == cls) & (targets != IGNORE_INDEX)
        inter = (p & t).sum()
        union = (p | t).sum()
        ious[CLASS_NAMES[cls]] = round(inter / union, 4) if union > 0 else None
    return ious


# =============================================================================
# SINGLE EXPERIMENT
# =============================================================================

def run_experiment(exp, device, val_loader, exp_idx, total):
    cmd(f"\n[{exp_idx}/{total}] Experiment: {exp['name']} | "
        f"loss={exp['loss'].upper()} | rate={exp['sample_rate']*100:.0f}%")

    model   = build_model().to(device)
    loss_fn = (PartialFocalLoss(NUM_CLASSES, IGNORE_INDEX, gamma=2.0, alpha=0.25)
               if exp["loss"] == "focal"
               else PartialCELoss(NUM_CLASSES, IGNORE_INDEX))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    train_set    = LoveDATrainDataset(DATA_ROOT, sample_rate=exp["sample_rate"])
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=torch.cuda.is_available())

    cmd(f"  Train: {len(train_set)} images | Val: {len(val_loader.dataset)} images")

    ckpt_path    = os.path.join(CKPT_DIR, f"best_{exp['name']}.pth")
    best_miou    = 0.0
    best_preds   = None
    best_targets = None

    for epoch in range(1, EPOCHS + 1):

        # --- Train ---
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

        total_loss  = 0.0
        num_batches = len(train_loader)
        log_every   = max(1, num_batches // 5)  # log at every 20%

        for batch_idx, (images, point_masks, _) in enumerate(train_loader):
            images      = images.to(device)
            point_masks = point_masks.to(device)

            optimizer.zero_grad(set_to_none=True)
            output = model(images)
            loss   = loss_fn(output["out"], point_masks)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Log to FILE ONLY every 20% of batches
            if (batch_idx + 1) % log_every == 0 or (batch_idx + 1) == num_batches:
                pct = (batch_idx + 1) / num_batches * 100
                logonly(f"  [{exp['name']}] Epoch {epoch}/{EPOCHS} "
                        f"| {pct:5.1f}% ({batch_idx+1}/{num_batches} batches) "
                        f"| loss={loss.item():.4f}")

        avg_loss = total_loss / max(num_batches, 1)

        # --- Validate ---
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                pred   = model(images)["out"].argmax(dim=1).cpu()
                all_preds.append(pred)
                all_targets.append(masks)

        all_preds   = torch.cat(all_preds,   dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        val_miou    = compute_miou(all_preds, all_targets)
        scheduler.step()

        marker = " ✅" if val_miou > best_miou else ""
        # ONE clean line per epoch on CMD
        cmd(f"  Epoch {epoch}/{EPOCHS}  loss={avg_loss:.4f}  mIoU={val_miou:.4f}{marker}")

        if val_miou > best_miou:
            best_miou    = val_miou
            best_preds   = all_preds.clone()
            best_targets = all_targets.clone()
            torch.save({
                "experiment":       exp["name"],
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "best_miou":        best_miou,
                "config":           exp,
            }, ckpt_path)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    per_class = compute_per_class_iou(best_preds, best_targets)
    cmd(f"  Best mIoU = {best_miou:.4f}")
    return best_miou, per_class


# =============================================================================
# MAIN
# =============================================================================

def main():
    cmd(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    cmd(f"Full log: {os.path.abspath(LOG_FILE)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmd(f"Device : {device}")
    if device.type == "cuda":
        cmd(f"GPU    : {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = False

    val_set    = LoveDAValDataset(DATA_ROOT)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS,
                            pin_memory=torch.cuda.is_available())
    cmd(f"Val samples: {len(val_set)}\n")

    os.makedirs(CKPT_DIR, exist_ok=True)

    all_results = {}
    for i, exp in enumerate(EXPERIMENTS, 1):
        miou, per_class = run_experiment(exp, device, val_loader, i, len(EXPERIMENTS))
        all_results[exp["name"]] = {
            "miou": miou, "per_class": per_class,
            "loss": exp["loss"], "rate": exp["sample_rate"]
        }

    # Summary
    cmd(f"\n{'='*50}")
    cmd("FINAL RESULTS")
    cmd(f"{'='*50}")
    cmd(f"  {'Experiment':<22} {'Loss':<8} {'Rate':>5}  {'mIoU':>7}")
    cmd(f"  {'-'*46}")
    for exp in EXPERIMENTS:
        r = all_results[exp["name"]]
        cmd(f"  {exp['name']:<22} {r['loss']:<8} {r['rate']*100:>4.0f}%  {r['miou']:.4f}")

    with open("results.txt", "w", encoding="utf-8") as f:
        f.write("EXPERIMENT RESULTS\n")
        f.write("=" * 60 + "\n\n")
        for exp in EXPERIMENTS:
            r = all_results[exp["name"]]
            f.write(f"Experiment : {exp['name']}\n")
            f.write(f"Loss       : {r['loss']}\n")
            f.write(f"Sample rate: {r['rate']*100:.0f}%\n")
            f.write(f"mIoU       : {r['miou']:.4f}\n")
            f.write("Per-class IoU:\n")
            for cls, iou in r["per_class"].items():
                f.write(f"  {cls:<20}: {iou:.4f}\n" if iou else f"  {cls:<20}: N/A\n")
            f.write("\n")

    cmd("\n✅ results.txt saved")
    cmd(f"✅ Full log: {LOG_FILE}")
    cmd("Next → python 4_evaluate.py")


if __name__ == "__main__":
    main()