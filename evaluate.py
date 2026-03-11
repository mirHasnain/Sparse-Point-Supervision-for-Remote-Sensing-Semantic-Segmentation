"""
4_evaluate.py — Evaluation Script
====================================

WHAT THIS DOES:
---------------
1. Loads each saved checkpoint from checkpoints/
2. Runs inference on the full validation set
3. Computes mIoU + per-class IoU for each experiment
4. Prints a clean comparison table
5. Saves visual predictions (image / ground truth / prediction side by side)

HOW TO RUN:
-----------
    python 4_evaluate.py

REQUIRES:
---------
    - Trained checkpoints in checkpoints/ (from 3_train.py)
    - LoveDA/ dataset folder
    - 2_loss.py in same directory
"""

import os
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import torchvision.models.segmentation as seg_models
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm


# =============================================================================
# CONFIG — must match 3_train.py exactly
# =============================================================================

IGNORE_INDEX = 255
NUM_CLASSES  = 7
CROP_SIZE    = 256
BATCH_SIZE   = 4
DATA_ROOT    = "LoveDA"
CKPT_DIR     = "checkpoints"
OUTPUT_DIR   = "eval_outputs_both"

CLASS_NAMES = [
    "Background", "Building", "Road",
    "Water", "Barren", "Forest", "Agriculture"
]

# Colors for visualization
CLASS_COLORS = [
    (128, 128, 128),  # Background  — gray
    (255, 0,   0  ),  # Building    — red
    (255, 255, 0  ),  # Road        — yellow
    (0,   0,   255),  # Water       — blue
    (139, 69,  19 ),  # Barren      — brown
    (0,   128, 0  ),  # Forest      — green
    (0,   255, 127),  # Agriculture — spring green
]

# All 4 experiments
EXPERIMENTS = [
    {"name": "CE_rate1pct",    "loss": "ce",    "sample_rate": 0.01},
    {"name": "CE_rate5pct",    "loss": "ce",    "sample_rate": 0.05},
    {"name": "Focal_rate1pct", "loss": "focal", "sample_rate": 0.01},
    {"name": "Focal_rate5pct", "loss": "focal", "sample_rate": 0.05},
]


# =============================================================================
# MODEL
# =============================================================================

def build_model():
    model = seg_models.deeplabv3_resnet50(weights="DeepLabV3_ResNet50_Weights.DEFAULT")
    model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    return model


# =============================================================================
# VAL DATASET
# =============================================================================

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

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image    = Image.open(img_path).convert("RGB")
        mask_raw = np.array(Image.open(mask_path))
        mask     = np.where(mask_raw == 0, IGNORE_INDEX, mask_raw - 1).astype(np.int64)

        # Center crop
        W, H  = image.size
        x0    = (W - CROP_SIZE) // 2
        y0    = (H - CROP_SIZE) // 2
        image = image.crop((x0, y0, x0 + CROP_SIZE, y0 + CROP_SIZE))
        mask  = mask[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE]

        # Save original image for visualization
        orig_image = np.array(image)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, self.mean, self.std)

        return image_tensor, torch.from_numpy(mask).long(), torch.tensor(idx)


# =============================================================================
# HELPERS
# =============================================================================

def mask_to_rgb(mask):
    """Convert class ID mask → RGB image for visualization."""
    H, W  = mask.shape
    rgb   = np.zeros((H, W, 3), dtype=np.uint8)
    for cls_id, color in enumerate(CLASS_COLORS):
        rgb[mask == cls_id] = color
    rgb[mask == IGNORE_INDEX] = (0, 0, 0)
    return rgb


def compute_miou(preds, targets):
    iou_list = []
    preds   = preds.numpy()
    targets = targets.numpy()
    for cls in range(NUM_CLASSES):
        pred_m   = (preds == cls)
        tgt_m    = (targets == cls) & (targets != IGNORE_INDEX)
        inter    = (pred_m & tgt_m).sum()
        union    = (pred_m | tgt_m).sum()
        if union == 0:
            continue
        iou_list.append(inter / union)
    return float(np.mean(iou_list)) if iou_list else 0.0


def compute_per_class_iou(preds, targets):
    preds   = preds.numpy()
    targets = targets.numpy()
    ious = {}
    for cls in range(NUM_CLASSES):
        pred_m = (preds == cls)
        tgt_m  = (targets == cls) & (targets != IGNORE_INDEX)
        inter  = (pred_m & tgt_m).sum()
        union  = (pred_m | tgt_m).sum()
        ious[CLASS_NAMES[cls]] = float(inter / union) if union > 0 else None
    return ious


# =============================================================================
# EVALUATE ONE CHECKPOINT
# =============================================================================

def evaluate(exp, device, val_loader):
    ckpt_path = os.path.join(CKPT_DIR, f"best_{exp['name']}.pth")

    if not os.path.exists(ckpt_path):
        print(f"  ⚠️  Checkpoint not found: {ckpt_path} — skipping")
        return None, None

    # Load model
    model = build_model().to(device)
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    print(f"  Loaded: {ckpt_path}")

    all_preds   = []
    all_targets = []

    with torch.no_grad():
        for images, masks, _ in tqdm(val_loader, desc="  Evaluating", ncols=80):
            images = images.to(device)
            preds  = model(images)['out'].argmax(dim=1).cpu()
            all_preds.append(preds)
            all_targets.append(masks)

    all_preds   = torch.cat(all_preds,   dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    miou      = compute_miou(all_preds, all_targets)
    per_class = compute_per_class_iou(all_preds, all_targets)

    return miou, per_class, all_preds, all_targets


# =============================================================================
# SAVE VISUAL PREDICTIONS
# =============================================================================

def save_visuals(exp, device, val_dataset, n_samples=6):
    """
    Save side-by-side: Input Image | Ground Truth | Prediction
    for n_samples images from the val set.
    """
    ckpt_path = os.path.join(CKPT_DIR, f"best_{exp['name']}.pth")
    if not os.path.exists(ckpt_path):
        return

    model = build_model().to(device)
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(n_samples, 3, figsize=(12, n_samples * 4))
    fig.suptitle(f"Predictions — {exp['name']}", fontsize=14, fontweight='bold')

    indices = np.linspace(0, len(val_dataset) - 1, n_samples, dtype=int)

    for row, idx in enumerate(indices):
        image_tensor, mask_tensor, _ = val_dataset[idx]

        # Run prediction
        with torch.no_grad():
            inp  = image_tensor.unsqueeze(0).to(device)
            pred = model(inp)['out'].argmax(dim=1).squeeze(0).cpu().numpy()

        # Un-normalize image for display
        img = image_tensor.numpy().transpose(1, 2, 0)
        img = np.clip(img * std + mean, 0, 1)

        gt   = mask_tensor.numpy()
        axes[row, 0].imshow(img)
        axes[row, 0].set_title("Input Image",      fontsize=9)
        axes[row, 0].axis('off')

        axes[row, 1].imshow(mask_to_rgb(gt))
        axes[row, 1].set_title("Ground Truth",     fontsize=9)
        axes[row, 1].axis('off')

        axes[row, 2].imshow(mask_to_rgb(pred))
        axes[row, 2].set_title("Model Prediction", fontsize=9)
        axes[row, 2].axis('off')

    # Add class legend at the bottom
    legend_elements = [
        mpatches.Patch(color=[c/255 for c in color], label=name)
        for name, color in zip(CLASS_NAMES, CLASS_COLORS)
    ]
    fig.legend(handles=legend_elements, loc='lower center',
               ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"predictions_{exp['name']}.png")
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    # Load val dataset
    print("Loading val dataset...")
    val_dataset = LoveDAValDataset(DATA_ROOT)
    val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=0, pin_memory=True)
    print(f"  Val samples: {len(val_dataset)}\n")

    all_results = {}

    for exp in EXPERIMENTS:
        print(f"{'='*60}")
        print(f"  Evaluating: {exp['name']}")
        print(f"{'='*60}")

        result = evaluate(exp, device, val_loader)
        if result[0] is None:
            continue

        miou, per_class, all_preds, all_targets = result
        all_results[exp['name']] = {
            "miou": miou, "per_class": per_class,
            "loss": exp['loss'], "rate": exp['sample_rate']
        }

        print(f"\n  mIoU: {miou:.4f}")
        print(f"  Per-class IoU:")
        for cls, iou in per_class.items():
            bar = ""
            if iou is not None:
                filled = int(iou * 20)
                bar = f" [{'█' * filled}{'░' * (20 - filled)}] {iou:.4f}"
            else:
                bar = " N/A"
            print(f"    {cls:<20}{bar}")

        # Save visual predictions
        print(f"\n  Saving visual predictions...")
        save_visuals(exp, device, val_dataset)

    # Final comparison table
    print(f"\n\n{'='*60}")
    print("  FINAL COMPARISON TABLE")
    print(f"{'='*60}")
    print(f"  {'Experiment':<22} {'Loss':<8} {'Rate':>5}  {'mIoU':>7}")
    print(f"  {'-'*48}")
    for exp in EXPERIMENTS:
        if exp['name'] not in all_results:
            continue
        r = all_results[exp['name']]
        print(f"  {exp['name']:<22} {r['loss']:<8} {r['rate']*100:>4.0f}%  {r['miou']:.4f}")

    # Per-class comparison
    print(f"\n  PER-CLASS IoU COMPARISON")
    print(f"  {'-'*60}")
    header = f"  {'Class':<20}"
    for exp in EXPERIMENTS:
        if exp['name'] in all_results:
            header += f"  {exp['name']:>18}"
    print(header)
    print(f"  {'-'*60}")

    for cls in CLASS_NAMES:
        row = f"  {cls:<20}"
        for exp in EXPERIMENTS:
            if exp['name'] not in all_results:
                continue
            iou = all_results[exp['name']]['per_class'][cls]
            row += f"  {'N/A':>18}" if iou is None else f"  {iou:>18.4f}"
        print(row)

    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "eval_results.txt"), "w") as f:
        f.write("EVALUATION RESULTS\n")
        f.write("=" * 60 + "\n\n")
        for exp in EXPERIMENTS:
            if exp['name'] not in all_results:
                continue
            r = all_results[exp['name']]
            f.write(f"Experiment : {exp['name']}\n")
            f.write(f"Loss       : {r['loss']}\n")
            f.write(f"Sample rate: {r['rate']*100:.0f}%\n")
            f.write(f"mIoU       : {r['miou']:.4f}\n")
            f.write("Per-class IoU:\n")
            for cls, iou in r['per_class'].items():
                val = f"{iou:.4f}" if iou is not None else "N/A"
                f.write(f"  {cls:<20}: {val}\n")
            f.write("\n")

    print(f"\n✅ eval_results.txt saved to {OUTPUT_DIR}/")
    print(f"✅ Prediction images saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
# """
# 4_evaluate.py — Evaluation Script
# ====================================

# WHAT THIS DOES:
# ---------------
# 1. Loads each saved checkpoint from checkpoints/
# 2. Runs inference on the full validation set
# 3. Computes mIoU + per-class IoU for each experiment
# 4. Prints a clean comparison table
# 5. Saves visual predictions (image / ground truth / prediction side by side)

# HOW TO RUN:
# -----------
#     python evaluate.py

# REQUIRES:
# ---------
#     - Trained checkpoints in checkpoints/ (from train.py)
#     - LoveDA/ dataset folder
#     - loss.py in same directory
# """

# import os
# import numpy as np
# from PIL import Image

# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# import torchvision.transforms.functional as TF
# import torchvision.models.segmentation as seg_models
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# from tqdm import tqdm


# # =============================================================================
# # CONFIG
# # =============================================================================
# IGNORE_INDEX = 255
# NUM_CLASSES  = 7
# CROP_SIZE    = 256
# BATCH_SIZE   = 1
# DATA_ROOT    = "LoveDA"
# CKPT_DIR     = "checkpoints"
# OUTPUT_DIR   = "eval_outputs"

# CLASS_NAMES = [
#     "Background", "Building", "Road",
#     "Water", "Barren", "Forest", "Agriculture"
# ]

# # Colors for visualization
# CLASS_COLORS = [
#     (128, 128, 128),  # Background  — gray
#     (255, 0,   0  ),  # Building    — red
#     (255, 255, 0  ),  # Road        — yellow
#     (0,   0,   255),  # Water       — blue
#     (139, 69,  19 ),  # Barren      — brown
#     (0,   128, 0  ),  # Forest      — green
#     (0,   255, 127),  # Agriculture — spring green
# ]

# # Must match experiments run in 3_train.py
# EXPERIMENTS = [
#     {"name": "CE_rate1pct",    "loss": "ce",    "sample_rate": 0.01},
#     {"name": "Focal_rate1pct", "loss": "focal", "sample_rate": 0.01},
# ]


# # =============================================================================
# # MODEL
# # =============================================================================

# def build_model():
#     model = seg_models.deeplabv3_resnet50(weights="DeepLabV3_ResNet50_Weights.DEFAULT")
#     model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
#     if model.aux_classifier is not None:
#         model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
#     return model


# # =============================================================================
# # VAL DATASET
# # =============================================================================

# class LoveDAValDataset(Dataset):
#     def __init__(self, root):
#         self.samples = []
#         for scene in ["Urban", "Rural"]:
#             img_dir  = os.path.join(root, "Val", scene, "images_png")
#             mask_dir = os.path.join(root, "Val", scene, "masks_png")
#             if not os.path.exists(img_dir):
#                 continue
#             for fname in sorted(os.listdir(img_dir)):
#                 mask_path = os.path.join(mask_dir, fname)
#                 if os.path.exists(mask_path):
#                     self.samples.append((os.path.join(img_dir, fname), mask_path))
#         self.mean = [0.485, 0.456, 0.406]
#         self.std  = [0.229, 0.224, 0.225]

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         img_path, mask_path = self.samples[idx]
#         image    = Image.open(img_path).convert("RGB")
#         mask_raw = np.array(Image.open(mask_path))
#         mask     = np.where(mask_raw == 0, IGNORE_INDEX, mask_raw - 1).astype(np.int64)

#         # Center crop
#         W, H  = image.size
#         x0    = (W - CROP_SIZE) // 2
#         y0    = (H - CROP_SIZE) // 2
#         image = image.crop((x0, y0, x0 + CROP_SIZE, y0 + CROP_SIZE))
#         mask  = mask[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE]

#         # Save original image for visualization
#         orig_image = np.array(image)

#         image_tensor = TF.to_tensor(image)
#         image_tensor = TF.normalize(image_tensor, self.mean, self.std)

#         return image_tensor, torch.from_numpy(mask).long(), torch.tensor(idx)


# # =============================================================================
# # HELPERS
# # =============================================================================

# def mask_to_rgb(mask):
#     """Convert class ID mask → RGB image for visualization."""
#     H, W  = mask.shape
#     rgb   = np.zeros((H, W, 3), dtype=np.uint8)
#     for cls_id, color in enumerate(CLASS_COLORS):
#         rgb[mask == cls_id] = color
#     rgb[mask == IGNORE_INDEX] = (0, 0, 0)
#     return rgb


# def compute_miou(preds, targets):
#     iou_list = []
#     preds   = preds.numpy()
#     targets = targets.numpy()
#     for cls in range(NUM_CLASSES):
#         pred_m   = (preds == cls)
#         tgt_m    = (targets == cls) & (targets != IGNORE_INDEX)
#         inter    = (pred_m & tgt_m).sum()
#         union    = (pred_m | tgt_m).sum()
#         if union == 0:
#             continue
#         iou_list.append(inter / union)
#     return float(np.mean(iou_list)) if iou_list else 0.0


# def compute_per_class_iou(preds, targets):
#     preds   = preds.numpy()
#     targets = targets.numpy()
#     ious = {}
#     for cls in range(NUM_CLASSES):
#         pred_m = (preds == cls)
#         tgt_m  = (targets == cls) & (targets != IGNORE_INDEX)
#         inter  = (pred_m & tgt_m).sum()
#         union  = (pred_m | tgt_m).sum()
#         ious[CLASS_NAMES[cls]] = float(inter / union) if union > 0 else None
#     return ious


# # =============================================================================
# # EVALUATE ONE CHECKPOINT
# # =============================================================================

# def evaluate(exp, device, val_loader):
#     ckpt_path = os.path.join(CKPT_DIR, f"best_{exp['name']}.pth")

#     if not os.path.exists(ckpt_path):
#         print(f"  ⚠️  Checkpoint not found: {ckpt_path} — skipping")
#         return None, None

#     # Load model
#     model = build_model().to(device)
#     ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
#     state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
#     model.load_state_dict(state)
#     model.eval()
#     print(f"  Loaded: {ckpt_path}")

#     all_preds   = []
#     all_targets = []

#     with torch.no_grad():
#         for images, masks, _ in tqdm(val_loader, desc="  Evaluating", ncols=80):
#             images = images.to(device)
#             preds  = model(images)['out'].argmax(dim=1).cpu()
#             all_preds.append(preds)
#             all_targets.append(masks)

#     all_preds   = torch.cat(all_preds,   dim=0)
#     all_targets = torch.cat(all_targets, dim=0)

#     miou      = compute_miou(all_preds, all_targets)
#     per_class = compute_per_class_iou(all_preds, all_targets)

#     return miou, per_class, all_preds, all_targets


# # =============================================================================
# # SAVE VISUAL PREDICTIONS
# # =============================================================================

# def save_visuals(exp, device, val_dataset, n_samples=6):
#     """
#     Save side-by-side: Input Image | Ground Truth | Prediction
#     for n_samples images from the val set.
#     """
#     ckpt_path = os.path.join(CKPT_DIR, f"best_{exp['name']}.pth")
#     if not os.path.exists(ckpt_path):
#         return

#     model = build_model().to(device)
#     ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
#     state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
#     model.load_state_dict(state)
#     model.eval()

#     os.makedirs(OUTPUT_DIR, exist_ok=True)

#     mean = np.array([0.485, 0.456, 0.406])
#     std  = np.array([0.229, 0.224, 0.225])

#     fig, axes = plt.subplots(n_samples, 3, figsize=(12, n_samples * 4))
#     fig.suptitle(f"Predictions — {exp['name']}", fontsize=14, fontweight='bold')

#     indices = np.linspace(0, len(val_dataset) - 1, n_samples, dtype=int)

#     for row, idx in enumerate(indices):
#         image_tensor, mask_tensor, _ = val_dataset[idx]

#         # Run prediction
#         with torch.no_grad():
#             inp  = image_tensor.unsqueeze(0).to(device)
#             pred = model(inp)['out'].argmax(dim=1).squeeze(0).cpu().numpy()

#         # Un-normalize image for display
#         img = image_tensor.numpy().transpose(1, 2, 0)
#         img = np.clip(img * std + mean, 0, 1)

#         gt   = mask_tensor.numpy()
#         axes[row, 0].imshow(img)
#         axes[row, 0].set_title("Input Image",      fontsize=9)
#         axes[row, 0].axis('off')

#         axes[row, 1].imshow(mask_to_rgb(gt))
#         axes[row, 1].set_title("Ground Truth",     fontsize=9)
#         axes[row, 1].axis('off')

#         axes[row, 2].imshow(mask_to_rgb(pred))
#         axes[row, 2].set_title("Model Prediction", fontsize=9)
#         axes[row, 2].axis('off')

#     # Add class legend at the bottom
#     legend_elements = [
#         mpatches.Patch(color=[c/255 for c in color], label=name)
#         for name, color in zip(CLASS_NAMES, CLASS_COLORS)
#     ]
#     fig.legend(handles=legend_elements, loc='lower center',
#                ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.02))

#     plt.tight_layout()
#     save_path = os.path.join(OUTPUT_DIR, f"predictions_{exp['name']}.png")
#     plt.savefig(save_path, dpi=120, bbox_inches='tight')
#     plt.close()
#     print(f"  Saved: {save_path}")


# # =============================================================================
# # MAIN
# # =============================================================================

# def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Device : {device}\n")

#     # Load val dataset
#     print("Loading val dataset...")
#     val_dataset = LoveDAValDataset(DATA_ROOT)
#     val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE,
#                              shuffle=False, num_workers=0, pin_memory=True)
#     print(f"  Val samples: {len(val_dataset)}\n")

#     all_results = {}

#     for exp in EXPERIMENTS:
#         print(f"{'='*60}")
#         print(f"  Evaluating: {exp['name']}")
#         print(f"{'='*60}")

#         result = evaluate(exp, device, val_loader)
#         if result[0] is None:
#             continue

#         miou, per_class, all_preds, all_targets = result
#         all_results[exp['name']] = {
#             "miou": miou, "per_class": per_class,
#             "loss": exp['loss'], "rate": exp['sample_rate']
#         }

#         print(f"\n  mIoU: {miou:.4f}")
#         print(f"  Per-class IoU:")
#         for cls, iou in per_class.items():
#             bar = ""
#             if iou is not None:
#                 filled = int(iou * 20)
#                 bar = f" [{'█' * filled}{'░' * (20 - filled)}] {iou:.4f}"
#             else:
#                 bar = " N/A"
#             print(f"    {cls:<20}{bar}")

#         # Save visual predictions
#         print(f"\n  Saving visual predictions...")
#         save_visuals(exp, device, val_dataset)

#     # Final comparison table
#     print(f"\n\n{'='*60}")
#     print("  FINAL COMPARISON TABLE")
#     print(f"{'='*60}")
#     print(f"  {'Experiment':<22} {'Loss':<8} {'Rate':>5}  {'mIoU':>7}")
#     print(f"  {'-'*48}")
#     for exp in EXPERIMENTS:
#         if exp['name'] not in all_results:
#             continue
#         r = all_results[exp['name']]
#         print(f"  {exp['name']:<22} {r['loss']:<8} {r['rate']*100:>4.0f}%  {r['miou']:.4f}")

#     # Per-class comparison
#     print(f"\n  PER-CLASS IoU COMPARISON")
#     print(f"  {'-'*60}")
#     header = f"  {'Class':<20}"
#     for exp in EXPERIMENTS:
#         if exp['name'] in all_results:
#             header += f"  {exp['name']:>18}"
#     print(header)
#     print(f"  {'-'*60}")

#     for cls in CLASS_NAMES:
#         row = f"  {cls:<20}"
#         for exp in EXPERIMENTS:
#             if exp['name'] not in all_results:
#                 continue
#             iou = all_results[exp['name']]['per_class'][cls]
#             row += f"  {'N/A':>18}" if iou is None else f"  {iou:>18.4f}"
#         print(row)

#     # Save results
#     os.makedirs(OUTPUT_DIR, exist_ok=True)
#     with open(os.path.join(OUTPUT_DIR, "eval_results.txt"), "w") as f:
#         f.write("EVALUATION RESULTS\n")
#         f.write("=" * 60 + "\n\n")
#         for exp in EXPERIMENTS:
#             if exp['name'] not in all_results:
#                 continue
#             r = all_results[exp['name']]
#             f.write(f"Experiment : {exp['name']}\n")
#             f.write(f"Loss       : {r['loss']}\n")
#             f.write(f"Sample rate: {r['rate']*100:.0f}%\n")
#             f.write(f"mIoU       : {r['miou']:.4f}\n")
#             f.write("Per-class IoU:\n")
#             for cls, iou in r['per_class'].items():
#                 val = f"{iou:.4f}" if iou is not None else "N/A"
#                 f.write(f"  {cls:<20}: {val}\n")
#             f.write("\n")

#     print(f"\n✅ eval_results.txt saved to {OUTPUT_DIR}/")
#     print(f"✅ Prediction images saved to {OUTPUT_DIR}/")


# if __name__ == "__main__":
#     main()