"""
LoveDA Dataset — Download + Loading Script
==========================================

WHAT IS LoveDA?
---------------
LoveDA is a real remote sensing land-cover segmentation dataset.
Paper: https://arxiv.org/abs/2110.08733

Images: Aerial RGB images from Nanjing, Changzhou, Wuhan (China)
Masks:  Per-pixel class labels
Size:   ~2.5GB total

7 CLASSES:
    0 = Background
    1 = Building
    2 = Road
    3 = Water
    4 = Barren
    5 = Forest
    6 = Agriculture

FOLDER STRUCTURE AFTER DOWNLOAD:
---------------------------------
LoveDA/
├── Train/
│   ├── Urban/
│   │   ├── images_png/     ← RGB images (.png)
│   │   └── masks_png/      ← Mask files (.png)
│   └── Rural/
│       ├── images_png/
│       └── masks_png/
└── Val/
    ├── Urban/
    │   ├── images_png/
    │   └── masks_png/
    └── Rural/
        ├── images_png/
        └── masks_png/

HOW TO RUN:
-----------
    python loveda_dataset.py

REQUIREMENTS:
-----------
    pip install torch torchvision pillow numpy
"""

import os
import zipfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

# ------------------------------------------------------------------ #
# STEP 1 — DOWNLOAD
# ------------------------------------------------------------------ #

# Official LoveDA download links (hosted on Zenodo)
DOWNLOAD_URLS = {
    "Train.zip": "https://zenodo.org/record/5706578/files/Train.zip",
    "Val.zip":   "https://zenodo.org/record/5706578/files/Val.zip",
}

def download_loveda(save_dir="LoveDA"):
    """
    Downloads and extracts LoveDA Train + Val splits.

    Args:
        save_dir: folder where data will be saved
    """
    os.makedirs(save_dir, exist_ok=True)

    for filename, url in DOWNLOAD_URLS.items():
        zip_path = os.path.join(save_dir, filename)

        # Skip if already downloaded
        if os.path.exists(zip_path):
            print(f"  Already downloaded: {filename}")
        else:
            print(f"  Downloading {filename} (~1.2GB each, please wait)...")
            def progress(block_num, block_size, total_size):
                downloaded = block_num * block_size
                pct = min(downloaded / total_size * 100, 100)
                print(f"\r    {pct:.1f}%", end="", flush=True)
            urllib.request.urlretrieve(url, zip_path, reporthook=progress)
            print()  # newline after progress

        # Extract if not already extracted
        extract_marker = zip_path.replace(".zip", "")
        if not os.path.exists(extract_marker):
            print(f"  Extracting {filename}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(save_dir)
            print(f"  Done.")
        else:
            print(f"  Already extracted: {filename}")

    print(f"\n✅ LoveDA dataset ready at: {os.path.abspath(save_dir)}/")


# ------------------------------------------------------------------ #
# STEP 2 — DATASET CLASS
# ------------------------------------------------------------------ #

CLASS_NAMES = {
    0: "Background",
    1: "Building",
    2: "Road",
    3: "Water",
    4: "Barren",
    5: "Forest",
    6: "Agriculture",
}
NUM_CLASSES = 7
IGNORE_INDEX = 255  # pixels with this value are ignored during loss computation


class LoveDADataset:
    """
    Simple dataset loader for LoveDA.

    Each sample returns:
        image  — PIL Image (RGB)
        mask   — numpy array (H, W), values 0–6, 255=ignore

    Args:
        root:    path to the LoveDA/ folder
        split:   "Train" or "Val"
        scene:   "Urban", "Rural", or "Both"
    """

    def __init__(self, root="LoveDA", split="Train", scene="Both"):
        self.root   = root
        self.split  = split
        self.scene  = scene

        self.samples = []  # list of (image_path, mask_path) tuples
        self._collect_samples()

    def _collect_samples(self):
        scenes = ["Urban", "Rural"] if self.scene == "Both" else [self.scene]

        for sc in scenes:
            img_dir  = Path(self.root) / self.split / sc / "images_png"
            mask_dir = Path(self.root) / self.split / sc / "masks_png"

            if not img_dir.exists():
                raise FileNotFoundError(
                    f"Could not find: {img_dir}\n"
                    f"Did you run download_loveda() first?"
                )

            img_files = sorted(img_dir.glob("*.png"))
            for img_path in img_files:
                mask_path = mask_dir / img_path.name
                if mask_path.exists():
                    self.samples.append((str(img_path), str(mask_path)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        # LoveDA masks: pixel values are class IDs (1-indexed in raw files)
        # We remap: raw 0 → ignore (255), raw 1-7 → classes 0-6
        mask_raw = np.array(Image.open(mask_path))
        mask = np.where(mask_raw == 0, IGNORE_INDEX, mask_raw - 1).astype(np.uint8)

        return image, mask

    def summary(self):
        print(f"\nLoveDA Dataset Summary")
        print(f"  Split  : {self.split}")
        print(f"  Scene  : {self.scene}")
        print(f"  Samples: {len(self.samples)}")
        if self.samples:
            img, mask = self[0]
            print(f"  Image size : {img.size} (W x H)")
            print(f"  Mask shape : {np.array(mask).shape}")
            print(f"  Classes in first mask: {sorted(set(np.unique(mask).tolist()) - {255})}")


# ------------------------------------------------------------------ #
# STEP 3 — PYTORCH DATALOADER (optional, only if torch is available)
# ------------------------------------------------------------------ #

def get_torch_dataloader(root="LoveDA", split="Train", scene="Both",
                         img_size=512, batch_size=8, shuffle=True):
    """
    Wraps LoveDADataset in a PyTorch DataLoader with transforms.

    Returns a torch DataLoader where each batch contains:
        images:  tensor (B, 3, H, W)  — normalized float
        masks:   tensor (B, H, W)     — long, values 0-6 or 255
    """
    try:
        import torch
        from torch.utils.data import Dataset, DataLoader
        import torchvision.transforms.functional as TF
    except ImportError:
        raise ImportError("Install PyTorch first: pip install torch torchvision")

    class _TorchWrapper(Dataset):
        def __init__(self, base_dataset, img_size):
            self.base = base_dataset
            self.img_size = img_size
            self.mean = [0.485, 0.456, 0.406]
            self.std  = [0.229, 0.224, 0.225]

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            image, mask = self.base[idx]

            # Resize
            image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
            mask  = Image.fromarray(mask).resize(
                        (self.img_size, self.img_size), Image.NEAREST)
            mask  = np.array(mask)

            # Image → tensor, normalize
            image_tensor = TF.to_tensor(image)
            image_tensor = TF.normalize(image_tensor, self.mean, self.std)

            mask_tensor = torch.from_numpy(mask).long()

            return image_tensor, mask_tensor

    base    = LoveDADataset(root=root, split=split, scene=scene)
    wrapped = _TorchWrapper(base, img_size)
    loader  = DataLoader(wrapped, batch_size=batch_size,
                         shuffle=shuffle, num_workers=4, pin_memory=True)
    return loader


# ------------------------------------------------------------------ #
# MAIN — verify everything works
# ------------------------------------------------------------------ #

if __name__ == "__main__":

    # 1. Download
    print("=" * 50)
    print("STEP 1: Downloading LoveDA dataset")
    print("=" * 50)
    download_loveda(save_dir="LoveDA")

    # 2. Load and inspect
    print("\n" + "=" * 50)
    print("STEP 2: Loading dataset")
    print("=" * 50)

    train_set = LoveDADataset(root="LoveDA", split="Train", scene="Both")
    val_set   = LoveDADataset(root="LoveDA", split="Val",   scene="Both")

    train_set.summary()
    val_set.summary()

    # 3. Peek at one sample
    print("\n" + "=" * 50)
    print("STEP 3: Inspecting one sample")
    print("=" * 50)

    image, mask = train_set[0]
    print(f"  image type : {type(image)}")
    print(f"  image size : {image.size}")
    print(f"  mask shape : {mask.shape}")
    print(f"  mask dtype : {mask.dtype}")
    print(f"  class IDs present: {sorted(set(int(v) for v in np.unique(mask) if v != 255))}")
    print(f"  class names: {[CLASS_NAMES[c] for c in sorted(set(int(v) for v in np.unique(mask) if v != 255))]}")

    print("\n✅ Dataset loaded successfully. Ready for next phase.")