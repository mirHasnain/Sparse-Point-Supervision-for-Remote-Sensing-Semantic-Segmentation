"""
2_loss.py — Partial Cross-Entropy Loss
=======================================

WHAT THIS FILE CONTAINS:
-------------------------
Two loss classes:
    1. PartialCELoss      — standard CE, only on labeled pixels
    2. PartialFocalLoss   — focal CE, only on labeled pixels (handles class imbalance)

IMPORT IN OTHER FILES LIKE:
----------------------------
    from loss import PartialCELoss, PartialFocalLoss

IGNORE INDEX:
-------------
    255 = pixel is UNLABELED → skip it in loss calculation
    0-6 = pixel is LABELED   → include it in loss calculation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


IGNORE_INDEX = 255


# =============================================================================
# LOSS 1: Partial Cross-Entropy Loss
# =============================================================================

class PartialCELoss(nn.Module):
    """
    Standard Cross-Entropy loss computed ONLY on labeled pixels.

    FOR AN NLP PERSON:
    ------------------
    Exactly like token classification loss, but tokens with label=255
    are masked out and don't contribute to the loss at all.

    HOW IT WORKS:
    -------------
    prediction : (B, C, H, W)  — model output, C scores per pixel
    target     : (B, H, W)     — class IDs, 255 where unlabeled

    Step 1: compute CE loss for every pixel → shape (B, H, W)
    Step 2: set loss = 0 where target == 255
    Step 3: sum remaining losses / number of labeled pixels

    FORMULA (from PDF):
    -------------------
        pfCE = Σ( CE(pred, GT) × MASK_labeled ) / Σ MASK_labeled
    """

    def __init__(self, num_classes=7, ignore_index=IGNORE_INDEX):
        super().__init__()
        self.num_classes   = num_classes
        self.ignore_index  = ignore_index

        # PyTorch's built-in CE with ignore_index does exactly what we want
        # reduction='none' means: return per-pixel loss, don't average yet
        self.ce = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            reduction='none'
        )

    def forward(self, pred, target):
        """
        Args:
            pred   : tensor (B, C, H, W) — raw model logits (before softmax)
            target : tensor (B, H, W)    — class labels, 255 = ignore

        Returns:
            loss   : scalar tensor
        """
        # Step 1: per-pixel CE loss, shape → (B, H, W)
        # Pixels where target==255 automatically get loss=0 due to ignore_index
        per_pixel_loss = self.ce(pred, target)

        # Step 2: build labeled mask  (1 where labeled, 0 where ignored)
        labeled_mask = (target != self.ignore_index).float()  # (B, H, W)

        # Step 3: sum loss over labeled pixels, divide by count of labeled pixels
        num_labeled = labeled_mask.sum().clamp(min=1.0)  # clamp avoids div by zero
        loss = per_pixel_loss.sum() / num_labeled

        return loss


# =============================================================================
# LOSS 2: Partial Focal Loss
# =============================================================================

class PartialFocalLoss(nn.Module):
    """
    Focal Loss computed ONLY on labeled pixels.

    WHY FOCAL LOSS?
    ---------------
    LoveDA has severe class imbalance:
        Background  ~40% of pixels  ← model easily learns this
        Building    ~15%
        Road        ~10%
        Water       ~8%
        Barren      ~3%
        Forest      ~12%
        Agriculture ~12%

    Standard CE treats all pixels equally.
    A pixel the model is already 99% confident about contributes the same
    loss as a pixel the model is totally confused about. That's inefficient.

    Focal Loss adds a factor (1 - p)^gamma that:
        - DOWN-weights easy/confident pixels   → small contribution to loss
        - UP-weights hard/uncertain pixels     → large contribution to loss

    So the model focuses learning on pixels it's struggling with.

    FORMULA:
    --------
        FL(p) = -alpha * (1 - p_t)^gamma * log(p_t)

        where:
            p_t    = model's predicted probability for the correct class
            gamma  = focusing parameter (default 2.0, higher = more focus on hard pixels)
            alpha  = class balancing weight (default 0.25)

    THEN Partial version:
        pfFL = Σ( FL(pred, GT) × MASK_labeled ) / Σ MASK_labeled
    """

    def __init__(self, num_classes=7, ignore_index=IGNORE_INDEX,
                 gamma=2.0, alpha=0.25):
        """
        Args:
            gamma : focusing parameter. 0 = standard CE. Higher = more focus on hard examples.
            alpha : scalar weight applied to all classes equally
        """
        super().__init__()
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.gamma        = gamma
        self.alpha        = alpha

    def forward(self, pred, target):
        """
        Args:
            pred   : tensor (B, C, H, W) — raw model logits
            target : tensor (B, H, W)    — class labels, 255 = ignore

        Returns:
            loss   : scalar tensor
        """
        B, C, H, W = pred.shape

        # Step 1: replace ignore pixels temporarily with 0
        # (so they don't crash the gather operation below)
        target_clean = target.clone()
        target_clean[target == self.ignore_index] = 0  # temp, will be masked out

        # Step 2: softmax → probabilities, shape (B, C, H, W)
        probs = F.softmax(pred, dim=1)

        # Step 3: get probability of the CORRECT class for each pixel
        # target_clean shape: (B, H, W) → need (B, 1, H, W) to gather
        target_expanded = target_clean.unsqueeze(1)            # (B, 1, H, W)
        p_t = probs.gather(dim=1, index=target_expanded)       # (B, 1, H, W)
        p_t = p_t.squeeze(1)                                   # (B, H, W)

        # Step 4: compute focal weight = (1 - p_t)^gamma
        focal_weight = (1.0 - p_t) ** self.gamma               # (B, H, W)

        # Step 5: compute log loss = -log(p_t), clamped for numerical stability
        log_p_t = torch.log(p_t.clamp(min=1e-8))              # (B, H, W)

        # Step 6: focal loss per pixel
        per_pixel_loss = -self.alpha * focal_weight * log_p_t  # (B, H, W)

        # Step 7: mask out unlabeled pixels
        labeled_mask = (target != self.ignore_index).float()   # (B, H, W)
        per_pixel_loss = per_pixel_loss * labeled_mask

        # Step 8: mean over labeled pixels only
        num_labeled = labeled_mask.sum().clamp(min=1.0)
        loss = per_pixel_loss.sum() / num_labeled

        return loss


# =============================================================================
# QUICK SANITY CHECK — run this file directly to verify both losses work
# =============================================================================

if __name__ == "__main__":
    print("Testing Partial CE Loss and Partial Focal Loss...")
    print()

    B, C, H, W = 2, 7, 256, 256  # batch=2, 7 classes, 256x256 image

    # Fake model output (random logits)
    # requires_grad=True simulates real model output which always has gradients
    pred = torch.randn(B, C, H, W, requires_grad=True)

    # Fake target: mostly 255 (unlabeled), a few labeled pixels
    target = torch.full((B, H, W), 255, dtype=torch.long)

    # Label ~1% of pixels randomly
    num_pixels   = H * W
    num_labeled  = int(num_pixels * 0.01)

    for b in range(B):
        indices = torch.randperm(num_pixels)[:num_labeled]
        rows    = indices // W
        cols    = indices % W
        labels  = torch.randint(0, C, (num_labeled,))
        target[b, rows, cols] = labels

    labeled_pct = (target != 255).float().mean().item() * 100
    print(f"  Labeled pixels : {labeled_pct:.2f}%")
    print()

    # Test PartialCELoss
    ce_loss_fn = PartialCELoss(num_classes=C)
    ce_loss    = ce_loss_fn(pred, target)
    print(f"  PartialCELoss    : {ce_loss.item():.4f}  ← should be a positive number")

    # Test PartialFocalLoss
    focal_loss_fn = PartialFocalLoss(num_classes=C, gamma=2.0, alpha=0.25)
    focal_loss    = focal_loss_fn(pred, target)
    print(f"  PartialFocalLoss : {focal_loss.item():.4f}  ← should be a positive number")

    # Verify gradients flow (essential for training)
    ce_loss.backward()
    print()
    print("  Gradient check   : PASSED — loss.backward() works correctly")
    print()
    print("✅ Both losses working. Ready for 3_train.py")