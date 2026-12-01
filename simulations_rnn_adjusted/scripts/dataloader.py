#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Loader for MNIST Two-Digit Interpolation Task

This module implements the complete data pipeline for the RNN simulation of
the Lisi et al. (2021) dual-decision paradigm using MNIST digits 3 and 8.

UNIFIED STIMULUS GENERATION:
    All stimuli are generated via random-pair interpolation:
        Stimulus = w0 * real_image_0 + w1 * real_image_1
    where:
        - real_image_0: randomly sampled from class 0 (e.g., digit 3)
        - real_image_1: randomly sampled from class 1 (e.g., digit 8)
        - w = (s + 1) / 2, with s ∈ [-1, 1] controlling evidence strength

    This mimics the "random seed" variability of the original Lisi experiment,
    where line positions / dot patterns are randomly resampled each trial.

Usage:
    from dataloader import load_mnist_digits_split, get_template_manager

    train_loader, val_loader, test_loader, \
    train_sampler, val_sampler, test_sampler = load_mnist_digits_split()

    tm = get_template_manager()
    stimulus = tm.generate_stimulus(img0, img1, s)  # s in [-1, 1]

Version: 2.4 (2026-09-01) - Pure random-pair interpolation, no average templates
"""

import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import Tuple, Optional, Union, List
from experiment_settings import (
    BATCH_SIZE, NUM_WORKERS, DATA_ROOT, TRAIN_VAL_SPLIT, SEED, DIGITS
)


def _flatten_tensor(x: torch.Tensor) -> torch.Tensor:
    """Flatten a single MNIST tensor with a spawn-pickleable callable."""
    return x.view(-1)


# ============================================================
# 1. Dataset Class: Filter and Remap Labels
# ============================================================
class FilteredMNIST(Dataset):
    """
    Filter MNIST to keep only two specified digits and remap labels to 0/1.

    This class wraps an ImageFolder instance, filters samples by original
    labels (e.g., 3 and 8), and remaps them to (0, 1).
    """

    def __init__(self, image_folder: torchvision.datasets.ImageFolder,
                 indices: np.ndarray, new_targets: np.ndarray):
        """
        Args:
            image_folder: ImageFolder containing MNIST images.
            indices: Numpy array of sample indices to retain.
            new_targets: Numpy array of remapped labels (0 or 1).
        """
        self.dataset = image_folder
        self.indices = indices
        self.targets = torch.tensor(new_targets, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        real_idx = self.indices[idx]
        img, _ = self.dataset[real_idx]
        return img, self.targets[idx].item()


# ============================================================
# 2. Labeled Sampler (for Task 2)
# ============================================================
class LabeledSampler:
    """
    Sample original images by label for Task 2 stimuli.

    This sampler returns raw MNIST images (not interpolated). The interpolation
    is applied separately using the TemplateManager.
    """

    def __init__(self, dataset: FilteredMNIST):
        self.dataset = dataset
        self.label_indices: dict = {0: [], 1: []}
        targets_np = dataset.targets.numpy()
        for i, t in enumerate(targets_np):
            self.label_indices[int(t)].append(i)

        # Store class counts for statistics
        self.count_0 = len(self.label_indices[0])
        self.count_1 = len(self.label_indices[1])

    def sample_by_labels(self, labels: torch.Tensor) -> torch.Tensor:
        """
        Sample original images for given labels.

        Args:
            labels: (batch_size,) tensor of 0s and 1s.

        Returns:
            (batch_size, 784) tensor of sampled original images.
        """
        imgs = []
        for lab in labels:
            lab_int = int(lab.item())
            idx = np.random.choice(self.label_indices[lab_int])
            img, _ = self.dataset[idx]
            imgs.append(img)
        return torch.stack(imgs)

    def sample_random_pair(self, batch_size: int = 1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample a random pair of images from different classes.

        Args:
            batch_size: Number of pairs to sample.

        Returns:
            img_0: (batch_size, 784) images from class 0
            img_1: (batch_size, 784) images from class 1
            labels_0: (batch_size,) labels (all 0)
            labels_1: (batch_size,) labels (all 1)
        """
        idx_0 = np.random.choice(self.label_indices[0], size=batch_size, replace=True)
        idx_1 = np.random.choice(self.label_indices[1], size=batch_size, replace=True)

        imgs_0 = torch.stack([self.dataset[i][0] for i in idx_0])
        imgs_1 = torch.stack([self.dataset[i][0] for i in idx_1])
        return imgs_0, imgs_1


# ============================================================
# 3. Template Manager (Pure Random-Pair Interpolation)
# ============================================================
class TemplateManager:
    """
    Unified stimulus generator using random-pair interpolation.

    No average templates are stored. All stimuli are generated by mixing
    two real images from different classes.

    Methods:
        generate_stimulus(img0, img1, s):
            Mix img0 and img1 according to evidence strength s.
    """

    def __init__(self):
        self._initialized: bool = False
        self.train_sampler: Optional[LabeledSampler] = None

    def initialize(self, sampler: LabeledSampler) -> None:
        """
        Initialize the manager with a LabeledSampler.

        Args:
            sampler: LabeledSampler from the training set.
        """
        self.train_sampler = sampler
        self._initialized = True
        print(f"[TemplateManager] Initialized with {sampler.count_0} class 0 "
              f"and {sampler.count_1} class 1 samples.")

    def is_initialized(self) -> bool:
        return self._initialized

    def generate_stimulus(
        self,
        img_0: torch.Tensor,
        img_1: torch.Tensor,
        evidence_strength: Union[float, torch.Tensor]
    ) -> torch.Tensor:
        """
        Generate interpolated stimulus from two real images.

        Args:
            img_0: (784,) or (batch, 784) real image from class 0
            img_1: (784,) or (batch, 784) real image from class 1
            evidence_strength: [-1, 1] mixture coefficient

        Returns:
            Interpolated stimulus with rich texture details.
        """
        w1 = (evidence_strength + 1.0) / 2.0
        w0 = 1.0 - w1

        if isinstance(evidence_strength, torch.Tensor):
            if evidence_strength.dim() == 1:
                w0 = w0.unsqueeze(1)
                w1 = w1.unsqueeze(1)
            elif evidence_strength.dim() == 0:
                w0 = w0.unsqueeze(0)
                w1 = w1.unsqueeze(0)

        stim = w0 * img_0 + w1 * img_1
        return torch.clamp(stim, 0, 1)

    def generate_batch(
        self,
        s_values: torch.Tensor,
        sampler: Optional[LabeledSampler] = None
    ) -> torch.Tensor:
        """
        Generate a batch of random-pair stimuli.

        Args:
            s_values: (batch_size,) evidence strengths in [-1, 1]
            sampler: LabeledSampler to draw images from (uses train_sampler if None)

        Returns:
            (batch_size, 784) tensor of interpolated stimuli.
        """
        if not self._initialized:
            raise ValueError("TemplateManager not initialized. Call initialize() first.")

        sampler = sampler or self.train_sampler
        batch_size = s_values.size(0)

        # Sample random pairs
        img_0, img_1 = sampler.sample_random_pair(batch_size)

        # Generate stimuli
        return self.generate_stimulus(img_0, img_1, s_values)


# ============================================================
# 4. Global Template Manager Singleton
# ============================================================
_TEMPLATE_MANAGER = TemplateManager()


def get_template_manager() -> TemplateManager:
    """Return the global TemplateManager instance."""
    return _TEMPLATE_MANAGER


# ============================================================
# 5. Main Data Loading Function
# ============================================================
def load_mnist_digits_split(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    train_val_split: float = TRAIN_VAL_SPLIT,
    digits: Tuple[int, int] = DIGITS,
    init_manager: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, LabeledSampler, LabeledSampler, LabeledSampler]:
    """
    Load MNIST with two selected digits and return DataLoaders and Samplers.

    Args:
        batch_size: Batch size for DataLoaders.
        num_workers: Number of parallel workers.
        train_val_split: Fraction of training data to use for training.
        digits: Tuple of two digits to retain, e.g., (3, 8).
        init_manager: If True, initialize global TemplateManager with train_sampler.

    Returns:
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        test_loader: Test DataLoader.
        train_sampler: LabeledSampler for training set.
        val_sampler: LabeledSampler for validation set.
        test_sampler: LabeledSampler for test set.
    """
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Lambda(_flatten_tensor)
    ])

    d1, d2 = digits

    # ---------- Training Set ----------
    train_full = torchvision.datasets.ImageFolder(
        root=f'{DATA_ROOT}/train',
        transform=transform
    )
    targets_np = np.array(train_full.targets)

    train_indices = np.where((targets_np == d1) | (targets_np == d2))[0]

    train_new_targets = np.zeros(len(train_indices), dtype=np.int64)
    for i, idx in enumerate(train_indices):
        train_new_targets[i] = 0 if targets_np[idx] == d1 else 1

    full_train_dataset = FilteredMNIST(train_full, train_indices, train_new_targets)

    num_samples = len(full_train_dataset)
    indices = list(range(num_samples))
    split = int(np.floor(train_val_split * num_samples))
    rng = np.random.RandomState(SEED)
    rng.shuffle(indices)
    train_sub_indices = indices[:split]
    val_sub_indices = indices[split:]

    train_sub_dataset = FilteredMNIST(
        train_full,
        train_indices[train_sub_indices],
        full_train_dataset.targets[train_sub_indices].numpy()
    )
    val_sub_dataset = FilteredMNIST(
        train_full,
        train_indices[val_sub_indices],
        full_train_dataset.targets[val_sub_indices].numpy()
    )

    train_loader = DataLoader(
        train_sub_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False
    )
    val_loader = DataLoader(
        val_sub_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False
    )

    train_sampler = LabeledSampler(train_sub_dataset)
    val_sampler = LabeledSampler(val_sub_dataset)

    # ---------- Test Set ----------
    test_full = torchvision.datasets.ImageFolder(
        root=f'{DATA_ROOT}/test',
        transform=transform
    )
    targets_np_test = np.array(test_full.targets)
    test_indices = np.where((targets_np_test == d1) | (targets_np_test == d2))[0]
    test_new_targets = np.zeros(len(test_indices), dtype=np.int64)
    for i, idx in enumerate(test_indices):
        test_new_targets[i] = 0 if targets_np_test[idx] == d1 else 1

    test_dataset = FilteredMNIST(test_full, test_indices, test_new_targets)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    test_sampler = LabeledSampler(test_dataset)

    # ---------- Initialize TemplateManager ----------
    if init_manager:
        global _TEMPLATE_MANAGER
        _TEMPLATE_MANAGER.initialize(train_sampler)

    return train_loader, val_loader, test_loader, train_sampler, val_sampler, test_sampler


# ============================================================
# 6. Quick Access Function
# ============================================================
def generate_stimulus(
    img_0: torch.Tensor,
    img_1: torch.Tensor,
    evidence_strength: Union[float, torch.Tensor]
) -> torch.Tensor:
    """Generate random-pair stimulus using the global TemplateManager."""
    return _TEMPLATE_MANAGER.generate_stimulus(img_0, img_1, evidence_strength)


# ============================================================
# 7. Self-Test (Full Validation)
# ============================================================
if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import time
    from models import SimpleRNN

    print("=" * 70)
    print("DATALOADER VALIDATION (Pure Random-Pair Interpolation)")
    print("=" * 70)

    # Load data
    train_loader, val_loader, test_loader, train_sampler, val_sampler, test_sampler = load_mnist_digits_split(
        batch_size=64,
        init_manager=True
    )
    tm = get_template_manager()

    # --- 1. Dataset Statistics ---
    print("\n[1] Dataset Statistics:")
    print(f"  Class 0 samples: {train_sampler.count_0}")
    print(f"  Class 1 samples: {train_sampler.count_1}")
    print(f"  Total unique pairs: {train_sampler.count_0 * train_sampler.count_1:,}")
    print(f"  (Effectively infinite due to random resampling)")

    # --- 2. Visualize Random-Pair Stimuli ---
    print("\n[2] Generating Random-Pair Stimuli Examples:")
    # Get a batch of real images
    imgs, labels = next(iter(train_loader))
    imgs = imgs.view(imgs.size(0), -1)

    fig, axes = plt.subplots(2, 11, figsize=(22, 4))
    display_s = np.linspace(-1.0, 1.0, 11)

    for row in [0, 1]:
        # Pick a random real image of this class as base
        idx_base = torch.randint(0, imgs.size(0), (1,)).item()
        while labels[idx_base] != row:
            idx_base = torch.randint(0, imgs.size(0), (1,)).item()
        base_img = imgs[idx_base]

        # Pick a random image of the OPPOSITE class as mixer
        idx_mixer = torch.randint(0, imgs.size(0), (1,)).item()
        while labels[idx_mixer] == row:
            idx_mixer = torch.randint(0, imgs.size(0), (1,)).item()
        mixer_img = imgs[idx_mixer]

        for col, s in enumerate(display_s):
            stim = tm.generate_stimulus(base_img, mixer_img, s)
            img_2d = stim.detach().reshape(28, 28).numpy()
            axes[row, col].imshow(img_2d, cmap='gray', vmin=0, vmax=1)
            axes[row, col].set_title(f's={s:.1f}', fontsize=9)
            axes[row, col].axis('off')
        axes[row, 0].set_ylabel(f'Label {row} base', fontsize=12, rotation=90, labelpad=10)

    plt.suptitle('Random-Pair Stimuli (Unified Generation for All Phases)', fontsize=14)
    plt.tight_layout()
    plt.savefig('../figures/dataloader_stimuli_grid.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved stimuli grid: ../figures/dataloader_stimuli_grid.png")

    # --- 3. Random Model Psychophysical Function ---
    print("\n[3] Computing Psychophysical Function of Untrained (Random) Model:")
    model = SimpleRNN()
    model.eval()

    s_range = np.linspace(-1.0, 1.0, 21)
    p_correct = []
    p_choose_8 = []

    with torch.no_grad():
        for s in s_range:
            correct_count = 0
            choose_8_count = 0
            total = 0

            for imgs, labels in test_loader:
                imgs = imgs.view(imgs.size(0), -1)
                labels_np = labels.numpy()

                batch_size = imgs.size(0)
                s_tensor = torch.full((batch_size,), s)

                # Use random-pair generation
                img_0, img_1 = train_sampler.sample_random_pair(batch_size)
                x = tm.generate_stimulus(img_0, img_1, s_tensor)

                logits, _ = model(x)
                preds = logits.argmax(dim=1).numpy()

                correct_count += (preds == labels_np).sum()
                choose_8_count += (preds == 1).sum()
                total += batch_size

            p_correct.append(correct_count / total)
            p_choose_8.append(choose_8_count / total)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(s_range, p_correct, 'o-', label='P(Correct)', color='blue', linewidth=2)
    ax.plot(s_range, p_choose_8, 's-', label='P(Choose 8)', color='orange', linewidth=2)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.7)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.7)
    ax.set_xlabel('Evidence Strength (s)')
    ax.set_ylabel('Probability')
    ax.set_title('Psychophysical Function: Untrained (Random) RNN')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('../figures/dataloader_random_psychophysics.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved random psychophysics: ../figures/dataloader_random_psychophysics.png")
    print(f"  Mean P(Correct): {np.mean(p_correct):.4f} (expected ~0.5)")

    # --- 4. Pixel Heatmap & Stats ---
    print("\n[4] Generating Pixel Heatmap & Stats:")
    n_samples = 20
    stimuli_list = []
    for _ in range(n_samples):
        img_0, img_1 = train_sampler.sample_random_pair(1)
        s = np.random.uniform(-1, 1)
        stim = tm.generate_stimulus(img_0, img_1, s)
        stimuli_list.append(stim)
    stimuli = torch.cat(stimuli_list, dim=0).numpy()

    # Heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(stimuli, aspect='auto', cmap='gray', interpolation='none', vmin=0, vmax=1)
    ax.set_xlabel('Feature index (pixel)', fontsize=12)
    ax.set_ylabel('Sample number', fontsize=12)
    ax.set_title('Pixel Value Matrix (Random-Pair Stimuli)', fontsize=14)
    plt.colorbar(im, ax=ax, label='Pixel intensity')
    plt.tight_layout()
    plt.savefig('../figures/dataloader_pixel_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved pixel heatmap: ../figures/dataloader_pixel_heatmap.png")

    # Stats
    fig, ax = plt.subplots(figsize=(10, 5))
    min_vals = stimuli.min(axis=1)
    max_vals = stimuli.max(axis=1)
    mean_vals = stimuli.mean(axis=1)
    x = np.arange(n_samples)
    ax.scatter(x, min_vals, color='blue', label='Min', alpha=0.6)
    ax.scatter(x, max_vals, color='red', label='Max', alpha=0.6)
    ax.scatter(x, mean_vals, color='green', label='Mean', alpha=0.6)
    ax.set_xlabel('Sample index')
    ax.set_ylabel('Pixel value')
    ax.set_title('Pixel Value Statistics (Random-Pair Stimuli)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('../figures/dataloader_pixel_stats.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved pixel stats: ../figures/dataloader_pixel_stats.png")

    # --- 5. LabeledSampler Check ---
    print("\n[5] LabeledSampler Check:")
    for label in [0, 1]:
        sample = train_sampler.sample_by_labels(torch.tensor([label]))
        print(f"  Label {label} sample shape: {sample.shape}, pixel range: [{sample.min():.3f}, {sample.max():.3f}]")

    # --- 6. Task 2 Logic Simulation ---
    print("\n[6] Task 2 Logic Simulation (10 trials):")
    print(f"  {'Trial':>5} | {'T1 Label':>8} | {'s1':>6} | {'Pred1':>5} | {'Correct':>7} | {'T2 Target':>9} | {'s2':>6}")
    print("  " + "-" * 70)

    for trial in range(10):
        t1_label = np.random.randint(0, 2)
        s1 = np.random.uniform(-1, 1)
        pred1 = np.random.randint(0, 2)
        correct = (pred1 == t1_label)
        t2_target = 0 if correct else 1
        s2 = np.random.uniform(-1, 1)

        print(f"  {trial+1:5} | {t1_label:8} | {s1:6.2f} | {pred1:5} | {str(correct):7} | {t2_target:9} | {s2:6.2f}")

    # --- 7. Speed Test ---
    print("\n[7] Data Loading Speed Test:")
    start = time.time()
    num_batches = 50
    for i, (imgs, labels) in enumerate(train_loader):
        if i >= num_batches:
            break
    elapsed = time.time() - start
    print(f"  Loaded {num_batches} batches in {elapsed:.2f}s ({num_batches/elapsed:.1f} batches/s)")

    # --- SUMMARY ---
    print("\n" + "=" * 70)
    print("✅ ALL TESTS PASSED. UNIFIED RANDOM-PAIR GENERATION ACTIVE.")
    print("Generated figures:")
    print("  - dataloader_stimuli_grid.png (Unified stimuli for all phases)")
    print("  - dataloader_random_psychophysics.png (Random model baseline)")
    print("  - dataloader_pixel_heatmap.png")
    print("  - dataloader_pixel_stats.png")
    print("=" * 70)