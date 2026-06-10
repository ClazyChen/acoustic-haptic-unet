"""
Training script.
Uses mixed-precision training (FP16).
"""

import os
import random
import time
import json
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast
from torch.amp import GradScaler

from model.proposed_unet import ProposedUNet
from model.loss_function import MaskBasedLoss
from data.target_generator import TargetGenerator


class Trainer:
    """Trainer class."""

    def __init__(
        self,
        # Model parameters
        model: nn.Module,
        loss_fn: MaskBasedLoss,
        optimizer: optim.Optimizer,
        device: str = 'cuda',
        # Training parameters
        batch_size: int = 64,
        num_epochs: int = 50,
        # Data generation parameters
        image_size: float = 128.0,
        image_resolution: int = 128,
        center_region_size: float = 80.0,
        focus_radius: float = 4.68,
        min_foci_distance: float = 8.5,
        # Saving parameters
        save_dir: str = "checkpoints",
        # Learning rate scheduling
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
    ):
        """
        Initialize the trainer.

        Args:
            model: Network to train (ProposedUNet)
            loss_fn: Loss function
            optimizer: Optimizer
            device: Device ('cuda' or 'cpu')
            batch_size: Training batch size
            num_epochs: Number of training epochs
            image_size: Image physical size (mm)
            image_resolution: Image pixel resolution
            center_region_size: Central region size (mm)
            focus_radius: Focus radius (mm), default 4.68mm
            min_foci_distance: Minimum distance between foci (mm), default 8.5mm
            save_dir: Model save directory
            scheduler: Learning rate scheduler, optional
        """
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.save_dir = save_dir
        self.scheduler = scheduler

        # Mixed-precision training (only on CUDA devices)
        self.use_amp = (device == 'cuda' and torch.cuda.is_available())
        self.scaler = GradScaler('cuda') if self.use_amp else None
        if device != 'cuda' and not torch.cuda.is_available():
            print(f"Warning: mixed-precision training is only supported on CUDA devices. "
                  f"Current device is {device}; mixed precision has been disabled.")

        # Create save directory
        os.makedirs(save_dir, exist_ok=True)

        # Create target generator (for dynamic training data generation)
        self.target_generator = TargetGenerator(
            image_size=image_size,
            image_resolution=image_resolution,
            center_region_size=center_region_size,
            focus_radius=focus_radius,
            min_foci_distance=min_foci_distance
        )

        # Fixed training configuration
        self.samples_per_epoch = 4096
        self.num_foci = None  # None means random 1-3 foci per sample

    def train_epoch(self, _epoch: int) -> float:
        """Train for one epoch.

        Args:
            _epoch: Current epoch index (not used in the current implementation,
                    retained for future extensibility)

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        # Dynamically generate training data (different data each epoch)
        batches_per_epoch = max(1, self.samples_per_epoch // self.batch_size)

        for _ in range(batches_per_epoch):
            # Dynamically generate a batch of training data (multi-threading enabled for performance)
            # Use the configured number of foci for training
            positive_masks, foci_positions_list = \
                self.target_generator.generate_batch(self.batch_size, num_foci=self.num_foci)

            # Convert to PyTorch tensor
            positive_masks_tensor = torch.from_numpy(positive_masks).float().to(self.device)

            # Input is the positive mask (add channel dimension)
            input_masks = positive_masks_tensor.unsqueeze(1)  # (batch_size, 1, H, W)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass (mixed precision)
            if self.use_amp:
                with autocast('cuda'):
                    phase, amplitude = self.model(input_masks)  # Two outputs: (batch_size, 1, 8, 8)
                    loss = self.loss_fn(
                        phase,
                        foci_positions_list=foci_positions_list,
                        amplitude=amplitude
                    )

                # Backward pass (mixed precision)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                phase, amplitude = self.model(input_masks)
                loss = self.loss_fn(
                    phase,
                    foci_positions_list=foci_positions_list,
                    amplitude=amplitude
                )
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss

    def save_checkpoint(self, epoch: int):
        """
        Save checkpoint.

        Args:
            epoch: Current epoch index
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }

        # Also save scheduler state if it exists
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        # Save latest checkpoint
        checkpoint_path = os.path.join(self.save_dir, 'checkpoint_latest.pth')
        torch.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, checkpoint_path: Optional[str] = None) -> int:
        """
        Load model state from checkpoint.

        Args:
            checkpoint_path: Checkpoint file path. If None, uses the default path
                             (checkpoint_latest.pth).

        Returns:
            Loaded epoch index; returns 0 if loading fails.
        """
        if checkpoint_path is None:
            checkpoint_path = os.path.join(self.save_dir, 'checkpoint_latest.pth')

        if not os.path.exists(checkpoint_path):
            print(f"Warning: checkpoint file does not exist: {checkpoint_path}")
            return 0

        try:
            print(f"Loading checkpoint from: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # Load model state
            self.model.load_state_dict(checkpoint['model_state_dict'])

            # Load optimizer state
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # Load scheduler state (if present)
            if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            start_epoch = checkpoint.get('epoch', 0)
            print(f"Checkpoint loaded successfully. Resuming training from epoch {start_epoch + 1}")

            return start_epoch
        except Exception as e:
            print(f"Failed to load checkpoint: {e}")
            return 0

    def train(self, resume_from_checkpoint: bool = False):
        """
        Main training loop.

        Args:
            resume_from_checkpoint: Whether to resume training from checkpoint
        """
        print("=" * 70)
        print("Starting training")

        # Load checkpoint if resuming
        start_epoch = 0
        if resume_from_checkpoint:
            start_epoch = self.load_checkpoint()
            if start_epoch > 0:
                print(f"Resuming training from epoch {start_epoch + 1}")
            else:
                print("No valid checkpoint found. Starting training from scratch.")
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Training epochs: {self.num_epochs}")
        print(f"Mixed precision: {self.use_amp}")
        print()

        start_time = time.time()

        # Start from start_epoch + 1 (when resuming from checkpoint)
        for epoch in range(start_epoch + 1, self.num_epochs + 1):
            epoch_start_time = time.time()

            # Training
            train_loss = self.train_epoch(epoch)

            # Update learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                # Record LR before update
                old_lr = current_lr
                self.scheduler.step()
                # Check if LR changed and print
                new_lr = self.optimizer.param_groups[0]['lr']
                if abs(new_lr - old_lr) > 1e-8:  # Avoid floating-point noise
                    print(f"Epoch {epoch}: LR adjusted: {old_lr:.2e} -> {new_lr:.2e}")
                current_lr = new_lr

            # Save checkpoint for future resumption
            self.save_checkpoint(epoch)

            # Print progress
            epoch_time = time.time() - epoch_start_time
            print(f"Epoch {epoch}/{self.num_epochs} | "
                  f"Train Loss: {train_loss:.6f} | "
                  f"LR: {current_lr:.2e} | "
                  f"Time: {epoch_time:.2f}s")

        total_time = time.time() - start_time
        print()
        print("=" * 70)
        print("Training complete!")
        print(f"Total training time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
        print("=" * 70)


_DEFAULT_HYPERPARAMETERS = {
    'focus_coverage_weight': 2.0,
    'efficiency_weight': 3.0,
    'peak_intensity_weight': 20.0,
    'min_peak_intensity': 0.2,
    'max_peak_intensity': 0.2,
    'learning_rate': 3e-4
}


def load_hyperparameters(filepath: str) -> Dict[str, float]:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Hyperparameters file not found: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        params = json.load(f)
    return {key: params.get(key, default) for key, default in _DEFAULT_HYPERPARAMETERS.items()}


def main(hyperparameters_file: Optional[str] = None):
    """
    Main function.

    Args:
        hyperparameters_file: Path to hyperparameters file (JSON format).
                              If None, uses default values.
    """
    import argparse

    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Train the model")
    parser.add_argument(
        "--hyperparameters",
        type=str,
        default=None,
        help="Path to hyperparameters file (JSON). Uses defaults if not specified."
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50; the model converges quickly)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size (default: 64)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from checkpoint_latest.pth (default: False)"
    )
    parser.add_argument(
        "--base_channels",
        type=int,
        default=64,
        choices=[64, 32, 16, 8],
        help="Base number of model channels (default: 64; options: 64/32/16/8)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0)"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Model save directory (optional; uses default directory if not specified)"
    )
    parser.add_argument(
        "--loss_focus_coverage_weight",
        type=float,
        default=None,
        help="Ablation: override focus_coverage_weight (corresponds to L_bal in the paper); "
             "uses hyperparameter file / default if not specified"
    )
    parser.add_argument(
        "--loss_efficiency_weight",
        type=float,
        default=None,
        help="Ablation: override efficiency_weight (corresponds to L_foc in the paper); "
             "uses hyperparameter file / default if not specified"
    )
    parser.add_argument(
        "--loss_peak_intensity_weight",
        type=float,
        default=None,
        help="Ablation: override peak_intensity_weight (corresponds to L_ran in the paper); "
             "uses hyperparameter file / default if not specified"
    )

    args = parser.parse_args()

    # Priority: command-line args > function args > defaults
    hyperparameters_file = args.hyperparameters or hyperparameters_file
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    base_channels = args.base_channels
    seed = args.seed

    # Random seed (for reproducibility)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load hyperparameters
    if hyperparameters_file:
        try:
            print(f"Loading hyperparameters from file: {hyperparameters_file}")
            params = load_hyperparameters(hyperparameters_file)
            print("Hyperparameters loaded successfully:")
            for key, value in params.items():
                print(f"  {key}: {value}")
            hyperparameter_source = "file"
        except Exception as e:
            print(f"Warning: failed to load hyperparameters file ({e}). Using defaults.")
            params = _DEFAULT_HYPERPARAMETERS.copy()
            hyperparameter_source = "defaults (load failed)"
    else:
        params = _DEFAULT_HYPERPARAMETERS.copy()
        hyperparameter_source = "defaults"
        print("Using default hyperparameters:")
        for key, value in params.items():
            print(f"  {key}: {value}")

    print(f"\nHyperparameter source: {hyperparameter_source}")
    print()

    # Model parameters
    model = ProposedUNet(base_channels=base_channels)
    save_dir = args.save_dir or "checkpoints"

    # Loss function (using loaded hyperparameters)
    # Allow overriding select loss weights for ablation experiments
    focus_coverage_weight = args.loss_focus_coverage_weight if args.loss_focus_coverage_weight is not None else params['focus_coverage_weight']
    efficiency_weight = args.loss_efficiency_weight if args.loss_efficiency_weight is not None else params['efficiency_weight']
    peak_intensity_weight = args.loss_peak_intensity_weight if args.loss_peak_intensity_weight is not None else params['peak_intensity_weight']
    print("Loss weights (effective values):")
    print(f"  focus_coverage_weight (L_bal): {focus_coverage_weight}", flush=True)
    print(f"  efficiency_weight     (L_foc): {efficiency_weight}", flush=True)
    print(f"  peak_intensity_weight (L_ran): {peak_intensity_weight}", flush=True)

    loss_fn = MaskBasedLoss(
        f=40000.0,
        array_width=8,
        array_height=8,
        d=10.0,
        z=50.0,
        image_resolution=128,
        image_size=128.0,
        device=device,
        # Use loaded hyperparameters
        focus_coverage_weight=focus_coverage_weight,  # Corresponds to L_bal in the paper
        efficiency_weight=efficiency_weight,          # Corresponds to L_foc in the paper
        peak_intensity_weight=peak_intensity_weight,  # Corresponds to L_ran in the paper
        min_peak_intensity=params['min_peak_intensity'],
        max_peak_intensity=params['max_peak_intensity'],
        focus_radius=4.68           # Focus radius (mm)
    )

    # Optimizer (using loaded learning rate)
    optimizer = optim.Adam(model.parameters(), lr=params['learning_rate'])

    # Learning rate scheduler (CosineAnnealingWarmRestarts helps escape local optima)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-6
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        batch_size=batch_size,
        num_epochs=num_epochs,
        scheduler=scheduler,
        save_dir=save_dir
    )

    # Start training
    trainer.train(resume_from_checkpoint=args.resume)


if __name__ == "__main__":
    main()
