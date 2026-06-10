"""
Target acoustic field generation module.
Generates positive excitation region masks for training data.
"""

import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple, List, Optional

import numpy as np


def generate_foci_positions(
    num_foci: int,
    center_region_size: float = 80.0,
    min_distance: float = 10.0,
    image_size: float = 128.0,
    max_attempts: int = 1000,
    rng: Optional[random.Random] = None
) -> List[Tuple[float, float]]:
    """
    Generate focus positions satisfying distance constraints (arbitrary positions allowed,
    not restricted to pixel centers).

    Args:
        num_foci: Number of foci (1-3)
        center_region_size: Central region size (mm), default 80mm
        min_distance: Minimum distance between foci (mm), default 10mm
        image_size: Total image size (mm), default 128mm
        max_attempts: Maximum attempts to avoid infinite loops
        rng: Random number generator. If None, uses the global random module.

    Returns:
        List of focus positions, each as (x, y) coordinates (mm, absolute coordinates,
        arbitrary positions allowed).
    """
    if num_foci < 1 or num_foci > 3:
        raise ValueError("Number of foci must be between 1 and 3")

    # If no RNG is provided, use the global random module
    if rng is None:
        rng = random

    # Compute central region boundaries (physical coordinates)
    # Image center is at (image_size/2, image_size/2)
    # Central region spans from (image_size - center_region_size)/2
    # to (image_size + center_region_size)/2
    region_min_physical = (image_size - center_region_size) / 2
    region_max_physical = (image_size + center_region_size) / 2

    foci_positions = []

    for _ in range(max_attempts):
        # Randomly select a position within the central region
        # (arbitrary positions allowed, not restricted to pixel centers)
        x = rng.uniform(region_min_physical, region_max_physical)
        y = rng.uniform(region_min_physical, region_max_physical)
        new_position = (x, y)

        # Check distance against existing foci
        valid = True
        for existing_pos in foci_positions:
            distance = np.sqrt((x - existing_pos[0])**2 + (y - existing_pos[1])**2)
            if distance < min_distance:
                valid = False
                break

        if valid:
            foci_positions.append(new_position)
            if len(foci_positions) == num_foci:
                return foci_positions

    # If unable to generate enough foci satisfying constraints, return partial results
    if len(foci_positions) > 0:
        return foci_positions
    else:
        raise RuntimeError(
            f"Failed to generate {num_foci} foci satisfying distance constraints within {max_attempts} attempts"
        )


class TargetGenerator:
    """Target acoustic field generator: generates positive excitation region masks."""

    def __init__(
        self,
        image_size: float = 128.0,
        image_resolution: int = 128,
        center_region_size: float = 80.0,
        focus_radius: float = 4.68,
        min_foci_distance: float = 8.5,
        num_workers: Optional[int] = None
    ):
        """
        Initialize the target acoustic field generator.

        Args:
            image_size: Image physical size (mm), default 128mm
            image_resolution: Image pixel resolution, default 128x128
            center_region_size: Central region size (mm), default 80mm
            focus_radius: Focus radius (mm), default 4.68mm
            min_foci_distance: Minimum distance between foci (mm), default 8.5mm
            num_workers: Number of worker threads for multi-threading. If None, defaults to CPU count.
        """
        self.image_size = image_size
        self.image_resolution = image_resolution
        self.center_region_size = center_region_size
        self.focus_radius = focus_radius
        self.min_foci_distance = min_foci_distance
        self.num_workers = num_workers

        # Create coordinate grid (origin at image center)
        x = np.linspace(-image_size/2, image_size/2, image_resolution)
        y = np.linspace(-image_size/2, image_size/2, image_resolution)
        self.X, self.Y = np.meshgrid(x, y)

        # Thread-local storage for multi-threaded environments
        self._local = threading.local()

    def generate_positive_mask(
        self,
        foci_positions: List[Tuple[float, float]]
    ) -> np.ndarray:
        """
        Generate the positive excitation region mask.
        Values are 1 within the focus radius and 0 outside.

        Args:
            foci_positions: List of focus positions, each as (x, y) coordinates
                            (mm, absolute coordinates).

        Returns:
            2D array representing the positive excitation region mask
            (1 within focus radius, 0 outside).
        """
        # Initialize mask to zero
        positive_mask = np.zeros((self.image_resolution, self.image_resolution))

        # Generate circular regions for each focus
        for x, y in foci_positions:
            # Convert coordinates to be relative to image center
            center_x = x - self.image_size / 2
            center_y = y - self.image_size / 2

            # Compute distance to the focus
            distance = np.sqrt((self.X - center_x)**2 + (self.Y - center_y)**2)

            # 1 within radius, 0 outside
            positive_mask = np.maximum(positive_mask, (distance <= self.focus_radius).astype(float))

        return positive_mask

    def generate_sample(
        self,
        num_foci: Optional[int] = None
    ) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
        """Generate a single training sample.

        Args:
            num_foci: Number of foci. If None, randomly generates (1-3).

        Returns:
            (positive_mask, foci_positions)
            - positive_mask: Positive excitation region mask (2D array)
            - foci_positions: List of focus positions, each as (x, y) coordinates
                              (mm, absolute coordinates, arbitrary positions allowed)
        """
        return self._generate_sample_worker(num_foci)

    def _generate_sample_worker(self, num_foci: Optional[int] = None) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
        """Worker helper for generating samples in threads.

        Each thread uses its own random number generator to avoid race conditions.
        RNG is automatically initialized on the first call in single-threaded environments.

        Args:
            num_foci: Number of foci. If None, randomly generates (1-3).

        Returns:
            (positive_mask, foci_positions)
        """
        # Create an independent RNG for each thread
        if not hasattr(self._local, 'rng'):
            self._local.rng = random.Random()
            self._local.rng.seed(int(time.time() * 1000000) + threading.get_ident())

        if num_foci is None:
            num_foci = self._local.rng.randint(1, 3)

        foci_positions = generate_foci_positions(
            num_foci=num_foci,
            center_region_size=self.center_region_size,
            min_distance=self.min_foci_distance,
            image_size=self.image_size,
            rng=self._local.rng
        )

        positive_mask = self.generate_positive_mask(foci_positions)
        return positive_mask, foci_positions

    def generate_batch(
        self,
        batch_size: int,
        num_foci: Optional[int] = None
    ) -> Tuple[np.ndarray, List[List[Tuple[float, float]]]]:
        """
        Generate a batch of training data (supports multi-threading).

        Args:
            batch_size: Batch size
            num_foci: Fixed number of foci. If None, randomly generates (1-3).

        Returns:
            (positive_masks, foci_positions_list)
            - positive_masks: Positive excitation region masks (batch_size, H, W)
            - foci_positions_list: List of focus positions for each sample
        """
        # Determine the number of worker threads
        if self.num_workers is None:
            num_workers = min(batch_size, os.cpu_count() or 4)
        else:
            num_workers = min(batch_size, self.num_workers)

        positive_masks = []
        foci_positions_list = []

        if num_workers > 1:
            # Parallel generation with thread pool
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = [executor.submit(self._generate_sample_worker, num_foci) for _ in range(batch_size)]
                for future in futures:
                    positive_mask, foci_positions = future.result()
                    positive_masks.append(positive_mask)
                    foci_positions_list.append(foci_positions)
        else:
            # Single-threaded generation
            for _ in range(batch_size):
                positive_mask, foci_positions = self.generate_sample(num_foci=num_foci)
                positive_masks.append(positive_mask)
                foci_positions_list.append(foci_positions)

        positive_masks = np.array(positive_masks)

        return positive_masks, foci_positions_list
