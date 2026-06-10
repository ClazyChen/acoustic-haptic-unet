"""
Improved mask-based loss function module.
Uses per-focus energy loss, focusing efficiency loss, and peak intensity constraints.
"""

import torch
import torch.nn as nn
from typing import Optional, List, Tuple, Dict
from data.field_builder_torch import FieldBuilderTorch


class MaskBasedLoss(nn.Module):
    """
    Improved energy-based loss function.

    Loss design:
    1. Per-focus energy loss: ensures each focus has sufficient energy.
       L_focus_coverage = max(expected_energy_ratio - actual_energy_ratio per focus)
    2. Focusing efficiency loss: maximizes the energy ratio in positive regions.
       L_efficiency = (1.0 - mean(positive_region_energy_ratio))
       (Energy is already obtained via field intensity squared at the physical level,
       so a linear form is sufficient.)
    3. Peak intensity constraint: ensures the peak intensity in positive regions
       stays within a reasonable range (lower bound 0.2, upper bound 0.2).
       L_peak = ReLU(target_min_peak - actual_peak) + ReLU(actual_peak - target_max_peak)

    Total loss: weighted sum
    L_total = focus_coverage_weight * L_focus_coverage +
              efficiency_weight * L_efficiency +
              peak_intensity_weight * L_peak
    """

    def __init__(
        self,
        f: float = 40000.0,
        array_width: int = 8,
        array_height: int = 8,
        d: float = 10.0,
        z: float = 50.0,
        image_resolution: int = 128,
        image_size: float = 128.0,
        c: float = 343000.0,
        device: Optional[str] = None,
        # Loss hyperparameters
        focus_coverage_weight: float = 2.0,  # Weight for per-focus coverage loss
        efficiency_weight: float = 1.0,  # Weight for focusing efficiency loss
        peak_intensity_weight: float = 20.0,  # Weight for peak intensity constraint
        focus_radius: float = 4.68,  # Focus radius (mm)
        min_peak_intensity: float = 0.2,  # Desired minimum peak intensity in positive regions (lower bound)
        max_peak_intensity: float = 0.2,  # Desired maximum peak intensity in positive regions (upper bound)
    ):
        """
        Initialize the improved mask-based loss function.

        Args:
            f: Frequency (Hz)
            array_width: Transducer array width (number of elements)
            array_height: Transducer array height (number of elements)
            d: Element pitch (mm)
            z: Distance from array to field plane (mm), default 50.0
            image_resolution: Image pixel resolution, default 128
            image_size: Image physical size (mm), default 128.0
            c: Speed of sound (mm/s)
            device: PyTorch device
            focus_coverage_weight: Weight for per-focus coverage loss, default 2.0
            efficiency_weight: Weight for focusing efficiency loss, default 1.0
            peak_intensity_weight: Weight for peak intensity constraint, default 20.0
            focus_radius: Focus radius (mm), default 4.68
            min_peak_intensity: Desired minimum peak intensity (lower bound), default 0.2
            max_peak_intensity: Desired maximum peak intensity (upper bound), default 0.2
        """
        super().__init__()

        # Create FieldBuilderTorch instance
        self.field_builder = FieldBuilderTorch(
            f=f,
            array_width=array_width,
            array_height=array_height,
            d=d,
            z=z,
            image_resolution=image_resolution,
            image_size=image_size,
            c=c,
            device=device
        )

        # Save parameters
        self.image_resolution = image_resolution
        self.image_size = image_size

        # Register hyperparameters as buffers (no gradients, but move with model.to(device))
        self.register_buffer('focus_coverage_weight', torch.tensor(focus_coverage_weight, dtype=torch.float32))
        self.register_buffer('efficiency_weight', torch.tensor(efficiency_weight, dtype=torch.float32))
        self.register_buffer('peak_intensity_weight', torch.tensor(peak_intensity_weight, dtype=torch.float32))
        self.register_buffer('focus_radius_buffer', torch.tensor(focus_radius, dtype=torch.float32))
        self.register_buffer('min_peak_intensity', torch.tensor(min_peak_intensity, dtype=torch.float32))
        self.register_buffer('max_peak_intensity', torch.tensor(max_peak_intensity, dtype=torch.float32))

        # Pre-compute coordinate grid (for mask generation)
        # Origin at image center
        x = torch.linspace(-self.image_size/2, self.image_size/2, self.image_resolution)
        y = torch.linspace(-self.image_size/2, self.image_size/2, self.image_resolution)
        Y, X = torch.meshgrid(y, x, indexing='ij')  # (H, W)
        self.register_buffer('X_grid', X)
        self.register_buffer('Y_grid', Y)

    def _create_focus_mask(
        self,
        focus_x: float,
        focus_y: float,
        device: torch.device
    ) -> torch.Tensor:
        """
        Create a mask for a single focus (1 within radius, 0 outside).

        Args:
            focus_x: Focus x-coordinate (absolute coordinates, mm)
            focus_y: Focus y-coordinate (absolute coordinates, mm)
            device: Device

        Returns:
            Focus mask, shape (H, W)
        """
        # Convert to coordinates relative to image center
        center_x = focus_x - self.image_size / 2
        center_y = focus_y - self.image_size / 2

        # Compute distance (X_grid and Y_grid are registered buffers and will be on the correct device)
        # Ensure on the correct device
        X = self.X_grid.to(device)
        Y = self.Y_grid.to(device)
        focus_radius = self.focus_radius_buffer.to(device)

        distance = torch.sqrt((X - center_x)**2 + (Y - center_y)**2)

        # 1 within radius, 0 outside
        mask = (distance <= focus_radius).float()

        return mask

    def _create_all_masks(
        self,
        foci_positions_list: List[List[Tuple[float, float]]],
        device: torch.device
    ) -> List[Dict[str, torch.Tensor]]:
        """Batch pre-compute all masks to avoid repeated creation.

        Args:
            foci_positions_list: List of focus positions for each sample
            device: Device

        Returns:
            List of masks, indexed by sample order in the batch
        """
        masks_list = []

        for foci in foci_positions_list:
            batch_masks: Dict[str, torch.Tensor] = {}

            if len(foci) == 0:
                batch_masks['focus_masks'] = []
                batch_masks['positive_mask'] = torch.zeros(
                    (self.image_resolution, self.image_resolution), device=device
                )
            else:
                focus_masks = []
                positive_mask = torch.zeros(
                    (self.image_resolution, self.image_resolution), device=device
                )

                for x, y in foci:
                    focus_mask = self._create_focus_mask(x, y, device)
                    focus_masks.append(focus_mask)
                    positive_mask = torch.maximum(positive_mask, focus_mask)

                batch_masks['focus_masks'] = focus_masks
                batch_masks['positive_mask'] = positive_mask

            masks_list.append(batch_masks)

        return masks_list

    def _compute_per_focus_loss(
        self,
        energy: torch.Tensor,  # (batch_size, H, W), energy (field intensity squared)
        masks_list: List[Dict[str, torch.Tensor]],
        foci_positions_list: List[List[Tuple[float, float]]],
        total_energy: torch.Tensor  # (batch_size,)
    ) -> torch.Tensor:
        """Compute per-focus energy loss (using pre-computed masks).

        Uses energy-ratio loss to constrain all foci, ensuring each focus has
        sufficient energy share. Single-focus samples are automatically skipped
        (equivalent to efficiency_loss, avoiding duplicate constraints).

        Args:
            energy: Acoustic field energy (intensity squared), shape (batch_size, H, W)
            masks_list: Pre-computed list of masks
            foci_positions_list: List of focus positions for each sample
            total_energy: Total energy, shape (batch_size,)

        Returns:
            Per-focus coverage loss, scalar (mean of energy-ratio losses across all foci)
        """
        device = energy.device
        focus_deficits = []

        for batch_idx, foci in enumerate(foci_positions_list):
            num_foci = len(foci)
            if num_foci <= 1:
                continue

            expected_ratio = 1.0 / num_foci
            focus_masks = masks_list[batch_idx]['focus_masks']

            deficits = []
            for focus_mask in focus_masks:
                focus_energy = torch.sum(energy[batch_idx] * focus_mask)
                ratio = focus_energy / (total_energy[batch_idx] + 1e-10)
                deficit = torch.relu(1.0 - ratio / (expected_ratio + 1e-10))
                deficits.append(deficit)

            if deficits:
                focus_deficits.append(torch.max(torch.stack(deficits)))

        if focus_deficits:
            return torch.stack(focus_deficits).mean()
        return torch.tensor(0.0, device=device)

    def _compute_efficiency_loss(
        self,
        energy: torch.Tensor,  # (batch_size, H, W), energy (field intensity squared)
        masks_list: List[Dict[str, torch.Tensor]],
        total_energy: torch.Tensor  # (batch_size,)
    ) -> torch.Tensor:
        """Compute focusing efficiency loss: maximize energy ratio in positive regions (using pre-computed masks).

        Args:
            energy: Acoustic field energy (intensity squared), shape (batch_size, H, W)
            masks_list: Pre-computed list of masks
            total_energy: Total energy, shape (batch_size,)

        Returns:
            efficiency_loss scalar
        """
        positive_energies = []

        for batch_idx, masks in enumerate(masks_list):
            positive_energy = torch.sum(energy[batch_idx] * masks['positive_mask'])
            positive_energies.append(positive_energy)

        positive_energies = torch.stack(positive_energies)  # (batch_size,)
        energy_ratio = positive_energies / (total_energy + 1e-10)
        return 1.0 - torch.mean(energy_ratio)

    def _compute_peak_intensity_loss(
        self,
        energy: torch.Tensor,  # (batch_size, H, W), energy (field intensity squared)
        masks_list: List[Dict[str, torch.Tensor]],
        foci_positions_list: List[List[Tuple[float, float]]]
    ) -> torch.Tensor:
        """Compute peak intensity constraint loss (corresponds to L_ran in the paper).

        Note: this uses peak energy, so min_peak_intensity and max_peak_intensity
        (which are field intensity targets) must be squared before comparison.
        Uses ReLU to penalize both below-lower-bound and above-upper-bound peaks.

        Args:
            energy: Acoustic field energy (intensity squared), shape (batch_size, H, W)
            masks_list: Pre-computed list of masks
            foci_positions_list: List of focus positions for each sample (used to compute per-focus peaks)

        Returns:
            Peak intensity constraint loss, scalar (includes penalties for both below-lower-bound and above-upper-bound)
        """
        device = energy.device
        all_peak_penalties = []

        # min_peak_intensity and max_peak_intensity are field intensity targets;
        # square them to get energy targets
        min_peak_energy = self.min_peak_intensity ** 2
        max_peak_energy = self.max_peak_intensity ** 2

        for batch_idx, foci in enumerate(foci_positions_list):
            if len(foci) == 0:
                continue

            focus_masks = masks_list[batch_idx]['focus_masks']
            focus_peaks = []
            for focus_mask in focus_masks:
                focus_peak = torch.max(energy[batch_idx] * focus_mask)
                focus_peaks.append(focus_peak)

            if not focus_peaks:
                continue

            focus_peaks_tensor = torch.stack(focus_peaks)  # (num_foci,)
            per_focus_penalty = (
                torch.relu(min_peak_energy - focus_peaks_tensor)
                + torch.relu(focus_peaks_tensor - max_peak_energy)
            )
            all_peak_penalties.append(torch.mean(per_focus_penalty))

        if all_peak_penalties:
            return torch.stack(all_peak_penalties).mean()
        return torch.tensor(0.0, device=device)

    def forward(
        self,
        phase: torch.Tensor,
        foci_positions_list: List[List[Tuple[float, float]]],
        amplitude: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute loss (optimized version: batch mask pre-computation).

        Input dimension handling is delegated to `FieldBuilderTorch.build_field_batch`,
        which supports 2D/3D/4D inputs.

        Args:
            phase: Phase matrix (radians), shape (batch_size, 1, array_width, array_height) or compatible format
            foci_positions_list: List of focus positions for each sample, shape List[List[Tuple[float, float]]]
                                 Each element is (x, y) coordinates (absolute coordinates, mm)
            amplitude: Amplitude matrix (optional), same shape as phase, range [0, 1]
                       If None, defaults to all-ones

        Returns:
            Total loss scalar (supports batch)
        """
        device = phase.device

        # Pre-compute all masks
        masks_list = self._create_all_masks(foci_positions_list, device)

        # Compute acoustic field intensity distribution (returns field intensity magnitude)
        intensity = self.field_builder.build_field_batch(phase, amplitude)  # (batch_size, H, W)

        # Physically, energy density is proportional to the square of field intensity
        energy = intensity ** 2  # (batch_size, H, W)
        total_energy = torch.sum(energy, dim=(1, 2))  # (batch_size,)

        # Compute loss components
        focus_coverage_loss = self._compute_per_focus_loss(
            energy, masks_list, foci_positions_list, total_energy
        )
        efficiency_loss = self._compute_efficiency_loss(
            energy, masks_list, total_energy
        )
        peak_intensity_loss = self._compute_peak_intensity_loss(
            energy, masks_list, foci_positions_list
        )

        # Total loss: weighted sum
        total_loss = (
            self.focus_coverage_weight * focus_coverage_loss +
            self.efficiency_weight * efficiency_loss +
            self.peak_intensity_weight * peak_intensity_loss
        )

        return total_loss
