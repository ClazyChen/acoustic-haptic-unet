"""
Acoustic field builder module (PyTorch version).
Computes the actual acoustic field intensity distribution from a phase matrix,
supporting automatic differentiation.
"""

import numpy as np
import torch
from typing import Optional
from .weight_matrix import calculate_weight_matrix


class FieldBuilderTorch:
    """Acoustic field builder (PyTorch version): computes the actual acoustic field
    intensity distribution from a phase matrix, supporting automatic differentiation."""

    def __init__(
        self,
        f: float,
        array_width: int,
        array_height: int,
        d: float,
        z: float,
        image_resolution: int,
        image_size: float,
        c: float = 343000.0,
        device: Optional[str] = None
    ):
        """
        Initialize the acoustic field builder (PyTorch version).

        Args:
            f: Frequency (Hz)
            array_width: Transducer array width (number of elements)
            array_height: Transducer array height (number of elements)
            d: Element pitch (mm)
            z: Distance from the array to the field plane (mm)
            image_resolution: Image pixel resolution
            image_size: Image physical size (mm)
            c: Speed of sound (mm/s)
            device: PyTorch device ('cpu', 'cuda', etc.). If None, auto-select.
        """
        self.f = f
        self.array_width = array_width
        self.array_height = array_height
        self.d = d
        self.z = z
        self.image_resolution = image_resolution
        self.image_size = image_size
        self.c = c

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Pre-compute weight matrix (lazy evaluation)
        self._weight_matrix = None
        self._weight_matrix_computed = False

    def _compute_weight_matrix(self):
        """Pre-compute the weight matrix (lazy evaluation, only computed when needed)."""
        if not self._weight_matrix_computed:
            # Create coordinates for all field pixels
            x = np.linspace(-self.image_size/2, self.image_size/2, self.image_resolution)
            y = np.linspace(-self.image_size/2, self.image_size/2, self.image_resolution)
            X, Y = np.meshgrid(x, y)
            points = np.stack([
                X.flatten(),
                Y.flatten(),
                np.full(self.image_resolution * self.image_resolution, self.z)
            ], axis=1)

            # Compute weight matrix with NumPy (constant, no gradient involved)
            weight_matrix_np = calculate_weight_matrix(
                f=self.f,
                width=self.array_width,
                height=self.array_height,
                d=self.d,
                points=points,
                c=self.c
            )

            # Convert to PyTorch tensor and move to the target device
            self._weight_matrix = torch.from_numpy(weight_matrix_np).to(
                dtype=torch.complex64,
                device=self.device
            )
            self._weight_matrix_computed = True

    def build_field_batch(self, phase: torch.Tensor, amplitude: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Batch-compute the acoustic field intensity distribution (supports autodiff, performance-optimized).

        Args:
            phase: Phase matrix (radians), shape (batch_size, array_width, array_height)
                   or (batch_size, 1, array_width, array_height). Can be a torch.Tensor;
                   set requires_grad=True to enable gradient computation.
            amplitude: Amplitude matrix (optional), shape (batch_size, array_width, array_height)
                       or (batch_size, 1, array_width, array_height), range [0, 1].
                       If None, defaults to all-ones (backward compatible).

        Returns:
            intensity: Acoustic field intensity matrix, shape (batch_size, image_resolution, image_resolution)
                       on the device where FieldBuilderTorch was initialized.
        """
        # Ensure phase is on the correct device
        phase = phase.to(self.device)

        # Handle input dimensions
        if phase.dim() == 4:
            # (batch_size, 1, array_width, array_height) -> (batch_size, array_width, array_height)
            phase = phase.squeeze(1)
        elif phase.dim() == 2:
            # (array_width, array_height) -> (1, array_width, array_height)
            phase = phase.unsqueeze(0)

        # Validate phase matrix shape
        if phase.dim() != 3 or phase.shape[1:] != (self.array_width, self.array_height):
            raise ValueError(
                f"Phase matrix shape mismatch: expected (batch_size, {self.array_width}, {self.array_height}), "
                f"got {phase.shape}"
            )

        batch_size = phase.shape[0]

        # Handle amplitude matrix (default to all-ones if not provided)
        if amplitude is None:
            amplitude = torch.ones_like(phase)
        else:
            amplitude = amplitude.to(self.device)

            # Handle amplitude matrix dimensions
            if amplitude.dim() == 4:
                amplitude = amplitude.squeeze(1)
            elif amplitude.dim() == 2:
                amplitude = amplitude.unsqueeze(0)

            # Validate amplitude matrix shape
            if amplitude.dim() != 3 or amplitude.shape != phase.shape:
                raise ValueError(
                    f"Amplitude matrix shape mismatch: expected {phase.shape}, got {amplitude.shape}"
                )

        # Compute weight matrix (if needed)
        self._compute_weight_matrix()

        # Compute signal for each transducer element (batch processing)
        # exp(1j * phase) = cos(phase) + 1j * sin(phase)
        # Ensure float32 to avoid ComplexHalf warnings (phase may be float16 during mixed-precision training)
        phase_f32 = phase.to(torch.float32)
        signal_real = torch.cos(phase_f32) * amplitude  # (batch_size, array_width, array_height)
        signal_imag = torch.sin(phase_f32) * amplitude  # (batch_size, array_width, array_height)
        signal = torch.complex(signal_real, signal_imag)  # (batch_size, array_width, array_height)

        # Expand dimensions for batch processing
        # weight_matrix: (num_pixels, array_width, array_height)
        # signal: (batch_size, array_width, array_height)
        # Need to expand to: (batch_size, num_pixels, array_width, array_height)
        weight_matrix_expanded = self._weight_matrix.unsqueeze(0)  # (1, num_pixels, array_width, array_height)
        signal_expanded = signal.unsqueeze(1)  # (batch_size, 1, array_width, array_height)

        # Batch-compute total signal at each pixel
        # (batch_size, num_pixels, array_width, array_height)
        total_signal = torch.sum(weight_matrix_expanded * signal_expanded, dim=(2, 3))  # (batch_size, num_pixels)

        # Compute intensity (absolute value)
        intensity = torch.abs(total_signal)  # (batch_size, num_pixels)

        # Reshape to image dimensions
        intensity = intensity.reshape(batch_size, self.image_resolution, self.image_resolution)

        return intensity
