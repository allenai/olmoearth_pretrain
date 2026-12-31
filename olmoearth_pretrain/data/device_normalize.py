"""Normalize a training batch on its device, as the dataset's workers otherwise do.

``OlmoEarthDataset`` normalizes each modality in its data workers: ``(x - min) / (max -
min)`` per band in float64, cast to float32, with ``MISSING_VALUE`` entries kept as they
are. For large crops that is about a quarter of a worker's time to build a batch. With
the dataset's ``defer_normalization=True`` and the train module's
``normalize_on_device=True`` the same arithmetic runs on the GPU instead, after the
batch is copied there. The results are bit-identical: the dataset still casts each
modality to float32 (exact for the stored uint8, uint16, float32 and small int32
values), and the GPU does the same IEEE float64 subtraction and division, then the
same rounding to float32.
"""

from typing import Any

import numpy as np
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality, ModalitySpec
from olmoearth_pretrain.data.normalize import Normalizer, Strategy


class DeviceNormalizer:
    """Normalize the modalities of a sample or batch where its tensors are."""

    def __init__(self) -> None:
        """Use the dataset's two normalizers: computed stats, else predefined."""
        self._computed = Normalizer(Strategy.COMPUTED)
        self._predefined = Normalizer(Strategy.PREDEFINED)
        self._constants: dict[
            tuple[str, torch.device], tuple[torch.Tensor, torch.Tensor] | None
        ] = {}

    def _bounds(self, modality: ModalitySpec) -> tuple[np.ndarray, np.ndarray] | None:
        """As ``OlmoEarthDataset.normalize_image``: computed stats, else predefined."""
        if modality.skip_normalization:
            return None
        try:
            return self._computed.bounds(modality)
        except Exception:
            return self._predefined.bounds(modality)

    def _constants_for(
        self, name: str, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        key = (name, device)
        if key not in self._constants:
            bounds = self._bounds(Modality.get(name))
            if bounds is None:
                self._constants[key] = None
            else:
                lo, hi = bounds
                self._constants[key] = (
                    torch.as_tensor(lo, dtype=torch.float64, device=device),
                    torch.as_tensor(hi - lo, dtype=torch.float64, device=device),
                )
        return self._constants[key]

    def normalize(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Normalize one modality's tensor (bands last), keeping MISSING_VALUE."""
        constants = self._constants_for(name, x.device)
        if constants is None:
            return x
        lo, span = constants
        normalized = ((x.double() - lo) / span).to(x.dtype)
        return torch.where(x == MISSING_VALUE, x, normalized)

    def __call__(self, sample: Any) -> Any:
        """Return ``sample`` with its modalities normalized.

        ``sample`` is an OlmoEarthSample-like NamedTuple (a sample or a batch).
        """
        updates = {
            name: self.normalize(name, getattr(sample, name))
            for name in sample.modalities
            if isinstance(getattr(sample, name), torch.Tensor)
        }
        return sample._replace(**updates)
