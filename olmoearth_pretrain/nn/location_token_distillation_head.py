"""Distillation of the AttentionPooler's location-token grid into its detached student."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from olmoearth_pretrain.config import Config


@dataclass
class LocationTokenDistillationHeadConfig(Config):
    """Configuration for :class:`LocationTokenDistillationHead`.

    Attaching this to ``LatentMIMConfig`` turns distillation on for the encoder's
    detached student (``attention_pooler_config.student_dims``); without it the student
    is trained by supervision alone, if at all.

    Args:
        back_projection_hidden: Hidden width of the per-prefix back-projection heads.
            None keeps a single ``Linear(d, pooler_dim)``; an int makes each head a
            2-layer MLP ``Linear(d, H) -> LayerNorm -> ReLU -> Linear(H, pooler_dim)``.
        gram_max_tokens: Max location tokens entering the Gram terms per microbatch
            (one random subsample shared across prefixes; bounds the O(n^2) matrices).
        teacher_dims: If set, the distillation target is the first ``teacher_dims``
            dims of the teacher location tokens (e.g. the core the student reads,
            ``AttentionPoolerConfig.student_input_dims``) and the back-projections map
            to that width. None (default): every dim, as before. Changes the
            back-projections' shapes, so a job that rebuilds and loads the whole model
            (evals) needs the same setting.
    """

    back_projection_hidden: int | None = None
    gram_max_tokens: int = 2048
    teacher_dims: int | None = None

    def validate(self) -> None:
        """Validate the configuration."""
        if self.back_projection_hidden is not None and self.back_projection_hidden <= 0:
            raise ValueError(
                "back_projection_hidden must be positive, got "
                f"{self.back_projection_hidden}"
            )
        if self.gram_max_tokens <= 0:
            raise ValueError(
                f"gram_max_tokens must be positive, got {self.gram_max_tokens}"
            )
        if self.teacher_dims is not None and self.teacher_dims <= 0:
            raise ValueError(f"teacher_dims must be positive, got {self.teacher_dims}")

    def build(
        self, pooler_dim: int, student_dims: list[int]
    ) -> "LocationTokenDistillationHead":
        """Build the head.

        Args:
            pooler_dim: Width of the teacher location-token grid (the AttentionPooler's
                ``pooler_dim``, resolved by LatentMIMConfig).
            student_dims: The student's Matryoshka prefix widths, descending.
        """
        self.validate()
        if self.teacher_dims is not None and self.teacher_dims > pooler_dim:
            raise ValueError(
                f"teacher_dims ({self.teacher_dims}) exceeds pooler_dim ({pooler_dim})"
            )
        return LocationTokenDistillationHead(
            pooler_dim=pooler_dim,
            student_dims=student_dims,
            back_projection_hidden=self.back_projection_hidden,
            gram_max_tokens=self.gram_max_tokens,
            teacher_dims=self.teacher_dims,
        )


class LocationTokenDistillationHead(nn.Module):
    """Per-prefix back-projections plus the loss that distils teacher into student.

    Each Matryoshka prefix width ``d`` of the student gets its own back-projection
    ``d -> pooler_dim`` (keyed by ``str(d)`` in ``back_projections``, since
    ``nn.ModuleDict`` keys must be strings). Calling the head returns the distillation
    loss and its per-prefix metrics, mirroring the supervision head: the module owns
    both the trainable parameters and the objective they serve. Training-only: never
    run in the model's forward and discarded at inference.
    """

    def __init__(
        self,
        pooler_dim: int,
        student_dims: list[int],
        back_projection_hidden: int | None = None,
        gram_max_tokens: int = 2048,
        teacher_dims: int | None = None,
    ) -> None:
        """Initialize the head.

        ``teacher_dims``: distil onto the teacher's first ``teacher_dims`` dims (None:
        all ``pooler_dim``).
        """
        super().__init__()
        self.student_dims = list(student_dims)
        self.gram_max_tokens = gram_max_tokens
        self.teacher_dims = teacher_dims
        target_dim = pooler_dim if teacher_dims is None else teacher_dims

        def head(prefix_dim: int) -> nn.Module:
            if back_projection_hidden is None:
                return nn.Linear(prefix_dim, target_dim)
            return nn.Sequential(
                nn.Linear(prefix_dim, back_projection_hidden),
                nn.LayerNorm(back_projection_hidden),
                nn.ReLU(),
                nn.Linear(back_projection_hidden, target_dim),
            )

        self.back_projections = nn.ModuleDict(
            {str(d): head(d) for d in self.student_dims}
        )

    def _draw_gram_index(self, num_tokens: int, device: torch.device) -> Tensor:
        """The Gram terms' random token subset.

        One method, so a compiled caller can leave the draw to eager code.
        """
        return torch.randperm(num_tokens, device=device)[: self.gram_max_tokens]

    def forward(
        self, location_tokens: Tensor, student_location_tokens: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Distill the (detached) teacher location-token grid into the low-dim student.

        For every prefix ``d`` the first ``d`` dims of the student are distilled onto
        the full teacher through their own back-projection (``1 - cos``) and their own
        relational Gram term (MSE between the prefix's and the teacher's token-token
        cosine-similarity matrices), so every listed prefix is trained to be
        self-sufficient. All terms are summed unweighted.

        Args:
            location_tokens: Teacher location-token grid ``[B, N, D]``; detached here, so the loss
                never reaches the encoder.
            student_location_tokens: Student grid ``[B, N, max_d]`` (its input was already
                detached inside the encoder, so gradients flow into the projection and
                these heads only).

        Returns:
            loss: Sum of the cosine and Gram terms across prefixes.
            metrics: Detached per-term, per-prefix values for logging.
        """
        teacher = location_tokens.detach()
        if self.teacher_dims is not None:
            teacher = teacher[..., : self.teacher_dims]
        teacher = teacher.float()
        student = student_location_tokens.float()
        metrics: dict[str, Tensor] = {}
        total = torch.zeros([], device=student.device, dtype=student.dtype)
        idx: Tensor | None = None
        flat_teacher = F.normalize(teacher.reshape(-1, teacher.shape[-1]), dim=-1)
        num_tokens = flat_teacher.shape[0]
        if num_tokens > self.gram_max_tokens:
            idx = self._draw_gram_index(num_tokens, flat_teacher.device)
            flat_teacher = flat_teacher[idx]
        teacher_gram = flat_teacher @ flat_teacher.T
        for dim_str, back_projection in self.back_projections.items():
            prefix = student[..., : int(dim_str)]
            back = back_projection(prefix)
            cosine = (1.0 - F.cosine_similarity(back, teacher, dim=-1)).mean()
            total = total + cosine
            metrics[f"student/distill_cosine_d{dim_str}"] = cosine.detach()
            flat_prefix = F.normalize(prefix.reshape(-1, prefix.shape[-1]), dim=-1)
            if idx is not None:
                flat_prefix = flat_prefix[idx]
            gram = F.mse_loss(flat_prefix @ flat_prefix.T, teacher_gram)
            total = total + gram
            metrics[f"student/distill_gram_d{dim_str}"] = gram.detach()
        return total, metrics
