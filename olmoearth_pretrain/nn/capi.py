"""CAPI-style clustered latent targets (Darcet et al., arXiv 2502.08769).

The EMA teacher's patch tokens are assigned to ``num_prototypes`` learned prototypes
by an online clustering head; a Sinkhorn-Knopp balancing of the head's logits gives
soft assignments, which are (a) the cross-entropy target of the student's predictions
(the decoder output through a separate student head) and (b) the target of the
clustering head's own cross-entropy loss, which is the only thing that trains the
prototypes. No gradient reaches the teacher tokens, and the student loss never
reaches the prototypes.

Following the reference code (facebookresearch/capi ``model.py``): the clustering
head is a linear layer with bias on the L2-normalized teacher tokens (weights init
std 1, not normalized); the student head is a weight-normalized, bias-free linear
layer on the L2-normalized prediction; target temperature 0.06, prediction
temperature 0.12, 3 Sinkhorn iterations, 16384 prototypes.

The heads hold raw parameters (not ``nn.Linear``) and always run in float32, so the
train module's cast-once Linear path and autocast never touch them.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@torch.no_grad()
def sinkhorn_knopp(logits: Tensor, num_iters: int = 3) -> Tensor:
    """Balanced soft assignments of ``[N, K]`` token logits (already / temperature).

    Each iteration normalizes the columns (every prototype receives the same total
    mass over the N tokens), then the rows (every token's assignment sums to 1), as in
    CAPI; done in log space, in float32.
    """
    log_q = logits.float()
    for _ in range(num_iters):
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True)
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
    return log_q.exp()


class CAPIHead(nn.Module):
    """Online clustering head, student prediction head and the two CAPI losses."""

    def __init__(
        self,
        teacher_dim: int,
        student_dim: int,
        num_prototypes: int = 16384,
        target_temp: float = 0.06,
        pred_temp: float = 0.12,
        sk_iters: int = 3,
    ):
        """Initialize the heads.

        Args:
            teacher_dim: Width of the EMA teacher tokens.
            student_dim: Width of the student (decoder) predictions.
            num_prototypes: Number of prototypes (clusters).
            target_temp: Temperature of the Sinkhorn-Knopp input logits.
            pred_temp: Temperature of the predictions in both cross-entropies.
            sk_iters: Sinkhorn-Knopp iterations.
        """
        super().__init__()
        self.num_prototypes = num_prototypes
        self.target_temp = target_temp
        self.pred_temp = pred_temp
        self.sk_iters = sk_iters
        # Clustering (teacher) head.
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, teacher_dim))
        self.prototype_bias = nn.Parameter(torch.zeros(num_prototypes))
        # Student head: weight-normalized linear, no bias.
        self.student_weight_v = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(num_prototypes, student_dim), std=0.02)
        )
        self.student_weight_g = nn.Parameter(torch.ones(num_prototypes, 1))

    def teacher_logits(self, teacher_tokens: Tensor) -> Tensor:
        """Clustering-head logits ``[N, K]`` of (detached) teacher tokens ``[N, D]``."""
        x = F.normalize(teacher_tokens.detach().float(), dim=-1, eps=1e-7)
        return F.linear(x, self.prototypes.float(), self.prototype_bias.float())

    def student_logits(self, student_tokens: Tensor) -> Tensor:
        """Student-head logits ``[N, K]`` of predictions ``[N, D]``."""
        x = F.normalize(student_tokens.float(), dim=-1)
        weight = self.student_weight_g.float() * F.normalize(
            self.student_weight_v.float(), dim=-1
        )
        return F.linear(x, weight)

    def forward(
        self, teacher_tokens: Tensor, student_tokens: Tensor
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """CAPI losses of ``N`` tokens (one balanced Sinkhorn-Knopp over all of them).

        Args:
            teacher_tokens: ``[N, teacher_dim]`` EMA-teacher tokens (detached here).
            student_tokens: ``[N, student_dim]`` predictions of the same tokens.

        Returns:
            ``(student_loss_sum, clustering_loss_sum, stats)``: the two cross-entropies
            SUMMED over the N tokens (the caller averages over all its tokens), and
            detached per-call statistics (means over the N tokens).
        """
        with torch.autocast(teacher_tokens.device.type, enabled=False):
            logits_t = self.teacher_logits(teacher_tokens)
            targets = sinkhorn_knopp(
                logits_t.detach() / self.target_temp, self.sk_iters
            )
            clustering_loss = -(
                targets * F.log_softmax(logits_t / self.pred_temp, dim=-1)
            ).sum()
            logits_s = self.student_logits(student_tokens)
            student_loss = -(
                targets * F.log_softmax(logits_s / self.pred_temp, dim=-1)
            ).sum()
            with torch.no_grad():
                log_k = math.log(self.num_prototypes)
                n = targets.shape[0]
                # Prototype usage BEFORE balancing: entropy of the mean raw assignment
                # (1 = all prototypes used equally, 0 = one prototype takes everything).
                usage = F.softmax(logits_t / self.target_temp, dim=-1).mean(dim=0)
                usage_entropy = -(usage * (usage + 1e-12).log()).sum() / log_k
                # Per-token entropy of the balanced targets (1 = uniform targets, the
                # signature of collapsed teacher tokens).
                target_entropy = (
                    -(targets * (targets + 1e-12).log()).sum(dim=-1).mean() / log_k
                )
                hard = targets.argmax(dim=-1)
                stats = {
                    "proto_usage_entropy": usage_entropy,
                    "target_token_entropy": target_entropy,
                    "target_max_prob": targets.max(dim=-1).values.mean(),
                    "protos_hit_frac": hard.unique().numel()
                    / torch.tensor(float(min(n, self.num_prototypes))),
                    "student_top1": (logits_s.argmax(dim=-1) == hard).float().mean(),
                }
        return student_loss, clustering_loss, stats
