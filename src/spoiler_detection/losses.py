from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftCrossEntropyLoss(nn.Module):
    """Binary cross-entropy accepting continuous soft targets q in [0, 1].

    Matches torch.nn.CrossEntropyLoss(weight=[1, pos_weight], label_smoothing=eps)
    exactly when targets are hard {0, 1}.
    """

    def __init__(self, label_smoothing: float = 0.0, pos_weight: float = 1.0) -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.pos_weight = float(pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        q1 = targets.float()
        if self.label_smoothing > 0.0:
            q1 = (1.0 - self.label_smoothing) * q1 + 0.5 * self.label_smoothing
        q0 = 1.0 - q1

        log_probs = F.log_softmax(logits, dim=-1)
        log_p0 = log_probs[:, 0]
        log_p1 = log_probs[:, 1]

        per_sample = -(q0 * log_p0 + self.pos_weight * q1 * log_p1)
        if self.pos_weight == 1.0:
            return per_sample.mean()
        denom = (q0 + self.pos_weight * q1).sum().clamp_min(1e-8)
        return per_sample.sum() / denom


class SoftFocalLoss(nn.Module):
    """Binary Focal Loss supporting continuous soft targets q in [0, 1]."""

    def __init__(self, alpha_pos: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha_pos = float(alpha_pos)
        self.alpha_neg = 1.0 - self.alpha_pos
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        q1 = targets.float()
        q0 = 1.0 - q1

        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        p0, p1 = probs[:, 0], probs[:, 1]
        log_p0, log_p1 = log_probs[:, 0], log_probs[:, 1]

        loss_pos = self.alpha_pos * q1 * torch.pow(1.0 - p1, self.gamma) * (-log_p1)
        loss_neg = self.alpha_neg * q0 * torch.pow(1.0 - p0, self.gamma) * (-log_p0)
        return (loss_pos + loss_neg).mean()
