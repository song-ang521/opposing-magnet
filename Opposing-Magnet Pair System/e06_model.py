"""Capacity-matched pose network and C2-aware loss for E06."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rotation_6d_to_matrix(rotation_6d: torch.Tensor) -> torch.Tensor:
    """Convert Zhou-style continuous 6D columns to a proper rotation matrix."""
    if rotation_6d.shape[-1] != 6:
        raise ValueError("rotation_6d最后一维必须为6")
    first = rotation_6d[..., 0:3]
    second = rotation_6d[..., 3:6]
    epsilon = 1e-8
    first_norm = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
    fallback_first = torch.zeros_like(first)
    fallback_first[..., 0] = 1.0
    b1 = torch.where(
        first_norm > epsilon,
        first / first_norm.clamp_min(epsilon),
        fallback_first,
    )
    second_orthogonal = second - (b1 * second).sum(dim=-1, keepdim=True) * b1
    second_norm = torch.linalg.vector_norm(second_orthogonal, dim=-1, keepdim=True)
    least_aligned_axis = torch.argmin(torch.abs(b1), dim=-1)
    fallback_axis = F.one_hot(least_aligned_axis, num_classes=3).to(b1.dtype)
    fallback_second = fallback_axis - (
        fallback_axis * b1
    ).sum(dim=-1, keepdim=True) * b1
    fallback_second = F.normalize(fallback_second, dim=-1, eps=epsilon)
    b2 = torch.where(
        second_norm > epsilon,
        second_orthogonal / second_norm.clamp_min(epsilon),
        fallback_second,
    )
    b3 = F.normalize(torch.cross(b1, b2, dim=-1), dim=-1, eps=epsilon)
    # Recompute b2 from the normalized cross product to reduce float32 drift.
    b2 = F.normalize(torch.cross(b3, b1, dim=-1), dim=-1, eps=epsilon)
    return torch.stack((b1, b2, b3), dim=-1)


class E06PoseNet(nn.Module):
    """The exact same parameters are used for seq_len=1 and seq_len=5."""

    def __init__(self) -> None:
        super().__init__()
        self.frame_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.frame_projection = nn.Sequential(nn.Linear(64, 128), nn.ReLU())
        self.temporal_core = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.position_head = nn.Linear(128, 3)
        self.rotation_head = nn.Linear(128, 6)

    def forward(self, field: torch.Tensor) -> dict[str, torch.Tensor]:
        if field.ndim != 5 or field.shape[2:] != (3, 5, 5):
            raise ValueError(
                f"输入必须为[B,T,3,5,5]，实际shape={tuple(field.shape)}"
            )
        batch, sequence, channels, height, width = field.shape
        flat = field.reshape(batch * sequence, channels, height, width)
        encoded = self.frame_encoder(flat).reshape(batch * sequence, 64)
        encoded = self.frame_projection(encoded).reshape(batch, sequence, 128)
        temporal, _ = self.temporal_core(encoded)
        last = temporal[:, -1]
        position_norm = self.position_head(last)
        rotation_6d = self.rotation_head(last)
        rotation_matrix = rotation_6d_to_matrix(rotation_6d)
        return {
            "position_norm": position_norm,
            "rotation_6d": rotation_6d,
            "rotation_matrix": rotation_matrix,
        }


class E06C2Loss(nn.Module):
    def __init__(self, position_beta: float = 0.05) -> None:
        super().__init__()
        self.position_beta = float(position_beta)

    def forward(
        self,
        prediction: dict[str, torch.Tensor],
        position_norm: torch.Tensor,
        rotation_matrix: torch.Tensor,
        rotation_matrix_c2: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        position_each = F.smooth_l1_loss(
            prediction["position_norm"],
            position_norm,
            beta=self.position_beta,
            reduction="none",
        ).mean(dim=-1)
        predicted_rotation = prediction["rotation_matrix"]
        direct = torch.square(predicted_rotation - rotation_matrix).sum(dim=(-2, -1))
        c2 = torch.square(predicted_rotation - rotation_matrix_c2).sum(dim=(-2, -1))
        orientation_each = torch.minimum(direct, c2) / 8.0
        position_loss = position_each.mean()
        orientation_loss = orientation_each.mean()
        return {
            "total": position_loss + orientation_loss,
            "position": position_loss,
            "orientation_c2": orientation_loss,
        }


def parameter_signature(model: nn.Module) -> tuple[int, tuple[tuple[str, tuple[int, ...]], ...]]:
    signature = tuple((name, tuple(parameter.shape)) for name, parameter in model.named_parameters())
    count = sum(parameter.numel() for parameter in model.parameters())
    return count, signature


def so3_geodesic_rad(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    relative = first.transpose(-1, -2) @ second
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) / 2.0).clamp(
        -1.0, 1.0
    )
    return torch.acos(cosine)


def c2_geodesic_rad(
    prediction: torch.Tensor,
    rotation_matrix: torch.Tensor,
    rotation_matrix_c2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    direct = so3_geodesic_rad(prediction, rotation_matrix)
    c2 = so3_geodesic_rad(prediction, rotation_matrix_c2)
    branch = (c2 < direct).to(torch.int64)
    return torch.minimum(direct, c2), branch, torch.abs(direct - c2)
