"""Compact Point Transformer classifier with local vector attention."""

import torch
from torch import Tensor, nn

from modelnet import CENTERS_2, NUM_CLASSES


def group_points(features: Tensor, indices: Tensor) -> Tensor:
    batch_size, point_count, channels = features.shape
    offsets = torch.arange(batch_size, device=features.device) * point_count
    offsets = offsets.reshape((batch_size,) + (1,) * (indices.ndim - 1))
    flat_indices = (indices + offsets).flatten()
    selected = features.reshape(-1, channels).index_select(0, flat_indices)
    return selected.reshape(*indices.shape, channels)


class PointTransformerBlock(nn.Module):
    def __init__(self, width: int, bottleneck: int):
        super().__init__()
        self.reduce = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, bottleneck), nn.ReLU())
        self.query = nn.Linear(bottleneck, bottleneck)
        self.key_value = nn.Linear(bottleneck, 2 * bottleneck)
        self.position = nn.Sequential(
            nn.Linear(3, bottleneck), nn.ReLU(), nn.Linear(bottleneck, bottleneck)
        )
        self.attention = nn.Sequential(
            nn.Linear(bottleneck, bottleneck), nn.ReLU(), nn.Linear(bottleneck, bottleneck)
        )
        self.expand = nn.Linear(bottleneck, width)

    def forward(self, xyz: Tensor, features: Tensor, neighbors: Tensor) -> Tensor:
        projected = self.reduce(features)
        query = self.query(projected).unsqueeze(2)
        keys, values = group_points(self.key_value(projected), neighbors).chunk(2, dim=-1)
        position = self.position(xyz.unsqueeze(2) - group_points(xyz, neighbors))
        weights = self.attention(query - keys + position).softmax(dim=2)
        aggregated = (weights * (values + position)).sum(dim=2)
        return features + self.expand(aggregated)


class PointTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(6, 24), nn.ReLU(), nn.Linear(24, 48), nn.ReLU())
        self.transformer_1 = PointTransformerBlock(48, 24)
        self.transition = nn.Sequential(nn.Linear(48, 96), nn.ReLU())
        self.transformer_2 = PointTransformerBlock(96, 32)
        self.classifier = nn.Sequential(
            nn.Linear(192, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(
        self, xyz: Tensor, centers: Tensor, input_neighbors: Tensor,
        neighbors_1: Tensor, neighbors_2: Tensor,
    ) -> Tensor:
        xyz_1 = group_points(xyz, centers)
        xyz_2 = xyz_1[:, :CENTERS_2]
        grouped_xyz = group_points(xyz, input_neighbors)
        stem_input = torch.cat((grouped_xyz, grouped_xyz - xyz_1.unsqueeze(2)), dim=-1)
        features = self.stem(stem_input).amax(dim=2)
        features = self.transformer_1(xyz_1, features, neighbors_1)
        features = group_points(self.transition(features), neighbors_1[:, :CENTERS_2]).amax(dim=2)
        features = self.transformer_2(xyz_2, features, neighbors_2)
        pooled = torch.cat((features.mean(dim=1), features.amax(dim=1)), dim=-1)
        return self.classifier(pooled)
