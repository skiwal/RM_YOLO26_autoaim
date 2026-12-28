"""Frozen Pose26 predictor with classification and four points only."""
import torch
from torch import nn
from ultralytics.utils.tal import make_anchors


class CornerHead(nn.Module):
    def __init__(self, head):
        super().__init__()
        if head.nc != 36 or tuple(head.kpt_shape) != (4, 2) or head.end2end:
            raise ValueError("Expected a dense Pose26 head for 36 classes and four xy points")
        self.f, self.i = head.f, head.i
        self.cls, self.pose, self.xy = head.cv3, head.cv4, head.cv4_kpts
        self.register_buffer("stride", head.stride.clone())

    def forward(self, features):
        anchors, strides = make_anchors(features, self.stride, 0.5)
        # Export all score branches first to preserve the archived graph's node order.
        b = features[0].shape[0]
        scores = []
        for i, level in enumerate(features):
            scores.append(self.cls[i](level).reshape(b, 36, -1))
        logits = torch.cat(scores, dim=2)
        offsets = []
        for i, level in enumerate(features):
            points = self.xy[i](self.pose[i](level))
            offsets.append(points.reshape(b, 4, 2, -1))
        xy = (torch.cat(offsets, dim=3) + anchors.t()) * strides.t()
        return torch.cat([logits.sigmoid(), xy.reshape(b, 8, -1)], dim=1)
