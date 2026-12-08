
from __future__ import annotations
import torch
from torch import Tensor
from torch.nn import Module, CosineSimilarity
import torch.nn.functional as F


class AASRLoss(Module):

    def __init__(
        self, topk = 4
    ) -> None:
        super().__init__()
        self.topk = topk

    def forward(self, features: Tensor, masks: Tensor) -> Tensor:

        features = F.normalize(features, p=2, dim=-1)

        is_abnormal = masks.bool()  # (B, L)
        is_normal = ~is_abnormal  # (B, L)

        sim_ = torch.bmm(features, features.transpose(1, 2))

        normal_col_mask = is_normal.unsqueeze(1)
        sim_to_normal = sim_.masked_fill(~normal_col_mask, float("-inf"))

        k = min(self.topk, sim_.size(-1))

        topk_vals = torch.topk(sim_to_normal, k=k, dim=-1, largest=True).values
        valid_topk = torch.isfinite(topk_vals)

        topk_sum = topk_vals.masked_fill(~valid_topk, 0.0).sum(dim=-1)
        topk_count = valid_topk.sum(dim=-1).clamp_min(1)

        topk_mean = topk_sum / topk_count

        valid_anchor = is_abnormal & (valid_topk.sum(dim=-1) > 0)
        abnormal_topk_scores = topk_mean[valid_anchor]

        if abnormal_topk_scores.numel() > 0:
            loss = F.relu(abnormal_topk_scores).mean()
        else:
            loss = sim_.new_tensor(0.0)
        return loss


class DistillationLoss(Module):

    def __init__(
        self,
    ) -> None:
        super().__init__()
        self.cos_loss = CosineSimilarity(dim=1)

    def shape_resize(self, tensor: Tensor):

        if len(tensor.shape) == 2:
            return tensor
        else:
            B, L, C = tensor.shape
            return tensor.reshape((B*L, C))

    def forward(self, teacher_features: Tensor, student_features: Tensor) -> Tensor:
        """Computes the Cosine loss between the student and teacher features.

        Args:
            teacher_features: Tensor containing teacher representations from the current batch.
                The expected shape is (batch_size, n_features, feature_dim).
                n_features is the number of tokens per sequence in the teacher model.
            student_features: Tensor containing student representations from the current batch.
                The expected shape is (batch_size, n_features, feature_dim).

        Returns:
            Cosine loss as a scalar tensor.
        """
        # Compute the loss.
        loss: Tensor = 1 - self.cos_loss(self.shape_resize(teacher_features), self.shape_resize(student_features))
        return loss.mean()
