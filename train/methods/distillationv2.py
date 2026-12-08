#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import GELU, LayerNorm, Linear, Sequential, init
from torch.nn.modules.module import _IncompatibleKeys
from torch.optim.optimizer import Optimizer
from dataclasses import dataclass
from typing import Iterable
from torch.nn import Module
import torch.distributed as dist
import numpy as np


from detect.ret import ret_sep
from models import get_model
from .method import Method, Batch, TrainingStepResult
from .distillationv2_loss import AASRLoss, DistillationLoss


logger = logging.getLogger('logger')


@dataclass
class TrainableModules:
    modules: Iterable[Module]
    modules_no_weight_decay: Iterable[Module] = ()

def get_teacher(
    teacher_name: str,
    num_input_channels: int,
    teacher_weights: str | Path | None = None,
) -> Module:

    teacher_model = get_model(
        model=teacher_name,
        num_input_channels=num_input_channels,
    )

    # If a path to the
    # teacher weights is provided, load them.
    if teacher_weights is not None:
        if not Path(teacher_weights).exists():
            raise FileNotFoundError(
                f"Teacher weights file {teacher_weights} does not exist."
            )

        device = next(teacher_model.parameters()).device
        state_dict = torch.load(teacher_weights, weights_only=True, map_location=device)
        teacher_model.load_state_dict(state_dict)
        logger.info(f"Loaded teacher weights from {teacher_weights}.")

    teacher_model.eval()

    # Freeze the teacher parameters.
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    return teacher_model


class DistillationV2Head(Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_layers: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        n_layers = max(n_layers, 1)

        if n_layers == 1:
            self.mlp: Module = Linear(in_dim, out_dim)
        else:
            layers: list[Module] = [Linear(in_dim, hidden_dim)]
            layers.append(LayerNorm(hidden_dim))
            layers.append(GELU())
            for _ in range(n_layers - 2):
                layers.append(Linear(hidden_dim, hidden_dim))
                layers.append(LayerNorm(hidden_dim))
                layers.append(GELU())
            layers.append(Linear(hidden_dim, out_dim))
            self.mlp = Sequential(*layers)

        self.apply(self._init_weights)

    def _init_weights(self, m: Module) -> None:
        if isinstance(m, Linear):
            init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                init.constant_(m.bias, 0)

    def forward(self, x: Tensor) -> Tensor:
        x = self.mlp(x)
        return x



class DistillationV2(Method):
    def __init__(
        self,
        method_args,
        optimizer_args,
        eval_args,
        student_model,
        global_batch_size: int,
        num_input_channels: int,
    ):
        super().__init__(
            optimizer_args=optimizer_args,
            global_batch_size=global_batch_size,
            num_input_channels=num_input_channels,
            warmup = method_args.warmup,
        )
        # Get the teacher model.

        self.method_args = method_args
        self.eval_args = eval_args

        self.teacher_model = get_teacher(
            teacher_name=method_args.teacher,
            num_input_channels=num_input_channels,
            teacher_weights=method_args.teacher_weights,
        )

        self.teacher_embedding_dim: int = (
            self.teacher_model.embed_dim  # type: ignore
        )
        self.student_model = student_model

        self.student_layer_idx_list = method_args.student_layer_idx_list
        self.teacher_layer_idx_list = method_args.teacher_layer_idx_list

        self.layer_weight_decay = method_args.layer_weight_decay
        self.layer_weights = method_args.layer_weights
        self.patch_cls_weights = method_args.patch_cls_weights

        if self.student_layer_idx_list is None:
            student_num_layer = len(self.student_model.blocks)
            self.student_layer_idx_list = [i for i in range(student_num_layer)]

        if self.teacher_layer_idx_list is None:
            student_num_layer = len(self.student_model.blocks)
            teacher_num_layer = len(self.teacher_model.blocks)
            self.teacher_layer_idx_list = [(teacher_num_layer//student_num_layer) * (student_idx + 1) - 1
                                            for student_idx in self.student_layer_idx_list]

        if self.layer_weights is None:
            student_num_layer = len(self.student_model.blocks)
            self.layer_weights = [self.layer_weight_decay ** (student_num_layer - 1 - i) for i in self.student_layer_idx_list]
            self.layer_weights = [layer_weight / sum(self.layer_weights) for layer_weight in self.layer_weights]

        assert len(self.student_layer_idx_list) == len(self.teacher_layer_idx_list) == len(self.layer_weights)

        logger.info(f'student_layer_idx_list: {self.student_layer_idx_list}')
        logger.info(f'teacher_layer_idx_list: {self.teacher_layer_idx_list}')
        logger.info(f'layer_weights: {self.layer_weights}')

        student_patch_projection_head_dict = dict()
        student_cls_projection_head_dict = dict()

        for idx in self.student_layer_idx_list:

            student_patch_projection_head_dict[f"{idx}"] = DistillationV2Head(
                in_dim=self.student_model.embed_dim,
                out_dim=self.teacher_embedding_dim,
                n_layers=method_args.n_dill_projection_layers,
                hidden_dim=getattr(method_args, 'projection_hidden_dim', self.student_model.embed_dim),
            )

            student_cls_projection_head_dict[f"{idx}"] = DistillationV2Head(
                in_dim=self.student_model.embed_dim,
                out_dim=self.teacher_embedding_dim,
                n_layers=method_args.n_dill_projection_layers,
                hidden_dim=getattr(method_args, 'projection_hidden_dim', self.student_model.embed_dim),
            )

        self.student_patch_projection_head_dict = torch.nn.ModuleDict(student_patch_projection_head_dict)
        self.student_cls_projection_head_dict = torch.nn.ModuleDict(student_cls_projection_head_dict)

        self.dill_criterion = DistillationLoss()

        self.use_aasr = True if method_args.aasr_dill_weights[0] != 0 else False

        if self.use_aasr:
            self.student_aasr_projection_head = DistillationV2Head(
                    in_dim=self.student_model.embed_dim * len(self.student_layer_idx_list),
                    out_dim=method_args.aasr_projection_dim,
                    n_layers=method_args.n_aasr_projection_layers,
                    hidden_dim=getattr(method_args, 'projection_hidden_dim', self.student_model.embed_dim * len(self.student_layer_idx_list)),
                )

            self.aasr_criterion = AASRLoss(topk= method_args.aasr_patch_topk)


    def training_step_impl(self, batch: Batch, batch_idx: int) -> TrainingStepResult:

        images, masks = batch["image"], batch["mask"]

        x_teacher_patches, x_teacher_cls, (teacher_features_h, teacher_features_w) = self._forward_teacher(
            images
        )

        x_student_patches, x_student_cls = self._forward_student(
            images,
            teacher_features_h=teacher_features_h,
            teacher_features_w=teacher_features_w,
        )

        x_student_patches_proj = [self.student_patch_projection_head_dict[f"{layer_idx}"](x) for layer_idx, x in zip(self.student_layer_idx_list, x_student_patches)]
        x_cls_proj = [self.student_cls_projection_head_dict[f"{layer_idx}"](x) for layer_idx, x in zip(self.student_layer_idx_list, x_student_cls)]

        dill_loss_patch = [self.layer_weights[idx] * self.dill_criterion(
            teacher_features=x_teacher,
            student_features=x_student,
        ) for idx, (x_teacher, x_student) in enumerate(zip(x_teacher_patches, x_student_patches_proj))]

        dill_loss_patch = torch.sum(torch.stack(dill_loss_patch))

        dill_loss_cls = [self.layer_weights[idx] * self.dill_criterion(
            teacher_features=x_teacher,
            student_features=x_student,
        ) for idx, (x_teacher, x_student) in enumerate(zip(x_teacher_cls, x_cls_proj))]

        dill_loss_cls = torch.sum(torch.stack(dill_loss_cls))

        dill_loss = dill_loss_patch * self.patch_cls_weights[0] + dill_loss_cls * self.patch_cls_weights[1]

        if not self.use_aasr:

            all_dill_loss_patch = self.all_gather(dill_loss_patch)
            all_dill_loss_patch = all_dill_loss_patch.mean().item()

            all_dill_loss_cls = self.all_gather(dill_loss_cls)
            all_dill_loss_cls = all_dill_loss_cls.mean().item()

            loss_dict = {
                'dill_loss_patch': all_dill_loss_patch,
                'dill_loss_cls': all_dill_loss_cls,
                "lr": self.trainer.optimizers[0].param_groups[0]['lr']
            }
            return TrainingStepResult(loss=dill_loss, log_dict=loss_dict)

        else:

            student_patches = torch.cat(x_student_patches, dim=2)
            x_aasr_proj = self.student_aasr_projection_head(student_patches)

            masks = self.patchify_mask(masks)
            x_aasr_proj, masks = self.filter_blank_masks(x_aasr_proj, masks)

            aasr_loss = self.aasr_criterion(features=x_aasr_proj, masks=masks)

            loss = aasr_loss * self.method_args.aasr_dill_weights[0] + dill_loss * self.method_args.aasr_dill_weights[1]

            aasr_image_count = torch.tensor(masks.shape[0], dtype=torch.float32, device=self.device)
            aasr_image_count = self.all_gather(aasr_image_count)
            aasr_image_count = aasr_image_count.sum()

            all_dill_loss = self.all_gather(dill_loss)
            all_dill_loss = all_dill_loss.mean().item()

            all_aasr_loss = self.all_gather(aasr_loss)
            all_aasr_loss = all_aasr_loss.mean().item()

            loss_dict = {
                'dill_loss': all_dill_loss,
                'aasr_loss': all_aasr_loss,
                'aasr_batch_size': aasr_image_count.item(),
                "lr": self.trainer.optimizers[0].param_groups[0]['lr']
            }

            return TrainingStepResult(loss=loss, log_dict=loss_dict)


    @torch.no_grad()
    def _forward_teacher(self, x: Tensor):
        """Forward the images through the teacher model and return them in the
        (B, H * W, n_teacher_blocks * D) format.
        """
        # List with n_teacher_blocks tensors with shape (B, D, H, W)
        x_list = list(
            self.teacher_model.get_intermediate_layers(  # type: ignore[operator]
                x, n=self.teacher_layer_idx_list, reshape=True,  return_class_token = True,
            )
        )

        x_patch = [layer_item[0] for layer_item in x_list]
        x_cls = [layer_item[1] for layer_item in x_list]

        teacher_features_h, teacher_features_w = x_patch[-1].shape[-2:]

        for i in range(len(x_patch)):
            x = x_patch[i]
            h, w = x.shape[-2:]
            if (h != teacher_features_h) or (w != teacher_features_w):
                x = F.interpolate(
                    x,
                    size=(teacher_features_h, teacher_features_w),
                    mode="bilinear",
                    align_corners=False,
                )
            x_patch[i] = x

        x_patch = [x.permute(0, 2, 3, 1).flatten(start_dim=1, end_dim=2) for x in x_patch]
        return x_patch, x_cls, (teacher_features_h, teacher_features_w)


    def _forward_student(
        self, distillation_images: Tensor, teacher_features_h: int, teacher_features_w: int
    ) -> tuple[tuple[Tensor], tuple[Tensor]]:
        """Forward the images through the student model and return them in the
        (B, H*W, D) format where D = teacher_embedding_dim.
        """
        student_model = self.student_model

        x_list = list(
            student_model.get_intermediate_layers(  # type: ignore[operator]
                distillation_images,
                n=self.student_layer_idx_list, reshape=True, return_class_token=True,
            )
        )

        x_patch = [layer_item[0] for layer_item in x_list]
        x_cls = [layer_item[1] for layer_item in x_list]

        for i in range(len(x_patch)):
            x = x_patch[i]
            h, w = x.shape[-2:]
            if (h != teacher_features_h) or (w != teacher_features_w):
                x = F.interpolate(
                    x,
                    size=(teacher_features_h, teacher_features_w),
                    mode="bilinear",
                    align_corners=False,
                )
            x_patch[i] = x

        x_patch = [x.permute(0, 2, 3, 1).flatten(start_dim=1, end_dim=2) for x in x_patch]
        return x_patch, x_cls


    def patchify_mask(self, mask, patch_size=16, area_threshold = 0.25):
        """
        Convert mask into patches.

        Args:
            imgs: shape of (N, 1, H, W).
        Returns:
            patches: (N, L).
        """
        threshold = int(patch_size ** 2 * area_threshold)
        n, num_chans, _, _ = mask.shape
        assert mask.shape[2] == mask.shape[3] and mask.shape[2] % patch_size == 0
        h = w = mask.shape[2] // patch_size
        patches = mask.reshape(shape=(n, num_chans, h, patch_size, w, patch_size))
        patches = torch.einsum('nchpwq->nhwpqc', patches)
        patches = patches.reshape(shape=(n, h * w, patch_size ** 2 * num_chans))
        mask = patches.sum(dim=-1)
        mask = (mask >= threshold).type(torch.float32)
        return mask


    def filter_blank_masks(self, features, masks):
        has_content = torch.logical_and((masks == 0).any(dim=1), (masks == 1).any(dim=1))
        return features[has_content], masks[has_content]


    def trainable_modules(self) -> TrainableModules:

        modules = [self.student_model, self.student_patch_projection_head_dict, self.student_cls_projection_head_dict]
        if self.use_aasr:
            modules.append(self.student_aasr_projection_head)

        return TrainableModules(
            modules = modules
        )

    def configure_gradient_clipping(
        self,
        optimizer: Optimizer,
        gradient_clip_val: int | float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        self.clip_gradients(
            optimizer=optimizer,
            gradient_clip_val=1.0,
            gradient_clip_algorithm="norm",
        )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Remove the teacher model from the checkpoint before saving."""
        # Iterate over the state dict and filter out the teacher model.
        checkpoint["state_dict"] = {
            k: v
            for k, v in checkpoint["state_dict"].items()
            if not k.startswith("teacher_model.")
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Ensure the teacher statedict is in the checkpoint before resuming."""
        # Add the teacher model to the checkpoint.
        checkpoint["state_dict"].update(
            {
                f"teacher_model.{k}": v
                for k, v in self.teacher_model.state_dict().items()
            }
        )

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> _IncompatibleKeys:
        """Ensure only teacher-related keys are missing from the statedict."""
        # Load with strict=False to capture missing/unexpected keys.
        incompatible_keys = cast(
            _IncompatibleKeys, super().load_state_dict(state_dict, strict=False)
        )

        # Filter out teacher-related keys from the list of missing keys.
        missing_keys = [
            k
            for k in incompatible_keys.missing_keys
            if not k.startswith("teacher_model.")
        ]

        # No key should be missing besides the ones related to the teacher model.
        if strict and (missing_keys or incompatible_keys.unexpected_keys):
            raise RuntimeError(
                f"Unexpected keys in state_dict: {incompatible_keys.unexpected_keys}\n"
                f"Missing keys in state_dict: {missing_keys}"
            )
        return incompatible_keys
    

    def on_train_epoch_end(self):

        if (self.eval_args is not None
                and
           (self.trainer.current_epoch + 1) % self.method_args.evaluation_per_epoch == 0):

            logger.info('Run evaluation')
            student_model = self.student_model
            student_model.eval()

            world_size = self.trainer.world_size
            rank = self.trainer.global_rank

            full_item_list = getattr(self.eval_args, 'full_item_list', None)
            if not full_item_list:
                full_item_list = ret_sep.get_default_item_list(self.eval_args.dataset_name)
            my_items = full_item_list[rank::world_size]

            local_metrics = {} if not my_items else ret_sep.eval_retrieve_sep(model = student_model,
                                                      image_size = self.eval_args.img_size,
                                                      dataset_name= self.eval_args.dataset_name,
                                                      data_path = self.eval_args.eval_data_root,
                                                      device = torch.device('cuda'),
                                                      batch_size=self.eval_args.eval_batch_size,
                                                      layer_idx_list=self.eval_args.student_layer_idx_list,
                                                      k_image=self.eval_args.k_image, num_workers=0,
                                                      item_list = my_items, evaluation_on_gpu=True)

            if self.trainer.world_size > 1:
                gather_objects = [None for _ in range(world_size)]
                dist.all_gather_object(gather_objects, local_metrics)
            else:
                gather_objects = [local_metrics]

            if self.trainer.is_global_zero:
                all_metrics = {}
                for d in gather_objects:
                    all_metrics.update(d)

                m_keys = ['I-AUROC', 'I-AP', 'I-F1', 'P-AUROC', 'P-AP', 'P-F1']
                mean_metrics = {k: np.mean([all_metrics[item][k] for item in full_item_list]) for k in m_keys}
                all_metrics['mean'] = mean_metrics

                for key, category in all_metrics.items():
                    logger.info(f"Epoch{self.current_epoch}-{key}: I-AUROC:{category['I-AUROC']*100.0:.2f}, "
                                f"I-AP:{category['I-AP']*100.0:.2f}, I-F1:{category['I-F1']*100.0:.2f}, "
                                f"P-AUROC:{category['P-AUROC']*100.0:.2f}, P-AP:{category['P-AP']*100.0:.2f}, "
                                f"P-F1:{category['P-F1']*100.0:.2f}")

            student_model.train()
            self.trainer.strategy.barrier()
