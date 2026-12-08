#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal, Mapping
from typing import Any, Callable, Dict, Iterable, List, Tuple, TypedDict, Union
from typing_extensions import Annotated, NotRequired

from lightly.utils.scheduler import CosineWarmupScheduler
from pytorch_lightning import LightningModule
from pytorch_lightning.loggers import WandbLogger as LightningWandbLogger
from pytorch_lightning.utilities.types import OptimizerLRScheduler
from torch import Tensor
from torchvision.transforms import functional as torchvision_functional
from train.optim import get_optimizer


class Batch(TypedDict):
    filename: list[str]  # length==batch_size
    views: list[Tensor]  # One tensor per view, of shape (batch_size, 3, H, W) each.
    masks: NotRequired[
        list[Tensor]
    ]  # One tensor per view, of shape (batch_size, H, W) each.


@dataclass
class TrainingStepResult:
    loss: Tensor
    log_dict: Mapping[str, Any] | None = None


@dataclass
class BatchStartEndTime:
    batch_start_s: float | None = None
    batch_end_s: float | None = None


class Method(LightningModule):
    def __init__(
        self,
        optimizer_args,
        global_batch_size: int,
        num_input_channels: int,
        warmup: bool,
    ):
        super().__init__()
        self.optimizer_args = optimizer_args
        self.global_batch_size = global_batch_size
        self.warmup = warmup
        self.num_input_channels = num_input_channels
        self.batch_start_end_time = BatchStartEndTime()

    def trainable_modules(self):
        """Return the modules that should be optimized."""
        raise NotImplementedError()


    def configure_optimizers(self) -> OptimizerLRScheduler:
        # Scale the learning rate based on the global batch size.
        lr_scale: float = self.global_batch_size / self.method_args.reference_batch_size  # type: ignore
        if self.method_args.lr_scale_method == "sqrt":  # type: ignore
            lr_scale = math.sqrt(lr_scale)

        optim = get_optimizer(
            optim_args=self.optimizer_args,
            trainable_modules=self.trainable_modules(),
            lr_scale=lr_scale,
        )
        if not self.warmup:
            return [optim]

        if self.trainer.max_epochs is None:
            raise RuntimeError("Max epochs is not set.")

        max_epochs = max(1, self.trainer.max_epochs)

        # Warmup for 10 epochs or 10% of the total number of epochs if max_epochs < 100
        warmup_epochs = min(10, max_epochs / 10)
        warmup_steps = min(
            int(self.trainer.estimated_stepping_batches),
            int(self.trainer.estimated_stepping_batches / max_epochs * warmup_epochs),
        )
        scheduler = {
            "scheduler": CosineWarmupScheduler(
                optimizer=optim,
                warmup_epochs=warmup_steps,
                max_epochs=int(self.trainer.estimated_stepping_batches),
            ),
            "interval": "step",
        }
        return [optim], [scheduler]  # type: ignore[return-value]


    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        training_step_log = self.training_step_impl(batch, batch_idx)
        loss = training_step_log.loss
        self.log(
            "train_loss", loss, prog_bar=True, sync_dist=True
        )
        if training_step_log.log_dict is not None:
            self.log_dict(
                training_step_log.log_dict,
                prog_bar=True,
                sync_dist=True,
            )
        return loss

    def training_step_impl(self, batch: Batch, batch_idx: int) -> TrainingStepResult:
        """Execute a training step without logging.

        Overwrite this method to change the training step implementation.
        """
        raise NotImplementedError()


    def on_train_batch_start(self, batch: Batch, batch_idx: int) -> None:
        self._log_time_batch_start()


    def on_train_batch_end(
        self,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Batch,
        batch_idx: int,
    ) -> None:
        self._log_time_batch_end()

    def _log_time_batch_start(self) -> None:
        self.batch_start_end_time.batch_start_s = time.perf_counter()
        if self.batch_start_end_time.batch_end_s is not None:
            assert (
                self.batch_start_end_time.batch_start_s
                > self.batch_start_end_time.batch_end_s
            )
            self.log(
                "profiling/data_time",
                self.batch_start_end_time.batch_start_s
                - self.batch_start_end_time.batch_end_s,
            )

    def _log_time_batch_end(self) -> None:
        self.batch_start_end_time.batch_end_s = time.perf_counter()
        if self.batch_start_end_time.batch_start_s is not None:
            assert (
                self.batch_start_end_time.batch_end_s
                > self.batch_start_end_time.batch_start_s
            )
            self.log(
                "profiling/batch_time",
                self.batch_start_end_time.batch_end_s
                - self.batch_start_end_time.batch_start_s,
            )
