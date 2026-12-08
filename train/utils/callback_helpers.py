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
from typing import Any, TypeVar
import time
import torch
from dataclasses import dataclass
from torch.nn import Module
from pydantic import Field
import dataclasses
from torch import Tensor
from enum import Enum
import warnings

from pytorch_lightning import Callback
from pytorch_lightning.callbacks import (
    DeviceStatsMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import Logger
from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.callbacks import TQDMProgressBar
from pytorch_lightning.callbacks import ModelCheckpoint as _ModelCheckpoint
import lightning_utilities.core.rank_zero as rank_zero_module
from pydantic import BaseModel, ConfigDict

from datetime import timedelta, datetime, timezone
from typing import Any, Literal
from .distributed import is_global_rank_zero
from . import IMAGENET_NORMALIZE

rank_zero_only = rank_zero_module.rank_zero_only
logger = logging.getLogger('logger')


def export_model(
    model,
    out: Path,
    log_example: bool = True,
) -> None:
    if not is_global_rank_zero():
        return

    logger.info(f"Exporting model to '{out}'.")
    out.parent.mkdir(parents=True, exist_ok=True)

    state_dict = {
        'student_model': model.student_model.state_dict(),
        'student_patch_projection_head_dict': model.student_patch_projection_head_dict.state_dict(),
        'student_cls_projection_head_dict': model.student_cls_projection_head_dict.state_dict()
    }

    if getattr(model, 'student_aasr_projection_head', None):
        state_dict['student_aasr_projection_head'] = model.student_aasr_projection_head.state_dict()

    torch.save(state_dict, out)



def load_export_model(
        method,
        checkpoint,
) -> None:
    state_dict = torch.load(checkpoint)
    method.student_model.load_state_dict(state_dict['student_model'], strict=True)
    method.student_patch_projection_head_dict.load_state_dict(state_dict['student_patch_projection_head_dict'], strict=True)
    method.student_cls_projection_head_dict.load_state_dict(state_dict['student_cls_projection_head_dict'], strict=True)

    if 'student_aasr_projection_head' in state_dict and getattr(method, 'student_aasr_projection_head', None):
        method.student_aasr_projection_head.load_state_dict(state_dict['student_aasr_projection_head'], strict=True)


@dataclass(frozen=True)
class CheckpointLightlyTrainModels:
    model: Module

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
        }

    @staticmethod
    def from_dict(models: dict[str, Any]) -> CheckpointLightlyTrainModels:
        return CheckpointLightlyTrainModels(
            model=models["model"],
        )


class NormalizeArgs(BaseModel):
    # Strict is set to False because OmegaConf does not support parsing tuples from the
    # CLI. Setting strict to False allows Pydantic to convert lists to tuples.
    mean: tuple[float, ...] = Field(
        default=(
            IMAGENET_NORMALIZE["mean"][0],
            IMAGENET_NORMALIZE["mean"][1],
            IMAGENET_NORMALIZE["mean"][2],
        ),
        strict=False,
    )
    std: tuple[float, ...] = Field(
        default=(
            IMAGENET_NORMALIZE["std"][0],
            IMAGENET_NORMALIZE["std"][1],
            IMAGENET_NORMALIZE["std"][2],
        ),
        strict=False,
    )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "mean": list(self.mean),
            "std": list(self.std),
        }

    @classmethod
    def from_dict(cls, config: dict[str, list[float]]) -> NormalizeArgs:
        return cls(mean=tuple(config["mean"]), std=tuple(config["std"]))



@dataclass(frozen=True)
class CheckpointLightlyTrain:
    date: datetime
    models: CheckpointLightlyTrainModels
    normalize_args: NormalizeArgs
    license_info: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["date"] = d["date"].isoformat()
        d["models"] = self.models.to_dict()
        d["normalize_args"] = self.normalize_args
        d["license_info"] = self.license_info
        return d

    @staticmethod
    def from_dict(checkpoint_info: dict[str, Any]) -> CheckpointLightlyTrain:
        return CheckpointLightlyTrain(
            date=datetime.fromisoformat(checkpoint_info["date"]),
            models=CheckpointLightlyTrainModels.from_dict(checkpoint_info["models"]),
            normalize_args=NormalizeArgs.from_dict(checkpoint_info["normalize_args"]),
            license_info=checkpoint_info.get("license_info"),
        )

    @staticmethod
    def from_now(
        models: CheckpointLightlyTrainModels,
        normalize_args: NormalizeArgs,
        license_info: str | None = None,
    ) -> CheckpointLightlyTrain:

        return CheckpointLightlyTrain(
            date=datetime.now(timezone.utc).astimezone(),
            models=models,
            normalize_args=normalize_args,
            license_info=license_info,
        )

    @staticmethod
    def from_checkpoint_dict(checkpoint: dict[str, Any]) -> CheckpointLightlyTrain:
        return CheckpointLightlyTrain.from_dict(
            checkpoint["pretrain"]
        )



class DataWaitTQDMProgressBar(TQDMProgressBar):
    """
    Customizes the progress bar to include compute efficiency.
    """

    def __init__(self) -> None:
        super().__init__(refresh_rate=5)
        self.batch_start_time: float | None = None
        self.batch_end_time: float | None = None
        self.data_time: float | None = None
        self.batch_time: float | None = None

    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int
    ) -> None:
        self.batch_start_time = time.perf_counter()
        if self.batch_end_time is not None:
            self.data_time = self.batch_start_time - self.batch_end_time
        return super().on_train_batch_start(trainer, pl_module, batch, batch_idx)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.batch_end_time = time.perf_counter()
        if self.batch_start_time is not None:
            self.batch_time = self.batch_end_time - self.batch_start_time
        return super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    def get_metrics(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> dict[str, int | str | float | dict[str, float]]:
        metrics = super().get_metrics(trainer, pl_module)
        if self.batch_time is not None and self.data_time is not None:
            if self.batch_time + self.data_time > 0:
                data_wait = self.data_time / (self.batch_time + self.data_time)
                metrics["data_wait"] = f"{data_wait:.1%}"
        return metrics


class ModelExport(Callback):
    def __init__(
        self,
        method_instance,
        out_dir: Path,
        every_n_epochs: int = 1,
    ):
        self._method_instance = method_instance
        self._out_dir = out_dir
        self._every_n_epochs = every_n_epochs

    @rank_zero_only  # type: ignore[misc]

    def _safe_export_model(self, export_path: Path) -> None:
        """Export the model to the specified path, deleting any existing file."""
        if export_path.exists():
            export_path.unlink(missing_ok=True)

        export_model(
            model=self._method_instance,
            out=export_path,
            log_example=False,
        )

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if pl_module.current_epoch % self._every_n_epochs == 0:
            # Delete the previous export if it exists
            export_path = self._out_dir / f"exported_last_{pl_module.current_epoch}.pt"
            self._safe_export_model(export_path)



class ModelCheckpoint(_ModelCheckpoint):
    def __init__(
        self,
        models,
        normalize_args,
        dirpath: str,
        license_info: str = '',
        filename: None | str = None,
        monitor: None | str = None,
        verbose: bool = False,
        # Note: the type of save_last depends on the version of pytorch_lightning.
        # Only later versions also allow Literal["link"] as type.
        save_last: None | bool = None,
        save_top_k: int = 1,
        save_weights_only: bool = False,
        mode: Literal["min", "max"] = "min",
        auto_insert_metric_name: bool = True,
        every_n_train_steps: None | int = None,
        train_time_interval: None | timedelta = None,
        every_n_epochs: None | int = None,
        save_on_train_epoch_end: None | bool = None,
        enable_version_counter: bool = True,
    ):
        super().__init__(
            dirpath=dirpath,
            filename=filename,
            monitor=monitor,
            verbose=verbose,
            save_last=save_last,
            save_top_k=save_top_k,
            save_weights_only=save_weights_only,
            mode=mode,
            auto_insert_metric_name=auto_insert_metric_name,
            every_n_train_steps=every_n_train_steps,
            train_time_interval=train_time_interval,
            every_n_epochs=every_n_epochs,
            save_on_train_epoch_end=save_on_train_epoch_end,
            enable_version_counter=enable_version_counter,
        )
        self._models = models
        self._normalize_args = normalize_args
        self._license_info = license_info


    def on_save_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        super().on_save_checkpoint(trainer, pl_module, checkpoint)
        checkpoint["pretrain"] = CheckpointLightlyTrain.from_now(
            models=self._models,
            normalize_args=self._normalize_args,
            license_info=self._license_info,
        ).to_dict()


    def on_load_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        super().on_load_checkpoint(trainer, pl_module, checkpoint)

        try:
            _checkpoint = CheckpointLightlyTrain.from_checkpoint_dict(checkpoint)
        except KeyError as ex:
            logger.info(
                f"Could not restore lightly_train models from checkpoint: {ex}"
            )

        else:
            # Load the state dicts from the checkpoint in-place.
            self._models.model.load_state_dict(_checkpoint.models.model.state_dict())



def get_callbacks(
    callback_args,
    normalize_args,
    out,
    method_instance,
) -> list[Callback]:

    callbacks: list[Callback] = []
    callbacks.append(DataWaitTQDMProgressBar())

    if callback_args.model_export is not None:
        callbacks.append(
            ModelExport(
                method_instance = method_instance,
                out_dir= out / "exported_models",
                **callback_args.model_export,
            )
        )

    if callback_args.model_checkpoint is not None:

        callback_args.model_checkpoint.dirpath = str(out / callback_args.model_checkpoint.dirpath )

        callbacks.append(
            ModelCheckpoint(
                models=CheckpointLightlyTrainModels(
                    model=method_instance.student_model,
                ),
                normalize_args=normalize_args,
                **callback_args.model_checkpoint,
            )
        )

    return callbacks
