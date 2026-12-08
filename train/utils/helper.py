
import contextlib
import hashlib
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from collections.abc import Iterable, Sequence, Set, Sized
from typing import Any, Generator, Literal, TypeVar
import torch
from torch.utils.data import Dataset
from .callback_helpers import load_export_model
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.loggers import Logger
from pytorch_lightning.accelerators.accelerator import Accelerator
from pytorch_lightning.accelerators.cpu import CPUAccelerator
from pytorch_lightning.accelerators.cuda import CUDAAccelerator
from pytorch_lightning.accelerators.mps import MPSAccelerator
from pytorch_lightning.strategies.strategy import Strategy
from pytorch_lightning.trainer.connectors.accelerator_connector import (  # type: ignore[attr-defined]
    _PRECISION_INPUT,
)
# from pretrain.utils.callback_helpers import Checkpoint

logger = logging.getLogger('logger')
_T = TypeVar("_T")



def remove_excessive_args(
    args: dict[str, Any], limit_keys: Set[str] | None = None, num_elems: int = 10
) -> dict[str, Any]:
    """Limit the number of elements in sequences of a dict to a certain number. This is
    strictly for logging purposes. Does not work with nested structures.

    Args:
        args: The dictionary to limit.
        limit_keys: The keys to limit. If None, all keys are limited.
        num_elems: Number of elements to keep in the sequence.

    Returns:
        The dictionary with sequences limited to a certain number of elements.
    """
    if limit_keys is None:
        limit_keys = set(args.keys())
    for key in limit_keys:
        if (
            isinstance(args[key], Sequence)
            and not isinstance(args[key], str)
            and len(args[key]) > num_elems
        ):
            val = args[key]
            num_extra_values = len(val) - (num_elems - 1)
            args[key] = type(val)(
                (
                    *val[: num_elems - 2],
                    f"... {num_extra_values} more values",
                    val[-1],
                )
            )
    return args


@contextlib.contextmanager
def float32_matmul_precision(
    float32_matmul_precision: Literal["highest", "high", "medium"],
) -> Generator[None, None, None]:
    """Context manager to temporarily set the float32 matmul precision."""
    current_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(float32_matmul_precision)
        yield
    finally:
        torch.set_float32_matmul_precision(current_precision)


def get_lightning_logging_interval(dataset_size: int, batch_size: int) -> int:
    """Calculates the logging interval for the given dataset and batch size.

    If the number of batches is smaller than the logging interval, Lightning
    raises a UserWarning. To avoid this, we take the minimum of 50 and the number
    of batches.
    """
    if dataset_size <= 0 or batch_size <= 0:
        raise ValueError(
            f"Dataset size ({dataset_size}) and batch size ({batch_size}) must be positive integers."
        )
    n_batches = max(1, dataset_size // batch_size)
    return min(50, n_batches)  # Lightning uses 50 as default logging interval.



def get_accelerator(
    accelerator: str | Accelerator,
) -> str | Accelerator:
    logger.info(f"Getting accelerator for '{accelerator}'.")
    if accelerator != "auto":
        # User specified an accelerator, return it.
        return accelerator

    # Default to CUDA if available.
    if CUDAAccelerator.is_available():
        logger.info("CUDA is available, defaulting to CUDA.")
        return CUDAAccelerator()
    elif MPSAccelerator.is_available():
        logger.info("MPS is available, defaulting to MPS.")
        return MPSAccelerator()
    else:
        logger.info("CUDA and MPS are not available, defaulting to CPU.")
        return CPUAccelerator()



def get_strategy(
    strategy: str | Strategy,
    accelerator: str | Accelerator,
    devices: list[int] | str | int,
) -> str | Strategy:
    if strategy != "auto":
        logger.info(f"Using provided strategy '{strategy}'.")
        return strategy

    accelerator_cls: type[CUDAAccelerator] | type[CPUAccelerator]
    if isinstance(accelerator, CUDAAccelerator) or accelerator == "gpu":
        accelerator_cls = CUDAAccelerator
    elif isinstance(accelerator, CPUAccelerator) or accelerator == "cpu":
        accelerator_cls = CPUAccelerator
    else:
        # For non CPU/CUDA accelerators we let PyTorch Lightning decide.
        logger.info(
            "Non CPU/CUDA accelerator, using default strategy by PyTorchLightning."
        )
        return strategy

    if devices == "auto":
        num_devices = accelerator_cls.auto_device_count()
    else:
        if isinstance(devices, list):
            # Workaround as CUDAAccelerator.parse_devices doesn't accept a list of ints.
            devices = ",".join(map(str, devices))

        parsed_devices = accelerator_cls.parse_devices(devices=devices)
        # None means that no devices were requested.
        if parsed_devices is None:
            return strategy
        num_devices = (
            len(parsed_devices) if isinstance(parsed_devices, list) else parsed_devices
        )
    logger.info(f"Detected {num_devices} devices.")

    if num_devices > 1:
        # If we have multiple CPU or CUDA devices, use DDP with find_unused_parameters.
        # find_unused_parameters avoids DDP errors for models/methods that have
        # extra parameters which are not used in all the forward passes. This is for
        # example the case in DINO where the projection head is frozen during the first
        # epoch.
        # TODO: Only set find_unused_parameters=True if necessary as it slows down
        # training speed. See https://github.com/pytorch/pytorch/pull/44826 on how
        # parameters can be ignored for DDP.
        logger.info("Using strategy 'ddp_find_unused_parameters_true'.")
        return "ddp_find_unused_parameters_true"

    logger.info(f"Using strategy '{strategy}'.")
    return strategy


def get_precision(
    precision: _PRECISION_INPUT | Literal["auto"],
) -> _PRECISION_INPUT:
    if precision != "auto":
        logger.info(f"Using provided precision '{precision}'.")
        return precision
    # Use bfloat16 if available, otherwise fall back to 32.
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        logger.info("Using precision 'bf16-mixed'.")
        return "bf16-mixed"
    else:
        logger.info("Using precision '32-true'.")
        return "32-true"


def get_sync_batchnorm(accelerator: str | Accelerator) -> bool:
    # SyncBatchNorm is only supported on CUDA devices.
    assert accelerator != "auto"
    use_sync_batchnorm = accelerator == "gpu" or isinstance(
        accelerator, CUDAAccelerator
    )
    logger.info(f"Using sync_batchnorm '{use_sync_batchnorm}'.")
    return use_sync_batchnorm



def get_trainer(
    out: Path,
    epochs: int,
    accelerator: str | Accelerator,
    strategy: str | Strategy,
    devices: list[int] | str | int,
    num_nodes: int,
    log_every_n_steps: int,
    precision: _PRECISION_INPUT | None,
    loggers: list[Logger],
    callbacks: list[Callback],
    trainer_args: dict[str, Any] | None,
    anomaly_sample_proportion: float = -1,
) -> Trainer:

    logger.info("Getting trainer.")
    sync_batchnorm = get_sync_batchnorm(accelerator=accelerator)

    trainer_kwargs: dict[str, Any] = dict(
        default_root_dir=out,
        max_epochs=epochs,
        accelerator=accelerator,
        strategy=strategy,
        devices=devices,
        num_nodes=num_nodes,
        precision=precision,
        log_every_n_steps=log_every_n_steps,
        callbacks=callbacks,
        logger=loggers,
        sync_batchnorm=sync_batchnorm,
        use_distributed_sampler=False if anomaly_sample_proportion != -1 else True,
    )

    if trainer_args is not None:
        logger.info(f"Using additional trainer arguments {trainer_args}.")
        trainer_kwargs.update(trainer_args)

    return Trainer(**trainer_kwargs)


def get_total_num_devices(
    num_nodes: int,
    num_devices: int,
) -> int:
    """Returns the total number of devices across all nodes.

    Assumes that all nodes have the same number of devices.
    """
    # NOTE(Guarin, 09/24): We don't use the trainer.world_size attribute to calculate
    # the total number of devices because it uses SLURM_NTASKS to determined the number
    # of devices which doesn't always match SLURM_NODES * SLURM_NTASKS_PER_NODE.
    total_num_devices = num_nodes * num_devices
    logger.debug(f"Detected {num_nodes} nodes and {num_devices} devices per node.")
    logger.debug(f"Total number of devices: {total_num_devices}.")
    return total_num_devices


def get_global_batch_size(
    global_batch_size: int,
    dataset_size: int,
    total_num_devices: int,
    loader_args: dict[str, Any] | None,
) -> int:
    """Calculates the global batch size based on the dataset size and number of
    available nodes and devices.

    Args:
        global_batch_size:
            The global batch size. This is the total batch size across all nodes and
            devices.
        dataset:
            Dataset. If the dataset is smaller than the global batch size, the global
            batch size is reduced to the dataset size.
        total_num_devices:
            The total number of devices across all nodes.
        loader_args:
            Additional arguments for the DataLoader. If the batch size is provided in
            loader_args, the global batch size is calculated based on this value as
            loader_args["batch_size"] * total_num_devices.

    Raises:
        ValueError: If the global batch size is not divisible by total_num_devices.
    """
    if loader_args is not None and "batch_size" in loader_args:
        # Don't do fancy calculations if the user provides a fixed batch size for the
        # dataloader.
        batch_size_per_device = loader_args["batch_size"]
        global_batch_size = batch_size_per_device * total_num_devices
        logger.info(
            f"Got batch size per device {batch_size_per_device} based on loader_args. "
        )
        logger.info(f"Using global batch size {global_batch_size}.")
        return global_batch_size

    # Limit batch size for small datasets.
    logger.debug(f"Detected dataset size {dataset_size}.")
    if dataset_size < global_batch_size:
        old_global_batch_size = global_batch_size
        global_batch_size = dataset_size
        logger.info(
            f"Detected dataset size {dataset_size} and batch size "
            f"{old_global_batch_size}. Reducing batch size to {global_batch_size}."
        )

    if global_batch_size % total_num_devices != 0:
        raise ValueError(
            f"Batch size {global_batch_size} must be divisible by "
            f"(num_nodes * devices) = {total_num_devices}."
        )
    return global_batch_size


def load_checkpoint(
    checkpoint,
    resume_interrupted,
    method,
) -> None:
    if checkpoint is not None:
        if resume_interrupted:
            raise ValueError(
                f"resume_interrupted={resume_interrupted} and checkpoint='{checkpoint}' "
                "cannot be set at the same time! Please set only one of them. "
                "See https://docs.lightly.ai/train/stable/pretrain_distill/index.html#resume-training "
                "for more information on which option to use."
            )
        logger.info(f"Loading model weights from '{checkpoint}'.")
        load_export_model(
            method=method,
            checkpoint=checkpoint,
        )
        logger.info(f"'{checkpoint}' loaded successfully.")


@contextlib.contextmanager
def _torch_weights_only_false() -> Generator[None, None, None]:
    """All torch.load calls within this context will run with weights_only=False."""
    previous_state = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    try:
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        yield
    finally:
        if previous_state is not None:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous_state
        else:
            del os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"]

