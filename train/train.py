import os

import numpy as np
import torch
from omegaconf import OmegaConf
import json
from train.utils.warnings import filter_train_warnings
import pytorch_lightning
from pathlib import Path
import copy
from .utils.logger import create_logger
from .utils.helper import float32_matmul_precision, get_lightning_logging_interval, \
    get_accelerator, get_strategy, get_precision, get_trainer, get_total_num_devices, \
    get_global_batch_size, load_checkpoint, _torch_weights_only_false
from .utils.loggers_helper import get_loggers
from .utils.system import get_system_information, log_system_information
from .utils.callback_helpers import get_callbacks
from .data.transform import Transform
from .data.load_images import load_images
from .data.datasets import ImageDataset, get_datamodule
from .methods.distillationv2 import DistillationV2
from models import get_model


def train_from_config(config) -> None:

    out_dir = config.out_dir
    os.makedirs(out_dir, exist_ok=True)

    logger = create_logger(os.path.join(out_dir, 'train.log'))
    filter_train_warnings()

    logger.info(
        f"Args: {json.dumps(OmegaConf.to_container(config, resolve=True), indent=4, sort_keys=True) }"
    )

    logger.info(f"Using output directory '{out_dir}'.")

    system_information = get_system_information()

    log_system_information(system_information=system_information, logger= logger)

    pytorch_lightning.seed_everything(seed=config.seed, workers=True)

    with float32_matmul_precision(
        float32_matmul_precision=config.float32_matmul_precision
    ):

        transform_instance = Transform(
            transform_args=config.transform_args
        )
        num_channels = transform_instance.transform_args.num_channels

        samples = load_images(data_configs=config.data)

        dataset_size = len(samples)
        logger.info(f'Dataset size is {dataset_size}')

        student_model = get_model(
            model=config.model,
            model_args=getattr(config, 'model_args', None),
            num_input_channels=num_channels)

        accelerator = get_accelerator(
            accelerator=config.accelerator
        )

        config.strategy = get_strategy(
            accelerator=accelerator,
            strategy=config.strategy,
            devices=config.devices,
        )

        config.precision = get_precision(config.precision)

        method_instance = DistillationV2(
            method_args=getattr(config, 'method_args', None),
            optimizer_args=config.optim_args,
            eval_args=getattr(config, 'eval_args', None),
            student_model=student_model,
            global_batch_size=config.batch_size,
            num_input_channels=num_channels,
        )

        logger_instances = get_loggers(
            out=out_dir
        )

        config.optim_args.type = config.optim

        callback_instances = get_callbacks(
            callback_args=config.callbacks,
            out = Path(out_dir),
            method_instance=method_instance,
            normalize_args=transform_instance.transform_args.normalize,
        )

        log_every_n_steps = get_lightning_logging_interval(
            dataset_size= dataset_size, batch_size=config.batch_size
        )

        trainer_instance = get_trainer(
            out=out_dir,
            epochs=config.epochs,
            accelerator=accelerator,
            strategy=config.strategy,
            devices=config.devices,
            num_nodes=getattr(config, 'num_nodes', 1),
            precision=config.precision,
            log_every_n_steps=log_every_n_steps,
            loggers=logger_instances,
            callbacks=callback_instances,
            trainer_args=getattr(config, 'trainer_args', None),
            anomaly_sample_proportion = config.anomaly_sample_proportion,
        )

        total_num_devices = get_total_num_devices(
            num_nodes=trainer_instance.num_nodes,
            num_devices=trainer_instance.num_devices,
        )

        config.batch_size = get_global_batch_size(
            global_batch_size=config.batch_size,
            dataset_size=len(samples),
            total_num_devices=total_num_devices,
            loader_args=getattr(config, 'loader_args', None),
        )

        data_module = get_datamodule(
                samples = samples,
                transform_instance=transform_instance,
                batch_size= config.batch_size // total_num_devices,
                num_workers = config.num_workers,
                anomaly_sample_proportion = config.anomaly_sample_proportion,
                long_epoch = config.long_epoch,
                seed = config.seed)

        load_checkpoint(
            checkpoint=config.checkpoint,
            resume_interrupted=config.resume_interrupted,
            method=method_instance,
        )

        with _torch_weights_only_false():
            # TODO(Guarin, 02/26): trainer.fit has a weights_only argument from
            # lightning 2.6 onwards. The above context manager can be removed once we
            # drop support for earlier lightning versions.
            trainer_instance.fit(
                model=method_instance,
                datamodule=data_module,
                ckpt_path="last" if config.resume_interrupted else None,
            )

    logger.info("Training completed.")

