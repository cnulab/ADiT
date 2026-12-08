
from __future__ import annotations

import logging
from pathlib import Path

from typing import Mapping, Sequence
from typing import Any, Literal, Sized

from torchvision.io import ImageReadMode
from PIL import ImageFile, Image
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn.functional as F
from lightning_utilities.core.imports import RequirementCache
import numpy as np
from torch.utils.data import BatchSampler
import random
from torch.utils.data import Sampler
import torch.distributed as dist
import pytorch_lightning as pl
import os
from torchvision.transforms.v2.functional import to_dtype

from .load_images import load_images


ImageFile.LOAD_TRUNCATED_IMAGES = True
_TORCHVISION_SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

TORCHVISION_GEQ_0_20_0 = RequirementCache("torchvision>=0.20.0")
if TORCHVISION_GEQ_0_20_0:
    # `read_image` is marked as obsolete in torchvision>=0.20.0 in favor of `decode_image`.
    # `decode_image` can additionally load uint16 masks, but can only accept str inputs in torchvision>=0.20.0
    # so we use `decode_image` for torchvision>=0.20.0 and fall back to `read_image` otherwise.
    from torchvision.io import decode_image as load_image
else:
    from torchvision.io import read_image as load_image  # type: ignore[no-redef]

logger = logging.getLogger('logger')



def _open_image_numpy__with_torch(
    image_path,
    mode,
):
    mode_torch = {
        'RGB': ImageReadMode.RGB,
        'GRAY': ImageReadMode.GRAY,
    }[mode]

    image_torch = load_image(str(image_path), mode=mode_torch)
    image_torch = image_torch.permute(1, 2, 0)

    if image_torch.shape[2] == 1 and mode == 'RGB':
        # Convert single-channel grayscale to 3-channel RGB.
        # (H, W, 1) -> (H, W, 3)
        image_torch = image_torch.repeat(1, 1, 3)

    if image_torch.dtype != torch.uint8:
        # Convert to float32 image in [0, 1] range for non-uint8 types because albumentations only supports
        # np.float32 and np.uint8 types.
        image_torch = to_dtype(image_torch, torch.float32, scale=True)

    image_np = image_torch.numpy()
    return image_np


def _open_image_numpy__with_pil(
    image_path,
    mode,
):
    pil_mode = 'L' if mode == 'GRAY' else mode
    image = Image.open(image_path)
    if mode != 'UNCHANGED':
        image = image.convert(pil_mode)
    image_np = np.array(image)

    if mode == 'GRAY' and image_np.ndim == 2:
        image_np = np.expand_dims(image_np, axis=-1)

    return image_np


def open_image_numpy(
    image_path,
    mode,
):
    suffix = image_path.suffix.lower()

    if suffix in _TORCHVISION_SUPPORTED_IMAGE_EXTENSIONS:
        try:
            image_np = _open_image_numpy__with_torch(image_path=image_path, mode=mode)
        except RuntimeError:
            # RuntimeError can happen for truncated images. Fall back to PIL.
            image_np = _open_image_numpy__with_pil(image_path=image_path, mode=mode)

    else:
        image_np = _open_image_numpy__with_pil(image_path=image_path, mode=mode)

    return image_np



class DistributedCustomBatchSampler(BatchSampler):
    def __init__(self, dataset, batch_size, anomaly_sample_proportion, long_epoch = True, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.anomaly_sample_proportion = anomaly_sample_proportion
        self.seed = seed
        self.epoch = 0
        assert 0 < self.anomaly_sample_proportion < 1


        if dist.is_available() and dist.is_initialized():
            self.num_replicas = dist.get_world_size()
            self.rank = dist.get_rank()
        else:
            self.num_replicas = int(os.environ.get("WORLD_SIZE", 1))
            self.rank = int(os.environ.get("LOCAL_RANK", 0))

        global_anomaly_idx = [idx for idx, sample in enumerate(dataset.samples) if sample['anomaly_label'] == 1]
        global_normal_idx = [idx for idx, sample in enumerate(dataset.samples) if sample['anomaly_label'] == 0]

        if not global_anomaly_idx or not global_normal_idx:
            raise ValueError("Dataset must contain both anomaly and normal samples.")

        self.anomaly_idx = global_anomaly_idx[self.rank:: self.num_replicas]
        self.normal_idx = global_normal_idx[self.rank:: self.num_replicas]

        self.anomaly_batch_size = int(self.batch_size * self.anomaly_sample_proportion)
        self.normal_batch_size = self.batch_size - self.anomaly_batch_size

        total_samples = len(dataset)

        if long_epoch:
            self.num_steps_per_epoch = total_samples // (self.batch_size * self.num_replicas)
        else:
            self.num_steps_per_epoch = len(self.anomaly_idx) // self.batch_size

        print(
            f'[Long Epoch]: {long_epoch}, [Rank {self.rank}] Allocated {len(self.anomaly_idx)} anomaly, {len(self.normal_idx)} normal samples. Steps/epoch: {self.num_steps_per_epoch}')


    def _infinite_shuffled_iterator(self, indices, seed_offset):
        g = torch.Generator()
        local_loop_count = 0
        while True:
            g.manual_seed(self.seed + self.epoch + seed_offset + local_loop_count * 10000)
            shuffled_positions = torch.randperm(len(indices), generator=g).tolist()
            for pos in shuffled_positions:
                yield indices[pos]
            local_loop_count += 1


    def __iter__(self):
        anomaly_iter = self._infinite_shuffled_iterator(self.anomaly_idx, seed_offset=1)
        normal_iter = self._infinite_shuffled_iterator(self.normal_idx, seed_offset=2)

        for _ in range(self.num_steps_per_epoch):
            batch = []

            for _ in range(self.normal_batch_size):
                batch.append(next(normal_iter))

            for _ in range(self.anomaly_batch_size):
                batch.append(next(anomaly_iter))

            yield batch

    def __len__(self):
        return self.num_steps_per_epoch

    def set_epoch(self, epoch: int):
        self.epoch = epoch



class AnomalyDataModule(pl.LightningDataModule):
    def __init__(self,
                 samples,
                 transform_instance,
                 batch_size,
                 num_workers,
                 anomaly_sample_proportion = -1,
                 long_epoch: bool = True,
                 seed = 0):

        super().__init__()
        self.samples = samples
        self.batch_size = batch_size
        self.transform_instance = transform_instance
        self.seed = seed
        self.num_workers = num_workers
        self.anomaly_sample_proportion = anomaly_sample_proportion
        self.long_epoch = long_epoch

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = ImageDataset(
                    samples = self.samples,
                    transform = self.transform_instance,
                    num_channels = self.transform_instance.transform_args.num_channels
            )

    def train_dataloader(self):
        if self.anomaly_sample_proportion != -1:
            custom_sampler = DistributedCustomBatchSampler(
                dataset=self.train_dataset,
                batch_size=self.batch_size,
                anomaly_sample_proportion=self.anomaly_sample_proportion,
                long_epoch = self.long_epoch,
                seed=self.seed
            )
            return DataLoader(
                self.train_dataset,
                batch_sampler=custom_sampler,
                num_workers=self.num_workers,
            )

        else:
            return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                drop_last=True,
            )


class ImageDataset(Dataset):
    def __init__(
        self,
        samples,
        transform,
        num_channels
    ):
        self.samples = samples
        self.transform = transform
        self.num_channels = num_channels


    def __getitem__(self, idx: int):
        sample = self.samples[idx]

        image = open_image_numpy(
            Path(sample['img_path']), mode='RGB'
        )

        input = {"image": image}

        if 'mask_path' in sample:
            mask = open_image_numpy(
                Path(sample['mask_path']), mode='GRAY'
            )
        else:
            mask = np.zeros((image.shape[0], image.shape[1], 1))

        mask[mask != 0] = 1
        input.update({'mask': mask})

        image, mask = self.transform(input)

        dataset_item = {
            "image": image,
            "mask": mask,
        }
        return dataset_item

    def __len__(self) -> int:
        return len(self.samples)


def get_datamodule(
        samples,
        transform_instance,
        batch_size: int,
        num_workers: int,
        anomaly_sample_proportion: int = -1,
        long_epoch: bool = True,
        seed: int = 0
):
    """Creates a dataloader for the given dataset.

    Args:
        dataset:
            Dataset.
        batch_size:
            Batch size per dataloader. This is the batch size per device.
        num_workers:
            Number of workers for the dataloader.
        loader_args:
            Additional arguments for the DataLoader. Additional arguments have priority
            over other arguments.
    """
    logger.info(f"Using batch size per device {batch_size}.")

    data_module = AnomalyDataModule(samples = samples,
                                    transform_instance=transform_instance,
                                    anomaly_sample_proportion = anomaly_sample_proportion, long_epoch = long_epoch,
                                    batch_size=batch_size, num_workers = num_workers, seed=seed)
    return data_module
