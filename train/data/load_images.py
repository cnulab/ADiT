import contextlib
import hashlib
import json
import logging
import os
import sys
import time
import warnings
from collections.abc import Iterable, Sequence, Set, Sized
from enum import Enum
from pathlib import Path
from typing import Any, Generator, Literal, TypeVar
import torch
from filelock import FileLock
from torch.nn import Module
from torch.utils.data import Dataset
import glob
from PIL import Image, ImageFile

logger = logging.getLogger('logger')

def _pil_supported_image_extensions() -> set[str]:
    return {
        ex
        for ex, format in Image.registered_extensions().items()
        if format in Image.OPEN
    }

def _supported_image_extensions() -> set[str]:
    return _pil_supported_image_extensions()


def check_exclusions(sample, exclusions):
    image_path = sample['img_path']
    for exclusion in exclusions:
        if all(sub_path in image_path for sub_path in exclusion):
            return True
    return False


def load_imagenet_dataset(root, **kwargs):

    def _get_image_filenames(
            image_dir, image_extensions: Set[str] | None = None
    ) -> Iterable[str]:
        """Returns image filenames relative to image_dir."""
        image_extensions = (
            _supported_image_extensions() if image_extensions is None else image_extensions
        )
        for dirpath, _, filenames in os.walk(image_dir, followlinks=True):
            # Make paths relative to image_dir. `dirpath` is absolute.
            parent = os.path.relpath(dirpath, start=image_dir)
            parent = "" if parent == "." else parent
            for file in filenames:
                _, ext = os.path.splitext(file)
                if ext.lower() in image_extensions:
                    yield os.path.join(image_dir, parent, file)

    samples = []
    for filename in _get_image_filenames(image_dir=root):
        info_img = {
            'img_path': filename,
            'anomaly_label': 0,
        }
        samples.append(info_img)
    return samples


def load_dtd_dataset(root, **kwargs):
    files = glob.glob(os.path.join(root, "*/*.jpg"))
    samples = []
    for filename in files:
        info_img = {
            'img_path': filename,
            'anomaly_label': 0,
        }
        samples.append(info_img)
    return samples


def load_3cad_dataset(root, **kwargs):
    categories = list(os.listdir(root))
    samples = []
    for idx, category in enumerate(categories):
            train_root = os.path.join(root, category, 'train', 'good')
            train_image_paths = glob.glob(train_root + "/*.png") + \
                                glob.glob(train_root + "/*.JPG") + \
                                glob.glob(train_root + "/*.jpg") + \
                                glob.glob(train_root + "/*.jpeg") + \
                                glob.glob(train_root + "/*.bmp")

            for img_path in train_image_paths:
                samples.append({
                    'img_path': img_path,
                    'anomaly_label': 0,
                })

            test_root = os.path.join(root, category, 'test')
            defect_types = os.listdir(test_root)
            for defect_type in defect_types:
                if defect_type == 'good':
                    test_image_paths = glob.glob(os.path.join(test_root, defect_type) + "/*.png") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.JPG") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.jpg") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.jpeg") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.bmp")
                    for img_path in test_image_paths:
                        samples.append({
                            'img_path': img_path,
                            'anomaly_label': 0,
                        })
                else:
                    test_image_paths = glob.glob(os.path.join(test_root, defect_type) + "/*.png") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.JPG") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.jpg") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.jpeg") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.bmp")

                    gt_path = os.path.join(root, category, 'ground_truth', defect_type)
                    gt_paths = glob.glob(gt_path + "/*.png")
                    test_image_paths.sort()
                    gt_paths.sort()
                    assert len(test_image_paths) == len(gt_paths)
                    for img_path, gt_path in zip(test_image_paths, gt_paths):
                        samples.append({
                            'img_path': img_path,
                            'mask_path': gt_path,
                            'anomaly_label': 1,
                        })

    if kwargs.get('anomaly_filter', False):
        Exclusions = [
            ['Aluminum_Pc'], ['Copper_Stator'],
        ]
        for sample in samples:
            if sample['anomaly_label'] == 1 and check_exclusions(sample, Exclusions):
                sample['anomaly_label'] = 0
                del sample['mask_path']
    return samples


def load_m2ad_dataset(root, **kwargs):
    categories = [category for category in os.listdir(root) if not category.endswith('json')]
    samples = []
    for idx, category in enumerate(categories):
        cls_info = json.load(open(f'{root}/meta_unsupervised.json', 'r'))
        data_cls = cls_info['train'][category] + cls_info['test'][category]
        for data in data_cls:
            if data['image_anomaly'] == 0:
                img_path = f"{root}/{data['img_path']}"
                if os.path.exists(img_path):
                    info_img = {
                        'img_path': img_path,
                        'anomaly_label': 0,
                    }
                    samples.append(info_img)
            else:
                mask_path = f"{root}/{data['mask_path']}"
                img_path = f"{root}/{data['img_path']}"
                if os.path.exists(img_path) and os.path.exists(mask_path):
                    info_img = {
                        'img_path': img_path,
                        'mask_path': mask_path,
                        'anomaly_label': 1,
                    }
                    samples.append(info_img)

    if kwargs.get('anomaly_filter', False):
        for sample in samples:
            if sample['anomaly_label'] == 1:
                sample['anomaly_label'] = 0
                del sample['mask_path']
    return samples



def load_manta_dataset(root, **kwargs):
    categories = [category.replace(f'{root}/', '') for category in glob.glob(f'{root}/*/*')]
    samples = []

    for idx, category in enumerate(categories):
        train_root = os.path.join(root, category, 'train', 'good')
        train_image_paths = glob.glob(train_root + "/*.png") + \
                            glob.glob(train_root + "/*.JPG") + \
                            glob.glob(train_root + "/*.jpg") + \
                            glob.glob(train_root + "/*.jpeg") + \
                            glob.glob(train_root + "/*.bmp")

        for img_path in train_image_paths:
            samples.append({
                'img_path': img_path,
                'anomaly_label': 0,
            })

        test_root = os.path.join(root, category, 'test')
        defect_types = os.listdir(test_root)

        for defect_type in defect_types:
            if defect_type == 'good':
                img_paths = glob.glob(os.path.join(test_root, defect_type) + "/*.png") + \
                            glob.glob(os.path.join(test_root, defect_type) + "/*.JPG") + \
                            glob.glob(os.path.join(test_root, defect_type) + "/*.jpg") + \
                            glob.glob(os.path.join(test_root, defect_type) + "/*.jpeg") + \
                            glob.glob(os.path.join(test_root, defect_type) + "/*.bmp")
                for img_path in img_paths:
                    samples.append({
                        'img_path': img_path,
                        'anomaly_label': 0,
                    })
            else:
                img_paths = glob.glob(os.path.join(test_root, defect_type) + "/*.png") + \
                            glob.glob(os.path.join(test_root, defect_type) + "/*.JPG") + \
                            glob.glob(os.path.join(test_root, defect_type) + "/*.jpg") + \
                            glob.glob(os.path.join(test_root, defect_type) + "/*.jpeg") + \
                            glob.glob(os.path.join(test_root, defect_type) + "/*.bmp")

                gt_path = os.path.join(root, category, 'ground_truth', defect_type)
                gt_paths = glob.glob(gt_path + "/*.png")
                img_paths.sort()
                gt_paths.sort()
                assert len(img_paths) == len(gt_paths)

                for img_path, gt_path in zip(img_paths, gt_paths):
                    samples.append({
                        'img_path': img_path,
                        'mask_path': gt_path,
                        'anomaly_label': 1,
                    })

    if kwargs.get('anomaly_filter', False):
        Exclusions = [
            ['agriculture'], ['groceries']
        ]
        for sample in samples:
            if sample['anomaly_label'] == 1 and check_exclusions(sample, Exclusions):
                sample['anomaly_label'] = 0
                del sample['mask_path']
    return samples


def load_realiad_dataset(root, **kwargs):
    categories = [category for category in os.listdir(root) if not category.endswith('json')]
    samples = []
    for idx, category in enumerate(categories):
        cls_info = json.load(open(f'{root}/{category}.json', 'r'))
        data_cls = cls_info['train'] + cls_info['test']

        for data in data_cls:
            if data['anomaly_class'] == 'OK':
                info_img = {
                    'img_path': f"{root}/{category}/{data['image_path']}",
                    'anomaly_label': 0,
                }
                samples.append(info_img)
            else:
                mask_path = f"{root}/{category}/{data['mask_path']}"
                if os.path.exists(mask_path):
                    info_img = {
                        'img_path': f"{root}/{category}/{data['image_path']}",
                        'mask_path': mask_path,
                        'anomaly_label': 1,
                    }
                    samples.append(info_img)

    if kwargs.get('anomaly_filter', False):

        Exclusions = [
            ['MissingPart'], ['ExcessMaterial'], ['CharacterOmission'], ['ExposedSurface'], ['ExposedCopper'], ['WireJump'], ['PorosityDS']
        ]
        for sample in samples:
            if sample['anomaly_label'] == 1 and check_exclusions(sample, Exclusions):
                sample['anomaly_label'] = 0
                del sample['mask_path']
    return samples



def load_reinad_dataset(root, **kwargs):
    categories = [category for category in os.listdir(root) if not category.endswith('json')]
    samples = []
    for idx, category in enumerate(categories):
        cls_info = json.load(open(f'{root}/{category}.json', 'r'))
        data_cls = cls_info['samples']

        for data in data_cls:
            if data['anomaly_class'] == 'OK':
                info_img = {
                    'img_path': f"{root}/{data['image_path']}",
                    'anomaly_label': 0,
                }
                samples.append(info_img)
            else:
                info_img = {
                    'img_path': f"{root}/{data['image_path']}",
                    'mask_path': f"{root}/{data['mask_path']}",
                    'anomaly_label': 1,
                }
                samples.append(info_img)

    if kwargs.get('anomaly_filter', False):
        Exclusions = [
            ['bearing_2'], ['bearing_5'], ['bearing_6'], ['bearing_7'],
            ['bearing_8'], ['bearing_9'], ['bearing_10'], ['bearing_11'], ['led_3'], ['metal_piece_2'],
            ['metal_piece_5'], ['metal_piece_10'], ['miniled_1'],
            ['PCB_solder_1'], ['PCB_terminal'], ['profile_surface_2'], ['suspension_wire']
        ]
        for sample in samples:
            if sample['anomaly_label'] == 1 and check_exclusions(sample, Exclusions):
                sample['anomaly_label'] = 0
                del sample['mask_path']
    return samples




def load_mvtec_dataset(root, **kwargs):
    categories = list(os.listdir(root))
    samples = []
    for idx, category in enumerate(categories):
            train_root = os.path.join(root, category, 'train', 'good')
            train_image_paths = glob.glob(train_root + "/*.png") + \
                                glob.glob(train_root + "/*.JPG") + \
                                glob.glob(train_root + "/*.jpg") + \
                                glob.glob(train_root + "/*.jpeg") + \
                                glob.glob(train_root + "/*.bmp")

            for img_path in train_image_paths:
                samples.append({
                    'img_path': img_path,
                    'anomaly_label': 0,
                })

            test_root = os.path.join(root, category, 'test')
            defect_types = os.listdir(test_root)
            for defect_type in defect_types:
                if defect_type == 'good':
                    test_image_paths = glob.glob(os.path.join(test_root, defect_type) + "/*.png") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.JPG") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.jpg") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.jpeg") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.bmp")
                    for img_path in test_image_paths:
                        samples.append({
                            'img_path': img_path,
                            'anomaly_label': 0,
                        })
                else:
                    test_image_paths = glob.glob(os.path.join(test_root, defect_type) + "/*.png") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.JPG") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.jpg") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.jpeg") + \
                                    glob.glob(os.path.join(test_root, defect_type) + "/*.bmp")

                    gt_path = os.path.join(root, category, 'ground_truth', defect_type)
                    gt_paths = glob.glob(gt_path + "/*.png")
                    test_image_paths.sort()
                    gt_paths.sort()
                    assert len(test_image_paths) == len(gt_paths)
                    for img_path, gt_path in zip(test_image_paths, gt_paths):
                        samples.append({
                                'img_path': img_path,
                                'mask_path': gt_path,
                                'anomaly_label': 1,
                        })

    return samples

def load_jsonl_dataset(root, **kwargs):
    """Load one JSON object per line.

    Each record requires ``filename``. The presence of ``mask`` marks an
    anomalous sample and requires a non-empty mask path. Each record is loaded
    once; normal samples omit ``mask_path`` so ImageDataset creates a zero mask.
    """
    index_path = Path(root).expanduser().resolve()
    if not index_path.is_file():
        raise FileNotFoundError(f"JSONL index file not found: {index_path}")

    def resolve_file(record, field, line_number):
        value = record.get(field)
        location = f"{index_path}:{line_number}"
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{location}: '{field}' must be a non-empty path string.")
        path = Path(value).expanduser()
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{location}: '{field}' file not found: {path}")
        return str(path)

    samples = []
    with index_path.open('r', encoding='utf-8-sig') as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{index_path}:{line_number}: invalid JSON: {error.msg}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(
                    f"{index_path}:{line_number}: each non-empty line must be a JSON object."
                )

            sample = {
                'img_path': resolve_file(record, 'filename', line_number),
                'anomaly_label': int('mask' in record),
            }
            if 'mask' in record:
                sample['mask_path'] = resolve_file(record, 'mask', line_number)
            samples.append(sample)

    if not samples:
        raise ValueError(f"{index_path}: JSONL index contains no samples.")
    return samples


def load_images(data_configs):

    load_maps = {
        'imagenet': load_imagenet_dataset,
        'dtd': load_dtd_dataset,
        'reinad': load_reinad_dataset,
        'realiad': load_realiad_dataset,
        '3cad': load_3cad_dataset,
        'manta': load_manta_dataset,
        'm2ad': load_m2ad_dataset,

        # for custom finetune only
        'mvtec': load_mvtec_dataset,
        'jsonl': load_jsonl_dataset,
    }

    samples = []
    total_anomaly, total_normal = 0, 0
    for dataset_config in data_configs.datasets:
        dataset_name = dataset_config['name'].lower()
        dataset_root = dataset_config['root']

        if dataset_name in load_maps:
            dataset_samples = load_maps[dataset_name](dataset_root, anomaly_filter = data_configs.anomaly_filter)

            if data_configs.only_anomaly:
                dataset_samples = [sample for sample in dataset_samples if sample['anomaly_label'] == 1]

            num_anomaly = len([sample for sample in dataset_samples if sample['anomaly_label'] == 1])
            num_normal = len([sample for sample in dataset_samples if sample['anomaly_label'] == 0])

            total_normal += num_normal
            total_anomaly += num_anomaly

            logger.info(f"[DATA] {dataset_name} has normal images: {num_normal}, anomaly images: {num_anomaly}, totel: {len(dataset_samples)}")

            samples.extend(dataset_samples)
        else:
            logger.info(f"Unsupported dataset types {dataset_name}")

    logger.info(
        f"Total normal images: {total_normal}, total anomaly images: {total_anomaly}, totel images: {total_normal + total_anomaly}")

    return samples

