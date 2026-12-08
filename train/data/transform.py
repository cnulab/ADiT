#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

# Note: This file is identical (up to renaming) to src/lightly_train/_methods/distillation/distillation_transform.py
from __future__ import annotations
import cv2
from lightning_utilities.core.imports import RequirementCache

from typing import Any, Literal
import numpy as np
from albumentations import (
    BasicTransform,
    ColorJitter,
    Compose,
    GaussianBlur,
    HorizontalFlip,
    RandomResizedCrop,
    Rotate,
    Solarize,
    ToGray,
    VerticalFlip,
)
from albumentations.pytorch.transforms import ToTensorV2
from albumentations import Normalize
import torch


ALBUMENTATIONS_VERSION_2XX = RequirementCache("albumentations>=2.0.0")
ALBUMENTATIONS_VERSION_GREATER_EQUAL_1_4_22 = RequirementCache("albumentations>=1.4.22")
ALBUMENTATIONS_GEQ_1_4_4 = RequirementCache("albumentations>=1.4.4")


def _get_RandomResizedCrop(
    image_size, scale
):
    # A lot of though went into the choice of interpolation methods here.
    # See details in https://github.com/lightly-ai/lightly-train-old/pull/284
    assert scale is not None
    if ALBUMENTATIONS_VERSION_2XX:
        return RandomResizedCrop(
            size=(image_size[0], image_size[1]),
            scale=(scale['min_scale'], scale['max_scale']),
            interpolation=cv2.INTER_AREA,
        )

    return RandomResizedCrop(
        height=image_size[0],
        width=image_size[1],
        scale=(scale['min_scale'], scale['max_scale']),
        interpolation=cv2.INTER_AREA,
    )



class NormalizeDtypeAware(Normalize):  # type: ignore[misc]
    """A normalization transform that is compatible with float inputs.

    This class fixes issues with albumentations.Normalize when the input image
    is of type float in range [0,1] and max_pixel_value is not set.

    Args:
        mean (tuple[float, float] | float | None): Mean values for standard normalization.
            For "standard" normalization, the default values are ImageNet mean values: (0.485, 0.456, 0.406).
        std (tuple[float, float] | float | None): Standard deviation values for standard normalization.
            For "standard" normalization, the default values are ImageNet standard deviation :(0.229, 0.224, 0.225).
        max_pixel_value (float | None): Maximum possible pixel value, used for scaling in standard normalization.
            Defaults to 255.0.
        normalization (Literal["standard", "image", "image_per_channel", "min_max", "min_max_per_channel"]):
            Specifies the normalization technique to apply. Defaults to "standard".
            - "standard": Applies the formula `(img - mean * max_pixel_value) / (std * max_pixel_value)`.
                The default mean and std are based on ImageNet. You can use mean and std values of (0.5, 0.5, 0.5)
                for inception normalization. And mean values of (0, 0, 0) and std values of (1, 1, 1) for YOLO.
            - "image": Normalizes the whole image based on its global mean and standard deviation.
            - "image_per_channel": Normalizes the image per channel based on each channel's mean and standard deviation.
            - "min_max": Scales the image pixel values to a [0, 1] range based on the global
                minimum and maximum pixel values.
            - "min_max_per_channel": Scales each channel of the image pixel values to a [0, 1]
                range based on the per-channel minimum and maximum pixel values.

        p (float): Probability of applying the transform. Defaults to 1.0.

    Targets:
        image

    Image types:
        uint8, float32
    """

    def __init__(
        self,
        mean: tuple[float, ...] | float | None = (0.485, 0.456, 0.406),
        std: tuple[float, ...] | float | None = (0.229, 0.224, 0.225),
        max_pixel_value: float | None = 255.0,
        normalization: Literal[
            "standard",
            "image",
            "image_per_channel",
            "min_max",
            "min_max_per_channel",
        ] = "standard",
        p: float = 1.0,
    ):
        if ALBUMENTATIONS_GEQ_1_4_4:
            super().__init__(
                mean=mean,
                std=std,
                max_pixel_value=max_pixel_value,
                normalization=normalization,
                p=p,
            )
        else:
            super().__init__(
                mean=mean,
                std=std,
                max_pixel_value=max_pixel_value,
                p=p,
            )

    def apply(self, img, **params: Any):
        if img.dtype == np.float32:
            # Image is in [0, 1] but albumentations expects [0, self.max_pixel_value]
            img = img * self.max_pixel_value
        elif img.dtype != np.uint8:
            raise ValueError(
                f"Unsupported image dtype {img.dtype}. "
                "Only uint8 and float32 are supported."
            )

        return super().apply(img, **params)  # type: ignore[no-any-return]




class SingleViewTransform:

    def __init__(
        self,
        random_resized_crop,
        random_flip,
        color_jitter,
        random_gray_scale,
        gaussian_blur,
        normalize,
    ) -> None:

        spatial_ops = []
        spatial_ops.append(
            _get_RandomResizedCrop(
                random_resized_crop['size'],
                random_resized_crop['scale']
            )
        )

        if random_flip:
            spatial_ops.append(HorizontalFlip(p=random_flip.horizontal_prob))
            spatial_ops.append(VerticalFlip(p=random_flip.vertical_prob))

        self.spatial_transform = Compose(
            spatial_ops,
            additional_targets={'mask': 'mask'}
        )

        appearance_ops = []
        if color_jitter:
            appearance_ops.append(
                ColorJitter(
                    brightness=color_jitter.strength
                               * color_jitter.brightness,
                    contrast=color_jitter.strength * color_jitter.contrast,
                    saturation=color_jitter.strength
                               * color_jitter.saturation,
                    hue=color_jitter.strength * color_jitter.hue,
                    p=color_jitter.prob,
                )
            )

        if random_gray_scale:
            appearance_ops.append(ToGray(p=random_gray_scale))

        if gaussian_blur:
            appearance_ops.append(
                GaussianBlur(
                    blur_limit=gaussian_blur.blur_limit,
                    sigma_limit=gaussian_blur.sigmas,
                    p=gaussian_blur.prob,
                )
            )

        self.appearance_transform = Compose(appearance_ops)

        self.final_transform = Compose([
            NormalizeDtypeAware(mean=normalize.mean, std=normalize.std),
            ToTensorV2()
        ])

    def __call__(self, input):

        image = input['image']
        mask = input['mask']

        image_spatial_result = self.spatial_transform(image=image, mask=mask)
        image_spatially_augmented = image_spatial_result['image']
        mask_augmented = image_spatial_result['mask']
        mask_augmented[mask_augmented != 0] = 1

        image_augmented = self.appearance_transform(image=image_spatially_augmented)['image']
        image_augmented = self.final_transform(image=image_augmented)['image']

        mask_augmented = np.transpose(mask_augmented, (2, 0, 1))
        mask_tensor = torch.from_numpy(mask_augmented.astype(np.float32))

        return image_augmented, mask_tensor


class Transform:
    def __init__(self, transform_args):

        self.transform = SingleViewTransform(
            random_resized_crop={
                'size': transform_args.image_size,
                'scale': transform_args.random_resize,
            },
            random_flip=transform_args.random_flip,
            color_jitter=transform_args.color_jitter,
            random_gray_scale=transform_args.random_gray_scale,
            gaussian_blur=transform_args.gaussian_blur,
            normalize=transform_args.normalize,
        )
        self.transform_args = transform_args


    def __call__(self, input):
        image, mask = self.transform(input)
        return image, mask

