
from __future__ import annotations

from itertools import chain
from typing import Any, Literal, overload
from torch.nn import Module

from .adit.adit_package import ADiTPackage
from .dinov3.dinov3_package import DINOv3Package


list_packages = [ADiTPackage, DINOv3Package]

def parse_model_name(model: str) -> tuple[str, str]:
    # Limit maxsplit to 1 to allow for model names that contain "/". This happens
    # for example for Ultralytics models loaded from local paths:
    # model="ultralytics/path/to/model.pt"
    parts = model.split("/", 1)
    if len(parts) != 2:
        raise ValueError(
            "Model name has incorrect format. Should be 'package/model' but is "
            f"'{model}'"
        )
    package_name = parts[0]
    model_name = parts[1]

    return package_name, model_name


def get_package(package_name: str):
    """Get a package by name."""
    packages = {p.name: p for p in list_packages}
    try:
        return packages[package_name]
    except KeyError:
        raise ValueError(
            f"Unknown package name: '{package_name}'. Supported packages are "
            f"{list(packages)}."
        )


def get_model(
    model: str,
    num_input_channels: int = 3,
    model_args: dict[str, Any] | None = None,
    load_weights: bool = False,
):
    """Returns a wrapped model instance given a model name or instance."""

    if isinstance(model, str):
        package_name, model_name = parse_model_name(model)
        package = get_package(package_name)
        model = package.get_model(
            model_name,
            num_input_channels=num_input_channels,
            model_args=model_args,
            load_weights=load_weights,
        )
    else:
        raise NotImplementedError('')

    return model


def get_package_from_model(
        model,
):
    """Returns the package of the model."""
    packages = list_packages

    for package in packages:
        if package.is_supported_model(model):
            return package

    return None