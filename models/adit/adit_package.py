
from __future__ import annotations

import functools
import logging
import re
from pathlib import Path
from typing import Any, Callable, Optional, TypedDict

import torch

from .adit_src.hub import backbones
from .adit_src.models.vision_transformer import (
    ADiTVisionTransformer,
)
from os import linesep

logger = logging.getLogger('logger')


def format_log_msg_model_usage_example(log_message_code_block: list[str]) -> str:
    log_message_header = (
        f"Example: How to use the exported model{linesep}{'-' * 88}{linesep}"
    )

    log_message_footer = f"{'-' * 88}{linesep}"

    def format_code_lines(lines: list[str]) -> str:
        str_out = ""
        for line in lines:
            str_out += f"{line}{linesep}"
        return str_out

    log_message = (
        log_message_header
        + format_code_lines(log_message_code_block)
        + log_message_footer
    )

    return log_message


class _ADiTModelInfo(TypedDict):
    builder: Callable[..., ADiTVisionTransformer]
    default_weights: str | None
    local_path: str | None


MODEL_NAME_TO_INFO = {

    "adit_small": _ADiTModelInfo(
        builder=backbones.ADiT_small,
        default_weights=None,
        local_path=None,
    ),

    "adit_base": _ADiTModelInfo(
        builder=backbones.ADiT_base,
        default_weights=None,
        local_path=None,
    ),

    "adit_large": _ADiTModelInfo(
        builder=backbones.ADiT_large,
        default_weights=None,
        local_path=None,
    ),
}


class ADiTPackage:
    name = "adit"
    # Matches:
    #   vits16, vits32-notpretrained, vitl14-sat493m, vit7b32_distillationv1, vitt16plus, ...
    # Captures:
    #   stem  -> "vit" + ("7b" or one letter)
    #   patch -> digits right after stem
    #   suffix-> anything after patch (including "plus", "-notpretrained", "-sat493m", etc.)
    _VIT_PATCHED_RE = re.compile(
        r"^(?P<stem>vit(?:7b|[tsblh]))(?P<patch_size>\d+)(?P<suffix>.*)$"
    )

    @classmethod
    def model_name_to_statedict_name(
        cls, model_name: str, *, original_patch_size: int = 16
    ) -> tuple[str, Optional[str]]:
        """
        Map vit*{patch_size}{suffix} -> vit*{original_patch_size}{suffix} for checkpoint selection.
        Leaves non-matching names unchanged.
        """
        m = cls._VIT_PATCHED_RE.match(model_name)
        if not m:
            return model_name, None

        stem = m.group("stem")  # E.g. "vits", "vitl", "vit7b", "vitt".
        suffix = m.group(
            "suffix"
        )  # Preserves "plus", "-notpretrained", "-sat493m", etc.
        patch_size = m.group("patch_size")

        return f"{stem}{original_patch_size}{suffix}", patch_size

    @classmethod
    def list_model_names(cls) -> list[str]:
        return [f"{cls.name}/{model_name}" for model_name in MODEL_NAME_TO_INFO.keys()]


    @classmethod
    def is_supported_model(
        cls, model
    ) -> bool:
        return isinstance(model, ADiTVisionTransformer)

    @classmethod
    def parse_model_name(cls, model_name: str) -> str:
        # Replace "_" with "-" for backwards compatibility.
        # - "vitb14_pretrained" -> "vitb14-pretrained"
        # - "_vittest14_pretrained" -> "_vittest14-pretrained"
        # We keep leading underscores for private test models.
        if model_name:
            model_name = model_name[0] + model_name[1:].replace("_", "-")
        # Replace "-pretrain" with "-pretrained" suffix for backwards compatibility.
        if model_name.endswith("-pretrain"):
            model_name = model_name[: -len("-pretrain")]
        # model_info = VIT_MODELS.get(model_name)
        # if model_info is None:
        #     raise ValueError(
        #         f"Unknown model: {model_name} available models are: {cls.list_model_names()}"
        #     )
        # # Map to original model name if current name is an alias.
        # model_name = model_info.get("alias_for", model_name)
        return model_name

    @classmethod
    def get_model(
        cls,
        model_name: str,
        num_input_channels: int = 3,
        model_args: dict[str, Any] | None = None,
        load_weights: bool = True,
    ) -> ADiTVisionTransformer:
        """
        Get a ADiT ViT model by name. Here the student version is build.
        """
        args: dict[str, Any] = {"in_chans": num_input_channels}

        if model_args is not None:
            args.update(model_args)

        # We interpret entries from MODEL_NAME_TO_INFO as statedict not models.
        # Therefore model_name must be mapped to statedict_name.
        statedict_name, patch_size = cls.model_name_to_statedict_name(model_name)

        model_info = MODEL_NAME_TO_INFO[statedict_name]
        model_builder = model_info["builder"]

        # Update the patch size argument from the model_builder.
        # If patch_size is None the model is not a ViT and the patch_size must not be set.
        if patch_size is not None:
            args["patch_size"] = int(patch_size)

        model = model_builder(**args)
        assert isinstance(model, ADiTVisionTransformer)
        return model


    @classmethod
    def export_model(
        cls,
        model,
        out: Path,
    ) -> None:

        if not cls.is_supported_model(model):
            raise ValueError(
                f"ADiTPackage cannot export model of type {type(model)}. "
                "The model must be a ModelWrapper or a ADiTVisionTransformer."
            )

        torch.save(model.state_dict(), out)


ADIT_PACKAGE = ADiTPackage()
