#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import torch
from typing import Any, Callable, Dict, Iterable, List, Tuple, TypedDict, Union
ParamsT = Union[Iterable[torch.Tensor], Iterable[Dict[str, Any]]]

from .optimizer_helpers import get_optimizer