#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from pydantic import BaseModel, ConfigDict

from torch.optim.optimizer import Optimizer
from train.optim.optimizer_type import OptimizerType
from . import ParamsT


class OptimizerArgs(BaseModel):
    """Base class for optimizer arguments."""

    @staticmethod
    def type() -> OptimizerType:
        """Returns the optimizer type."""
        raise NotImplementedError

    def get_optimizer(self, params: ParamsT, lr_scale: float) -> Optimizer:
        """Returns a new optimizer instance for the given parameters.

        Args:
            params:
                Parameters to optimize.
            lr_scale:
                Learning rate scale. Will be multiplied with the learning rate in the
                optimizer.
        """
        raise NotImplementedError
