"""
Exponential Moving Average (EMA) of model weights.

The EMA model is a running average of the weights seen during training
(Polyak averaging). It smooths out the noise of individual SGD steps and
usually generalises better than the last raw weights, at zero training
cost. BatchNorm running statistics are averaged the same way;
integer buffers (num_batches_tracked) are copied.
"""

import copy

import torch
from torch import nn


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True):
        self.module = copy.deepcopy(model).eval()
        self.decay = float(decay)
        # Use a smaller decay early so the average is not dominated
        # by the random initialisation.
        self.warmup = bool(warmup)
        self.updates = 0

        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    def _current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        ramp = (1 + self.updates) / (10 + self.updates)
        return min(self.decay, ramp)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = self._current_decay()

        ema_state = self.module.state_dict()
        for name, value in model.state_dict().items():
            ema_value = ema_state[name]
            if value.dtype.is_floating_point:
                ema_value.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                ema_value.copy_(value)

    def state_dict(self) -> dict:
        return {"module": self.module.state_dict(), "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        self.module.load_state_dict(state["module"])
        self.updates = int(state["updates"])
