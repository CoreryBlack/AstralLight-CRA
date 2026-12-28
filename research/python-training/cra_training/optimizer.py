"""AdamW and learning-rate schedule with the frozen reference semantics.

The update matches ``crates/cra-models/src/optimizer.rs`` and the independent
``reference/pytorch/optimizer.py`` oracle:

* one global gradient norm over all unique parameters, clipped without adding an
  epsilon to the denominator;
* bias-corrected first/second moments;
* decoupled weight decay applied only to 2-D matrices (norms, biases and CRA
  slot identities do not decay);
* the learning rate is supplied explicitly per step so a scheduler change is
  never implicit on resume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch


class OptimizerError(RuntimeError):
    pass


@dataclass(frozen=True)
class AdamWConfig:
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1.0e-8
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0

    def validate(self) -> None:
        if not 0.0 <= self.beta1 < 1.0 or not 0.0 <= self.beta2 < 1.0:
            raise OptimizerError("invalid beta")
        if not (math.isfinite(self.epsilon) and self.epsilon > 0.0):
            raise OptimizerError("invalid epsilon")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0.0):
            raise OptimizerError("invalid weight decay")
        if not (math.isfinite(self.max_grad_norm) and self.max_grad_norm > 0.0):
            raise OptimizerError("invalid gradient norm")


class AdamW:
    """Serial AdamW over named parameter tensors."""

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, torch.Tensor]],
        config: AdamWConfig | None = None,
        *,
        validate: bool = True,
        foreach: bool = True,
    ):
        self.config = config or AdamWConfig()
        self.validate = validate
        self.foreach = foreach
        self.config.validate()
        self.parameters: dict[str, torch.Tensor] = {}
        self.first: dict[str, torch.Tensor] = {}
        self.second: dict[str, torch.Tensor] = {}
        self.decay: dict[str, bool] = {}
        for name, parameter in named_parameters:
            if parameter.dim() == 0:
                raise OptimizerError(f"scalar parameter {name!r} is not supported")
            self.parameters[name] = parameter
            self.first[name] = torch.zeros_like(parameter)
            self.second[name] = torch.zeros_like(parameter)
            self.decay[name] = parameter.dim() == 2
        if not self.parameters:
            raise OptimizerError("no parameters")
        self.step_count = 0
        self.last_grad_norm = 0.0
        self.last_clip = 1.0


    def _step_foreach(
        self,
        lr: float,
        gradients: dict[str, torch.Tensor],
        clip: float,
        decay_multiplier: float,
        correction1: float,
        correction2: float,
    ) -> None:
        names = list(self.parameters)
        parameters = [self.parameters[name] for name in names]
        grad_list = [gradients[name] for name in names]
        first = [self.first[name] for name in names]
        second = [self.second[name] for name in names]
        decay_mask = [self.decay[name] for name in names]
        with torch.no_grad():
            if clip != 1.0:
                torch._foreach_mul_(grad_list, clip)
            torch._foreach_mul_(first, self.config.beta1)
            torch._foreach_add_(first, grad_list, alpha=1.0 - self.config.beta1)
            torch._foreach_mul_(second, self.config.beta2)
            torch._foreach_addcmul_(
                second, grad_list, grad_list, value=1.0 - self.config.beta2
            )
            denominator = torch._foreach_sqrt(second)
            torch._foreach_div_(denominator, math.sqrt(correction2))
            torch._foreach_add_(denominator, self.config.epsilon)
            # Reuse the gradient tensors as the update buffer to avoid a new
            # full-size temporary allocation; the numerator is the first moment.
            torch._foreach_mul_(grad_list, 0.0)
            torch._foreach_add_(grad_list, first)
            torch._foreach_div_(grad_list, denominator)
            torch._foreach_mul_(grad_list, lr / correction1)
            decayed = [parameter for parameter, mask in zip(parameters, decay_mask) if mask]
            if decayed:
                torch._foreach_mul_(decayed, decay_multiplier)
            torch._foreach_add_(parameters, grad_list, alpha=-1.0)
            if self.validate:
                for parameter in parameters:
                    if not torch.isfinite(parameter).all():
                        raise OptimizerError("non-finite parameter after update")

    # -- state ------------------------------------------------------------
    def align_dtype(self) -> None:
        """Cast moments to the current parameter dtype after a model cast."""

        for name, parameter in self.parameters.items():
            if (
                self.first[name].dtype != parameter.dtype
                or self.first[name].device != parameter.device
            ):
                self.first[name] = self.first[name].to(
                    device=parameter.device, dtype=parameter.dtype
                )
            if (
                self.second[name].dtype != parameter.dtype
                or self.second[name].device != parameter.device
            ):
                self.second[name] = self.second[name].to(
                    device=parameter.device, dtype=parameter.dtype
                )

    def state_dict(self) -> dict[str, object]:
        return {
            "config": self.config.__dict__.copy(),
            "step": self.step_count,
            "first": {name: tensor.detach().cpu() for name, tensor in self.first.items()},
            "second": {name: tensor.detach().cpu() for name, tensor in self.second.items()},
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        config = AdamWConfig(**state["config"])  # type: ignore[arg-type]
        config.validate()
        if config != self.config:
            raise OptimizerError("optimizer configuration mismatch")
        if set(state["first"]) != set(self.parameters) or set(state["second"]) != set(
            self.parameters
        ):
            raise OptimizerError("optimizer parameter layout mismatch")
        for name, parameter in self.parameters.items():
            first = state["first"][name].to(
                dtype=parameter.dtype, device=parameter.device
            )
            second = state["second"][name].to(
                dtype=parameter.dtype, device=parameter.device
            )
            if first.shape != parameter.shape or second.shape != parameter.shape:
                raise OptimizerError("optimizer tensor shape mismatch")
            if not torch.isfinite(first).all() or not torch.isfinite(second).all():
                raise OptimizerError("non-finite optimizer moments")
            if (second < 0).any():
                raise OptimizerError("negative second moment")
            self.first[name] = first.clone()
            self.second[name] = second.clone()
        self.step_count = int(state["step"])

    # -- update -----------------------------------------------------------
    def step(self, lr: float) -> None:
        if not (math.isfinite(lr) and lr >= 0.0):
            raise OptimizerError("invalid learning rate")
        decay_multiplier = 1.0 - lr * self.config.weight_decay
        if not (math.isfinite(decay_multiplier) and decay_multiplier >= 0.0):
            raise OptimizerError("invalid decay multiplier")
        gradients: dict[str, torch.Tensor] = {}
        for name, parameter in self.parameters.items():
            gradient = parameter.grad
            if gradient is None:
                raise OptimizerError(f"missing gradient for {name!r}")
            if gradient.shape != parameter.shape:
                raise OptimizerError(f"gradient shape mismatch for {name!r}")
            gradients[name] = gradient
        # Exact global norm: concatenate all gradients, no per-tensor clamping.
        # A single norm also detects NaN/Inf in any gradient without per-tensor
        # host synchronizations.
        norm = torch.linalg.vector_norm(
            torch.cat([gradient.reshape(-1) for gradient in gradients.values()])
        )
        norm_value = float(norm)
        if not math.isfinite(norm_value):
            raise OptimizerError("non-finite gradient norm")
        clip = (
            min(1.0, self.config.max_grad_norm / norm_value)
            if norm_value > 0
            else 1.0
        )
        step = self.step_count + 1
        correction1 = 1.0 - self.config.beta1**step
        correction2 = 1.0 - self.config.beta2**step
        if (
            self.foreach
            and len(self.parameters) > 0
            and all(parameter.is_cuda for parameter in self.parameters.values())
            and all(
                parameter.dtype == torch.float32
                for parameter in self.parameters.values()
            )
        ):
            self._step_foreach(
                lr, gradients, clip, decay_multiplier, correction1, correction2
            )
            self.step_count = step
            self.last_grad_norm = norm_value
            self.last_clip = clip
            return
        with torch.no_grad():
            for name, parameter in self.parameters.items():
                gradient = gradients[name] * clip
                first = self.first[name]
                second = self.second[name]
                first.mul_(self.config.beta1).add_(gradient, alpha=1.0 - self.config.beta1)
                second.mul_(self.config.beta2).addcmul_(
                    gradient, gradient, value=1.0 - self.config.beta2
                )
                corrected_first = first / correction1
                corrected_second = second / correction2
                update = corrected_first / (corrected_second.sqrt() + self.config.epsilon)
                if self.decay[name]:
                    parameter.mul_(decay_multiplier)
                parameter.add_(update, alpha=-lr)
                if self.validate and not torch.isfinite(parameter).all():
                    raise OptimizerError(f"non-finite parameter after update: {name!r}")
        self.step_count = step
        self.last_grad_norm = norm_value
        self.last_clip = clip


@dataclass(frozen=True)
class ScheduleConfig:
    peak_lr: float = 3.0e-4
    min_lr: float = 3.0e-5
    warmup_steps: int = 200
    total_steps: int = 100_000
    start_step: int = 0


class CosineSchedule:
    """Linear warmup then cosine decay; stateless and explicit in checkpoints."""

    def __init__(self, config: ScheduleConfig):
        if config.peak_lr < 0 or config.min_lr < 0 or config.min_lr > config.peak_lr:
            raise OptimizerError("invalid learning-rate bounds")
        if config.warmup_steps < 0 or config.total_steps <= config.warmup_steps:
            raise OptimizerError("invalid schedule horizon")
        self.config = config
        self.step = config.start_step

    def state_dict(self) -> dict[str, object]:
        return {"config": self.config.__dict__.copy(), "step": self.step}

    def load_state_dict(self, state: dict[str, object]) -> None:
        config = ScheduleConfig(**state["config"])  # type: ignore[arg-type]
        if config != self.config:
            raise OptimizerError("schedule configuration mismatch")
        self.step = int(state["step"])

    def learning_rate(self, step: int | None = None) -> float:
        step = self.step if step is None else step
        warmup = self.config.warmup_steps
        if warmup > 0 and step < warmup:
            return self.config.peak_lr * (step + 1) / warmup
        # Reach the floor exactly at total_steps - 1.
        span = max(1, self.config.total_steps - 1 - warmup)
        progress = min(1.0, max(0.0, (step - warmup) / span))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.config.min_lr + (self.config.peak_lr - self.config.min_lr) * cosine

    def advance(self) -> float:
        lr = self.learning_rate()
        self.step += 1
        return lr
