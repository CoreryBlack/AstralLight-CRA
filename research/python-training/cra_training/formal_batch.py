"""Effective-batch arithmetic for the formal experiment, not a launch gate."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .data import PackedStream, batch_tensors
from .model import Backend, ThreeArmDecoder, causal_targets_packed
from .optimizer import AdamW, CosineSchedule
from .runtime import TrainingError


@dataclass(frozen=True)
class TokenCounts:
    allocated: int
    non_padding: int
    supervised: int
    corpus: int

    def __post_init__(self):
        values = (self.supervised, self.corpus, self.non_padding, self.allocated)
        if any(type(value) is not int for value in values) or list(values) != sorted(values) or values[0] < 0:
            raise TrainingError("invalid token counts")


@dataclass(frozen=True)
class EffectiveBatchResult:
    tokens: TokenCounts
    loss: float
    lr: float
    grad_norm: float
    clip: float


class EffectiveBatchTrainer:
    """Accumulate the supervised-token mean; discard the trainer on step failure.

    Read the complete batch into CPU tensors before backward. If preparation or
    backward fails, restore the sampler cursor. Once AdamW starts, a failed step
    can have partially changed weights or moments: only a verified checkpoint
    can recover it. A failed instance must never be checkpointed or reused.
    """

    def __init__(
        self,
        model: ThreeArmDecoder,
        optimizer: AdamW,
        scheduler: CosineSchedule,
        stream: PackedStream,
        accumulation_steps: int,
    ):
        if accumulation_steps < 1:
            raise TrainingError("accumulation_steps must be positive")
        parameters = dict(model.named_parameters())
        if parameters.keys() != optimizer.parameters.keys() or any(
            parameter is not optimizer.parameters[name] for name, parameter in parameters.items()
        ):
            raise TrainingError("optimizer must own the model parameters")
        self.device = next(iter(parameters.values())).device
        state = (*parameters.values(), *optimizer.first.values(), *optimizer.second.values())
        if any(tensor.dtype != torch.float32 or tensor.device != self.device for tensor in state):
            raise TrainingError("strict step requires same-device FP32 parameters and moments")
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.stream = stream
        self.accumulation_steps = accumulation_steps
        self.failed = False
        self._backend = Backend("fp32")
        self._check_state()

    @torch.no_grad()
    def _check_state(self) -> None:
        for state in (self.optimizer.parameters, self.optimizer.first, self.optimizer.second):
            if not bool(torch.stack([torch.isfinite(tensor).all() for tensor in state.values()]).all()):
                raise TrainingError("non-finite parameter or optimizer moment")

    def _prepare_batch(self):
        before = self.stream.checkpoint()
        batches = []
        allocated = non_padding = supervised = 0
        short_tail = False
        for _ in range(self.accumulation_steps):
            rows = self.stream.next_batch()
            if rows is None:
                if not short_tail:
                    raise TrainingError("stream exhausted before a complete effective batch")
                break
            # The packed stream may end with fewer than rows_per_batch rows.
            # The final update consumes those complete rows as a shorter
            # effective batch; no padding rows are synthesized and no document
            # is dropped.  Supervised-token normalization is unchanged.
            if not 0 < len(rows) <= self.stream.packing.rows_per_batch:
                raise TrainingError("packed batch has an invalid row count")
            if len(rows) < self.stream.packing.rows_per_batch:
                if not batches:
                    # An update must start with at least one complete microbatch;
                    # only the tail of an otherwise complete update may be short.
                    raise TrainingError("stream exhausted before a complete effective batch")
                short_tail = True
            tokens, segments = batch_tensors(rows)
            labels = causal_targets_packed(tokens, segments)
            valid = int((labels >= 0).sum())
            allocated += tokens.numel()
            non_padding += int((segments >= 0).sum())
            supervised += valid
            batches.append((tokens, segments, labels))
            if len(rows) < self.stream.packing.rows_per_batch:
                break
        if supervised == 0:
            raise TrainingError("effective batch has no supervised tokens")
        after = self.stream.checkpoint()
        # Each original within-document edge is supervised once. Count each
        # document's first token once too, even across a replayed context cut.
        corpus = supervised + after.document - before.document
        corpus += int(after.offset > 0) - int(before.offset > 0)
        return batches, TokenCounts(allocated, non_padding, supervised, corpus)

    def step(self) -> EffectiveBatchResult:
        if self.failed:
            raise TrainingError("failed trainer must be rebuilt from a verified checkpoint")
        before = self.stream.checkpoint()
        update_started = False
        try:
            if torch.is_autocast_enabled(self.device.type):
                raise TrainingError("strict step does not permit autocast")
            batches, counts = self._prepare_batch()
            self.model.train()
            self.model.zero_grad(set_to_none=True)
            nlls = []
            # Apply the strict cuBLAS setting to backward too, not only to
            # the individual forward GEMMs dispatched by Backend.
            with self._backend.math_mode():
                for tokens, segments, labels in batches:
                    logits, _ = self.model(tokens.to(self.device), segments.to(self.device), backend=self._backend)
                    labels = labels.to(self.device)
                    mask = labels >= 0
                    nll = F.cross_entropy(logits[mask], labels[mask], reduction="sum")
                    value = float(nll.detach())
                    if not math.isfinite(value):
                        raise TrainingError("non-finite supervised loss")
                    (nll / counts.supervised).backward()
                    nlls.append(value)
                    del logits, nll
            lr = self.scheduler.learning_rate()
            update_started = True
            self.optimizer.step(lr)  # rejects a non-finite global gradient norm before clipping
            self._check_state()
            self.scheduler.advance()
        except BaseException:
            self.failed = True
            if not update_started:
                self.stream.restore(before)
            raise
        return EffectiveBatchResult(
            counts, math.fsum(nlls) / counts.supervised, lr,
            self.optimizer.last_grad_norm, self.optimizer.last_clip,
        )
