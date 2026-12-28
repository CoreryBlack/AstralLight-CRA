"""Isolated, deterministic FlashCRA synthetic step and operator profiling."""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig


class Gemms(TorchDispatchMode):
    """Observe actual ATen mm/bmm operands, not inferred einsum shapes."""

    def __init__(self):
        super().__init__()
        self.phase = ""
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            a, b = args[:2]
            self.calls[self.phase, str(func), tuple(a.shape), tuple(b.shape),
                       tuple(a.stride()), tuple(b.stride()), str(a.dtype),
                       a.element_size()] += 1
        return func(*args, **(kwargs or {}))

    def report(self):
        return [dict(phase=phase, operation=op, left_shape=a, right_shape=b,
                     left_stride=sa, right_stride=sb, dtype=dtype, count=count,
                     batch=math.prod(a[:-2]), M=a[-2], N=b[-1], K=a[-1],
                     flops=2 * math.prod(a) * b[-1] * count,
                     operand_io_floor_bytes=(math.prod(a) + math.prod(b) +
                                             math.prod(a[:-1]) * b[-1]) * size * count)
                for (phase, op, a, b, sa, sb, dtype, size), count in self.calls.items()]


def fingerprint(named):
    sha = hashlib.sha256()
    for name, tensor in named:
        sha.update(name.encode() + b"\0")
        sha.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def build(args):
    cfg = config_for(args.arm, Profile.PARAM_MATCHED)
    if args.variant == "eager":
        model = ThreeArmDecoder(cfg, args.arm)
    else:
        from cra_training.flashcra import make_model
        model = make_model(cfg, args.arm, args.variant)
    model.initialize(seed=args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    tokens = torch.randint(0, cfg.vocab, (args.batch, args.context), generator=rng)
    segments = torch.zeros_like(tokens)
    if args.packed:
        segments[:] = torch.arange(args.context) // 137
        segments[:, -7:] = -1
    labels = causal_targets(tokens, segments)
    model = model.cuda()
    opt = AdamW(list(model.named_parameters()), AdamWConfig(), validate=False)
    ids = {"weights": fingerprint(sorted(model.named_parameters())),
           "batch": fingerprint((("tokens", tokens), ("segments", segments), ("labels", labels))),
           "optimizer_initial": fingerprint((*sorted(opt.first.items()), *sorted(opt.second.items())))}
    return cfg, model, opt, tokens.cuda(), segments.cuda(), labels.cuda(), ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="C0")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--variant", default="eager")
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, model, opt, tokens, segments, labels, ids = build(args)
    backend = Backend("fp32" if args.precision == "bf16_native" else args.precision)
    valid = int((segments >= 0).sum())
    supervised = int((labels >= 0).sum())
    saved = Counter()

    def pack(tensor):
        saved[str(tensor.dtype), tuple(tensor.shape), tuple(tensor.stride())] += 1
        return tensor

    def step(gemms=None):
        for param in model.parameters():
            param.grad = None
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if args.precision == "bf16_native" else contextlib.nullcontext())
        hooks = (torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x)
                 if gemms is not None else contextlib.nullcontext())
        label = torch.profiler.record_function if gemms is not None else lambda _: contextlib.nullcontext()
        started = time.perf_counter()
        events[0].record()
        if gemms is not None:
            gemms.phase = "forward"
        with hooks, label("flashcra/forward"), autocast:
            logits, _ = model(tokens, segments, backend=backend, chunk=256)
            loss = causal_loss(logits, labels)
        events[1].record()
        if gemms is not None:
            gemms.phase = "backward"
        with label("flashcra/backward"):
            loss.backward()
        events[2].record()
        if gemms is not None:
            gemms.phase = "optimizer"
        with label("flashcra/optimizer"):
            opt.step(1e-4)
        events[3].record()
        torch.cuda.synchronize()
        return dict(forward_ms=events[0].elapsed_time(events[1]),
                    backward_ms=events[1].elapsed_time(events[2]),
                    optimizer_ms=events[2].elapsed_time(events[3]),
                    total_ms=events[0].elapsed_time(events[3]),
                    wall_ms=(time.perf_counter() - started) * 1000,
                    loss=float(loss.detach()), grad_norm=float(opt.last_grad_norm))

    start = time.perf_counter()
    for _ in range(args.warmup):
        step()
    warmup_s = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    samples = [step() for _ in range(args.reps)]
    if not all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in samples):
        raise RuntimeError("non-finite benchmark step")
    med = statistics.median(r["wall_ms"] for r in samples)
    result = dict(args={**vars(args), "output": str(args.output)}, config=cfg.to_json(),
                  hashes=ids, optimizer=opt.config.__dict__, lr=1e-4,
                  accumulation_steps=1, valid_tokens=valid, supervised_tokens=supervised,
                  samples=samples, warmup_seconds=warmup_s, median_wall_ms=med,
                  tokens_per_second=valid * 1000 / med,
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.profile:
        gemms = Gemms()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True, profile_memory=True) as profiler:
            with gemms:
                step(gemms)
        trace = args.output.with_suffix(".trace.json.gz")
        profiler.export_chrome_trace(str(trace))
        events = profiler.events()
        cuda = [event for event in events if event.device_type == torch.autograd.DeviceType.CUDA]
        counts = Counter(event.name for event in cuda)
        kernels = [(name, count) for name, count in counts.most_common() if not name.startswith(("Memcpy", "Memset"))]
        sizes = {str(d): torch.empty((), dtype=d).element_size()
                 for d in (torch.float64, torch.float32, torch.bfloat16, torch.float16,
                           torch.int64, torch.int32, torch.uint8, torch.bool)}
        info = dict(trace=trace.name, aten_gemms=gemms.report(), kernel_launches=sum(n for _, n in kernels),
                    top_kernel_symbols=kernels[:30],
                    cpu_synchronizations=dict(Counter(e.name for e in events if "Synchronize" in e.name)),
                    saved_tensor_logical_bytes=sum(math.prod(shape) * sizes.get(dtype, 0) * n
                                                   for (dtype, shape, _), n in saved.items()),
                    saved_tensor_shapes=[dict(dtype=d, shape=s, stride=st, save_references=n)
                                         for (d, s, st), n in saved.most_common()],
                    operators=[dict(name=e.key, count=e.count,
                                    self_cpu_us=e.self_cpu_time_total,
                                    self_device_us=e.self_device_time_total)
                               for e in sorted(profiler.key_averages(), key=lambda e: e.self_device_time_total,
                                               reverse=True)[:50]])
        args.output.with_suffix(".profile.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{args.arm} B{args.batch} T{args.context} {args.variant} {args.precision}: "
          f"{result['tokens_per_second']:.1f} tok/s, allocated {result['peak_allocated']/1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
