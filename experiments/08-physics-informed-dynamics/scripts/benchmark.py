"""Controlled inference benchmark for selected models and optimization variants.

Workloads: (a) one-step `step()` for batch sizes 1/32/256/4096 and (b) a
30-step MPC preview for 32 candidates (the closed-loop planner's shape).
Each cell: 50 warm-up calls, then 300 timed calls with perf_counter_ns
(MPS synchronized around each call), reporting median and p95. Variants are
retained only if they are measured; each variant's accuracy on test_id is
measured with the same code path, so a speedup that changes predictions is
visible.

Variants: eager CPU (1 and 8 threads), TorchScript trace, dynamic int8
quantization (CPU Linear layers), MPS float32, and the width sweep.

uv run python experiments/08-physics-informed-dynamics/scripts/benchmark.py --final
"""
import argparse
import copy
import io
import json
import resource
import time

import numpy as np
import torch

from physics_informed_dynamics.dataset import load_split
from physics_informed_dynamics.evaluation import model_rollout, saturate, true_future
from physics_informed_dynamics.experiment import DATASET, RESULTS
from physics_informed_dynamics.physics import rk4_torch, rk4_torch_fused
from physics_informed_dynamics.provenance import provenance
from physics_informed_dynamics.study import WIDTHS, load_selection
from physics_informed_dynamics.training import HISTORY_MAX, load_checkpoint
from physics_informed_dynamics.windows import make_windows

WARMUP, REPEATS = 50, 300
BATCHES = (1, 32, 256, 4096)


class Traced(torch.nn.Module):
    """Wrap a traced head so `step` keeps the model's interface."""

    def __init__(self, model, example):
        super().__init__()
        self.model = model
        self.config = model.config
        frozen = copy.deepcopy(model).eval().requires_grad_(False)
        with torch.no_grad():
            self.traced = torch.jit.trace(lambda s, u: frozen.step(s, u), example)

    def step(self, s, u, c=None):
        return self.traced(s, u)

    def rollout(self, obs_h, act_h, fut):
        s, outs = obs_h[:, -1], []
        for h in range(fut.shape[1]):
            s = self.step(s, fut[:, h])
            outs.append(s)
        return torch.stack(outs, 1)

    def eval(self):
        return self


def timed(fn, device):
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    for _ in range(WARMUP):
        fn()
    sync()
    samples = []
    for _ in range(REPEATS):
        sync()
        t = time.perf_counter_ns()
        fn()
        sync()
        samples.append(time.perf_counter_ns() - t)
    a = np.array(samples) / 1e3
    return {"median_us": float(np.median(a)), "p95_us": float(np.percentile(a, 95)),
            "mean_us": float(a.mean()), "samples": len(a)}


def size_bytes(model) -> int:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes


def workloads(model, device, context_width):
    out = {}
    with torch.inference_mode():
        for b in BATCHES:
            s = torch.randn(b, 2, device=device) * torch.tensor([0.8, 2.0], device=device)
            u = torch.rand(b, device=device) * 6 - 3
            c = torch.zeros(b, context_width, device=device) if context_width else None
            r = timed(lambda: model.step(s, u, c) if c is not None else model.step(s, u), device)
            r["throughput_rows_per_s"] = b / (r["median_us"] * 1e-6)
            out[f"step_b{b}"] = r
        s = torch.zeros(32, 2, device=device)
        u = torch.rand(32, 30, device=device) * 6 - 3
        c = torch.zeros(32, context_width, device=device) if context_width else None

        def preview():
            x = s
            for h in range(30):
                x = model.step(x, u[:, h], c) if c is not None else model.step(x, u[:, h])
            return x

        out["mpc_preview_32x30"] = timed(preview, device)
    return out


def accuracy(model, windows, truth):
    pred = model_rollout(model, windows, 10)
    e = saturate(pred) - truth
    return {"rollout10_position_rmse": float(np.sqrt(np.nanmean(e[:, 9, 0] ** 2))),
            "one_step_velocity_rmse": float(np.sqrt(np.nanmean(e[:, 0, 1] ** 2)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if not args.final:
        raise SystemExit("pass --final (reads test_id for accuracy)")
    selection = load_selection(RESULTS / "selection.json")
    runs = RESULTS / "study-v1/runs"
    test = make_windows(load_split(DATASET, "test_id"), HISTORY_MAX, 10, stride=5)
    truth = true_future(test, 10)
    rows = []

    def record(name, model, device, threads, base_family, ctx=0, notes=""):
        torch.set_num_threads(threads)
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row = {"variant": name, "device": device, "threads": threads, "family": base_family,
               "parameters": sum(p.numel() for p in model.parameters()),
               "size_bytes": size_bytes(model), "notes": notes,
               "timings": workloads(model, device, ctx)}
        row["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # macOS: bytes
        row["rss_growth_bytes"] = row["peak_rss_bytes"] - rss0
        cpu_model = model if device == "cpu" else None
        if cpu_model is not None:
            torch.set_num_threads(8)
            row["accuracy_test_id"] = accuracy(cpu_model, test, truth)
        rows.append(row)
        t = row["timings"]
        print(f"{name:32s} {device:3s} t={threads} b1={t['step_b1']['median_us']:.1f}us "
              f"p95={t['step_b1']['p95_us']:.1f} mpc={t['mpc_preview_32x30']['median_us']:.0f}us "
              f"{row.get('accuracy_test_id', '')}", flush=True)

    # Physics prior alone (no network) as the compute floor.
    class Prior(torch.nn.Module):
        config = type("C", (), {"history": 0})()

        def step(self, s, u, c=None):
            return rk4_torch(s, u)

        def rollout(self, obs_h, act_h, fut):
            s, outs = obs_h[:, -1], []
            for h in range(fut.shape[1]):
                s = self.step(s, fut[:, h])
                outs.append(s)
            return torch.stack(outs, 1)

    record("rk4_prior", Prior(), "cpu", 1, "rk4")
    fused_prior = Prior()
    fused_prior.step = lambda s, u, c=None: rk4_torch_fused(s, u)
    record("rk4_prior/fused", fused_prior, "cpu", 1, "rk4")
    for fam in ("direct", "delta", "physics", "history"):
        model, _ = load_checkpoint(runs / f"main/{fam}/s0/checkpoint")
        ctx = model.config.context if fam == "history" else 0
        record(f"{fam}/eager", model, "cpu", 1, fam, ctx)
        record(f"{fam}/eager", model, "cpu", 8, fam, ctx)
        if fam == "history":
            fused = copy.deepcopy(model)
            fused.fused_prior = True
            record(f"{fam}/fused-prior", fused, "cpu", 1, fam, ctx, notes="exact affine RK4 prior")
        if torch.backends.mps.is_available():
            record(f"{fam}/eager", model.to("mps"), "mps", 1, fam, ctx)
            model = model.to("cpu")
        if fam != "history":
            ex = (torch.zeros(4, 2), torch.zeros(4))
            record(f"{fam}/torchscript", Traced(model, ex), "cpu", 1, fam)
            if model.config.uses_physics:
                fused = copy.deepcopy(model)
                fused.fused_prior = True
                record(f"{fam}/fused-prior", fused, "cpu", 1, fam, notes="exact affine RK4 prior")
                record(f"{fam}/fused-prior+torchscript", Traced(fused, ex), "cpu", 1, fam)
            engines = torch.backends.quantized.supported_engines
            try:
                if "qnnpack" in engines:
                    torch.backends.quantized.engine = "qnnpack"
                q = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                record(f"{fam}/int8-dynamic", q, "cpu", 1, fam,
                       notes=f"weights int8, activations fp32, engine={torch.backends.quantized.engine}")
            except Exception as error:  # retain the negative result
                rows.append({"variant": f"{fam}/int8-dynamic", "device": "cpu", "threads": 1,
                             "family": fam, "failed": repr(error), "supported_engines": engines})
                print(f"{fam}/int8-dynamic FAILED {error!r}", flush=True)
    width = selection["families"]["physics"]["model"]["hidden"]
    for w in WIDTHS:
        rid = f"main/physics/s0" if w == width else f"compute/physics-w{w}/s0"
        path = runs / rid / "checkpoint"
        if path.exists():
            model, _ = load_checkpoint(path)
            model.fused_prior = True
            record(f"physics/width{w}+fused", model, "cpu", 1, "physics", notes=rid)
    out = RESULTS / "benchmark-v1.json"
    out.write_text(json.dumps({"warmup": WARMUP, "repeats": REPEATS, "batches": BATCHES,
                               "rows": rows, "provenance": provenance(),
                               "conditions": "AC power, interactive apps open, no other study jobs"},
                              indent=1) + "\n")


if __name__ == "__main__":
    main()
