"""Training-step, gradient and multi-step comparisons on real text."""
import argparse
import copy
import hashlib
import json
import math
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from model import Decoder, compile_plan, objective


MODES = ("full", "crop", "last", "live")
SEED = 20261209
PROMPT = 512
ANSWER = 32
DEPTH = 8


def prepare_row(prompt, reply):
    p, r = prompt.encode("utf-8"), reply.encode("utf-8")
    if len(p) < PROMPT or len(r) < ANSWER:
        return None
    return list(p[-PROMPT:] + r[:ANSWER])


def read_instructions(path):
    raw = path.read_bytes()
    rows = []
    if raw.lstrip().startswith(b"["):
        text = raw.decode("utf-8", errors="ignore")
        cursor = text.index("[") + 1
        reader = json.JSONDecoder()
        while cursor < len(text):
            while cursor < len(text) and (text[cursor].isspace() or text[cursor] == ","):
                cursor += 1
            try:
                row, cursor = reader.raw_decode(text, cursor)
            except json.JSONDecodeError:
                break
            rows.append(row)
    else:
        for line in raw.splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if line != raw.splitlines()[-1]:
                    raise
    samples = []
    for row in rows:
        instruction = row.get("instruction", "")
        context = row.get("context", row.get("input", ""))
        response = row.get("response", row.get("output", ""))
        candidate = prepare_row(instruction + "\n" + context + "\nAssistant: ", response)
        if candidate is not None:
            samples.append(candidate)
        if len(samples) == 20:
            break
    if len(samples) < 20:
        raise ValueError(f"need 20 long real instructions; only {len(samples)} in snapshot")
    return torch.tensor(samples, dtype=torch.long)


def read_shakespeare(path):
    raw = path.read_bytes()
    step = len(raw) // 24
    return torch.tensor([list(raw[i * step:i * step + PROMPT + ANSWER])
                         for i in range(20)], dtype=torch.long)


def relative_error(a, b):
    max_abs = max(float((x - y).abs().max()) for x, y in zip(a, b))
    squared = sum(float(torch.sum((x.double() - y.double()) ** 2)) for x, y in zip(a, b))
    scale = sum(float(torch.sum(x.double() ** 2)) for x in a)
    return max_abs, math.sqrt(squared / max(scale, 1e-30))


def assert_same_gradients(model, tokens, y, plans):
    outcomes = {}
    for dtype in (torch.float64, torch.float32):
        gradients = {}
        for name, plan in plans.items():
            candidate = copy.deepcopy(model).to(dtype=dtype)
            loss = objective(candidate, tokens, y, plan)
            loss.backward()
            gradients[name] = (float(loss.detach()), [p.grad.detach() for p in candidate.parameters()])
        first_loss, first = gradients["full"]
        tolerance = 1e-10 if dtype == torch.float64 else 3e-6
        for name, (loss, grad) in gradients.items():
            vmax, rel = relative_error(first, grad)
            if abs(loss - first_loss) > tolerance or rel > tolerance:
                raise AssertionError(f"{dtype} {name} changed the supervised gradient")
            outcomes[f"{dtype}-{name}"] = {"loss_delta": abs(loss - first_loss),
                                                "gradient_max_abs": vmax, "gradient_relative_l2": rel}
    return outcomes


def timed_training(initial, dataset, plans):
    copies = {name: copy.deepcopy(initial) for name in plans}
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=2e-4, eps=1e-6, foreach=False)
                  for name, model in copies.items()}
    times = {name: [] for name in plans}
    trajectory = {name: [] for name in plans}
    rng = random.Random(SEED)
    for step in range(10):
        batch = dataset[2 * step:2 * step + 2]
        y = batch[:, PROMPT:PROMPT + ANSWER]
        order = list(plans)
        rng.shuffle(order)
        for mode in order:
            start = perf_counter()
            optimizer = optimizers[mode]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(copies[mode], batch, y, plans[mode])
            loss.backward()
            optimizer.step()
            elapsed = perf_counter() - start
            trajectory[mode].append(float(loss.detach()))
            if step >= 2:
                times[mode].append(1000 * elapsed)
    final_base = [p.detach() for p in copies["full"].parameters()]
    errors = {}
    for name, candidate in copies.items():
        loss_gap = max(abs(a - b) for a, b in zip(trajectory["full"], trajectory[name]))
        vmax, rel = relative_error(final_base, [p.detach() for p in candidate.parameters()])
        if loss_gap > 1e-5 or rel > 1e-5:
            raise AssertionError(f"trajectory of {name} differs materially")
        errors[name] = {"max_loss_delta": loss_gap, "final_parameter_max_abs": vmax,
                        "final_parameter_relative_l2": rel}
    return {name: {"times_ms": times[name], "median_ms": median(times[name]),
                   "losses": trajectory[name], **errors[name]} for name in copies}


def run_case(dataset, windows):
    torch.manual_seed(SEED)
    model = Decoder(depth=len(windows))
    mask = tuple(range(PROMPT - 1, PROMPT + ANSWER - 1))
    plans = {name: compile_plan(PROMPT + ANSWER, mask, windows, name) for name in MODES}
    gradients = assert_same_gradients(model, dataset[:2], dataset[:2, PROMPT:PROMPT + ANSWER], plans)
    timing = timed_training(model, dataset, plans)
    for name, plan in plans.items():
        timing[name]["input_rows"] = len(plan.positions)
        timing[name]["query_rows"] = plan.queries
        timing[name]["kv_rows"] = plan.keys
        timing[name]["per_layer_query_rows"] = [p.rows for p in plan.layers]
    return {"windows": windows, "gradients": gradients, "timing": timing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shakespeare", type=Path, required=True)
    parser.add_argument("--instructions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    reports = []
    setups = [("shakespeare", args.shakespeare, read_shakespeare)]
    if args.instructions:
        setups.append(("instruction", args.instructions, read_instructions))
    for dataset_name, path, loader in setups:
        batch = loader(path)
        for key, window in (("local32", (32,) * DEPTH), ("local64", (64,) * DEPTH),
                            ("hybrid", (32, 32, None, 32, 32, None, 32, 32))):
            case = run_case(batch, window)
            reports.append({"dataset": dataset_name, "setup": key, "source_sha256": hashlib.sha256(
                path.read_bytes()).hexdigest(), **case})
            print(dataset_name, key, "training-step medians ms",
                  {n: round(v["median_ms"], 2) for n, v in case["timing"].items()}, flush=True)
    data = {"torch": str(torch.__version__), "python": platform.python_version(), "threads": args.threads,
            "seed": SEED, "prompt_bytes": PROMPT, "answer_bytes": ANSWER, "results": reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
