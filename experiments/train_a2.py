"""Train A2 (PLAN.md, "Attacks"): one CRNN per operator on synthetic redacted crops.

    python -m experiments.train_a2 --op mosaic --minutes 170 --out out/        (Kaggle GPU)
    python -m experiments.train_a2 --op blur --steps 20 --batch 8 --out tmp/   (smoke test, CPU)

Training crops: strings from the `train` stream (disjoint from dev and held-out by hash
bucket), one of the 6 dev fonts, font size 11-30 px, random theme and paddings, the
operator's whole parameter range (mosaic block 2-26 px with a random grid offset, blur
sigma 0.5-13 px), and JPEG on half of them (quality 30-95). Model selection: greedy
character accuracy on a fixed dev set (2,000 crops over the same ranges), checked every
`--eval-every` steps; the best weights are saved in float16.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from pixelproof import metrics as M, render as R, strings as S
from pixelproof.attacks import learned as L

KINDS = S.TYPES


def draw_params(op: str, rng: np.random.Generator) -> tuple[float, int | None, int, str, str]:
    kind = KINDS[rng.integers(len(KINDS))]
    font_id = R.DEV_FONTS[rng.integers(len(R.DEV_FONTS))]
    size = int(rng.integers(11, 31))
    param = float(rng.integers(2, 27)) if op == "mosaic" else float(np.round(rng.uniform(0.5, 13.0), 2))
    jpeg = None if rng.random() < 0.5 else int(rng.integers(30, 96))
    return param, jpeg, size, font_id, kind


def draw_fixed(fixed: dict, rng: np.random.Generator) -> tuple[float, int | None, int, str, str]:
    """E5: one (kind, size, font, jpeg) setting; `param` is one value or a list drawn from uniformly."""
    ps = fixed["param"] if isinstance(fixed["param"], list) else [fixed["param"]]
    return float(ps[rng.integers(len(ps))]), fixed["jpeg"], fixed["size"], fixed["font_id"], fixed["kind"]


def make_sample(op: str, split: str, rng: np.random.Generator, fixed: dict | None = None):
    """A training crop. `fixed` travels with the dataset, so every DataLoader worker draws from it whether the
    workers are forked (Linux) or spawned (Windows, macOS)."""
    param, jpeg, size, font_id, kind = draw_fixed(fixed, rng) if fixed else draw_params(op, rng)
    text = S.draw(kind, split, rng)
    s = R.draw_sample(text, kind, font_id, size, op, param, jpeg, rng)
    return L.preprocess(s.image()), text


def collate(batch):
    import torch
    xs, texts = zip(*batch)
    w = max(x.shape[2] for x in xs)
    w = int(math.ceil(w / L.STRIDE) * L.STRIDE)
    out = np.zeros((len(xs), 1, L.HEIGHT, w), np.float32)
    for i, x in enumerate(xs):
        out[i, :, :, :x.shape[2]] = x
    targets = [L.encode(t) for t in texts]
    return (torch.from_numpy(out), torch.tensor([i for t in targets for i in t], dtype=torch.long),
            torch.tensor(L.out_lengths([x.shape[2] for x in xs]), dtype=torch.long),
            torch.tensor([len(t) for t in targets], dtype=torch.long), list(texts))


try:
    import torch as _torch

    class StreamDataset(_torch.utils.data.IterableDataset):
        """Endless training crops; each DataLoader worker draws from its own seeded stream."""

        def __init__(self, op: str, seed: int, fixed: dict | None = None):
            self.op, self.seed, self.fixed = op, seed, fixed

        def __iter__(self):
            info = _torch.utils.data.get_worker_info()
            rng = np.random.default_rng([self.seed, info.id if info else 0])
            while True:
                yield make_sample(self.op, "train", rng, self.fixed)
except ImportError:  # torch is optional: generation helpers above work without it
    StreamDataset = None


def dev_set(op: str, n: int = 2000, seed: int = 4242, fixed: dict | None = None) -> list:
    """The checkpoint is chosen on dev strings drawn like the training crops (an E5 specialist: its one setting)."""
    rng = np.random.default_rng(seed)
    return [make_sample(op, "dev", rng, fixed) for _ in range(n)]


def greedy(logp: np.ndarray) -> str:
    best = logp.argmax(-1)
    out, prev = [], None
    for b in best:
        if b != prev and b != L.BLANK:
            out.append(L.CHARS[b])
        prev = b
    return "".join(out)


def evaluate(model, dev, device, batch: int = 64) -> float:
    import torch
    model.eval()
    accs = []
    with torch.no_grad():
        for i in range(0, len(dev), batch):
            x, _, lens, _, texts = collate(dev[i:i + batch])
            lp = model(x.to(device)).float().cpu().numpy()
            accs += [M.char_accuracy(greedy(o[:n]), t) for o, n, t in zip(lp, lens.tolist(), texts)]
    model.train()
    return float(np.mean(accs))


def main(argv=None) -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=("mosaic", "blur"), required=True)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--dev-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="start from these weights (E5 fine-tuning)")
    ap.add_argument("--fixed", default=None, help='E5: JSON {"kind","size","font_id","param","jpeg"} to train on only')
    a = ap.parse_args(argv)
    if not (a.minutes or a.steps):
        raise SystemExit("give --minutes or --steps")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    fixed = json.loads(a.fixed) if a.fixed else None
    model = build = L.build_model().to(device)
    if a.init:
        state = torch.load(a.init, map_location=device, weights_only=True)
        model.load_state_dict({k: v.float() for k, v in state.items()})
    n_params = sum(p.numel() for p in build.parameters())
    dev = dev_set(a.op, a.dev_n, fixed=fixed)
    loader = torch.utils.data.DataLoader(StreamDataset(a.op, a.seed, fixed), batch_size=a.batch, collate_fn=collate,
                                         num_workers=a.workers, persistent_workers=a.workers > 0,
                                         prefetch_factor=4 if a.workers else None)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    ctc = torch.nn.CTCLoss(blank=L.BLANK, zero_infinity=True)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    t0, step, best, log = time.time(), 0, -1.0, []
    total = a.steps or 10 ** 9
    for x, y, xl, yl, _ in loader:
        frac = (time.time() - t0) / (a.minutes * 60) if a.minutes else step / total
        if frac >= 1 or step >= total:
            break
        lr = a.lr * min(1.0, step / 500) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))  # warmup + cosine
        for gp in opt.param_groups:
            gp["lr"] = lr
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            lp = model(x.to(device))
        loss = ctc(lp.float().permute(1, 0, 2), y, xl, yl)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % a.eval_every == 0:
            acc = evaluate(model, dev, device)
            log.append({"step": step, "minutes": round((time.time() - t0) / 60, 1), "loss": loss.item(),
                        "dev_greedy_char_acc": acc, "lr": lr})
            print(json.dumps(log[-1]), flush=True)
            if acc > best:
                best = acc
                torch.save({k: v.half() for k, v in model.state_dict().items()}, out / f"a2_{a.op}.pt")
    acc = evaluate(model, dev, device)
    log.append({"step": step, "minutes": round((time.time() - t0) / 60, 1), "dev_greedy_char_acc": acc, "final": True})
    if acc > best:
        best = acc
        torch.save({k: v.half() for k, v in model.state_dict().items()}, out / f"a2_{a.op}.pt")
    (out / f"a2_{a.op}_train.json").write_text(json.dumps(
        {"op": a.op, "commit": os.environ.get("PIXELPROOF_COMMIT", "local"), "steps": step, "batch": a.batch, "lr": a.lr, "params": n_params, "best_dev_greedy_char_acc": best,
         "device": device, "torch": torch.__version__, "fixed": a.fixed, "init": bool(a.init), "log": log}, indent=1),
        encoding="utf-8")
    print(f"done: {step} steps, best dev greedy char acc {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
