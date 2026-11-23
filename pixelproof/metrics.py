"""Recovery metrics and cell verdicts (PLAN.md, "Metrics")."""

from __future__ import annotations

import math

import numpy as np

BOOT = 2000  # bootstrap resamples
LEAKY_LIFT = 0.05  # lift lower bound above this -> leaky
SAFE_LIFT = 0.02  # lift upper bound at or below this (and exact@5 = 0) -> safe


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred: str, truth: str) -> float:
    return max(0.0, 1.0 - levenshtein(pred, truth) / len(truth))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (0.0 if k == 0 else max(0.0, c - h), 1.0 if k == n else min(1.0, c + h))


def bootstrap_mean_ci(x: np.ndarray, seed: int = 0, boot: int = BOOT) -> tuple[float, float]:
    """Percentile 95% interval of the mean, resampling the entries (strings, or cells)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (boot, len(x)))
    means = x[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def score(preds: list[list[str]], truths: list[str]) -> dict:
    """preds[i] = ranked guesses (top-1 first, up to 5) for truths[i]."""
    # rounded once here, so verdicts recomputed from the ledger use exactly the recorded values
    acc = np.array([round(char_accuracy(p[0], t), 6) if p else 0.0 for p, t in zip(preds, truths)])
    e1 = sum(bool(p) and p[0] == t for p, t in zip(preds, truths))
    e5 = sum(t in p[:5] for p, t in zip(preds, truths))
    return {"n": len(truths), "char_acc": float(acc.mean()), "per_string": acc.tolist(), "exact1": e1, "exact5": e5}


def cell_verdict(attack: dict, a0: dict, seed: int = 0) -> dict:
    """leaky / partial / safe for one attack against A0 on the same strings."""
    lift = np.array(attack["per_string"]) - np.array(a0["per_string"])
    lo, hi = bootstrap_mean_ci(lift, seed)
    n = attack["n"]
    e5_lo, _ = wilson(attack["exact5"], n)
    a0_e5 = a0["exact5"] / n
    leaky = lo > LEAKY_LIFT or (attack["exact5"] > 0 and e5_lo > a0_e5)
    safe = hi <= SAFE_LIFT and attack["exact5"] == 0
    verdict = "leaky" if leaky else ("safe" if safe else "partial")
    return {"verdict": verdict, "lift": float(lift.mean()), "lift_ci": [lo, hi], "exact5_wilson_lo": e5_lo}


def combine(v1: str, v2: str) -> str:
    """Both attacks: safe only if both safe; leaky if either is leaky."""
    if "leaky" in (v1, v2):
        return "leaky"
    if v1 == v2 == "safe":
        return "safe"
    return "partial"


def threshold(values: list[float], verdicts: list[str]) -> float | None:
    """Smallest grid value such that it and every larger one are safe; None if none is (reported as '> max')."""
    order = sorted(zip(values, verdicts))
    best = None
    for v, verdict in reversed(order):
        if verdict != "safe":
            break
        best = v
    return best
