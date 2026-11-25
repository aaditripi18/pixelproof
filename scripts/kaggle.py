"""Run A2 training (and E5 fine-tuning) as private Kaggle GPU notebooks.

    python scripts/kaggle.py push-code                      HEAD as the private dataset <user>/pixelproof-code
    python scripts/kaggle.py train mosaic --minutes 230     push code, start notebook pixelproof-a2-mosaic
    python scripts/kaggle.py status pixelproof-a2-mosaic
    python scripts/kaggle.py pull pixelproof-a2-mosaic      weights -> results/models/, log -> results/a2/, ledger line

Kaggle runs only committed code (push-code refuses a dirty tree), unpacked from `git archive`;
the notebook records the commit (PIXELPROOF_COMMIT; there is no git on Kaggle) and installs this
machine's Pillow and NumPy versions, so training crops are rendered exactly as the local
evaluation renders them. The CLI reads its own credentials; this script never does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("PIXELPROOF_KAGGLE_USER", "aadityae5545454")
CODE = "pixelproof-code"
WEIGHTS = "pixelproof-weights"
PINS = [f"pillow=={version('pillow')}", f"numpy=={version('numpy')}"]


def kaggle(*args: str, check: bool = True, timeout: int = 3600) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "kaggle", *args]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**os.environ, "PYTHONUTF8": "1"}, timeout=timeout)
    except subprocess.TimeoutExpired:
        r = subprocess.CompletedProcess(cmd, 1, "", f"timed out after {timeout} s")
    if check and r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args[:2])} failed:\n{r.stdout}{r.stderr}")
    return r


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def push_code() -> str:
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("commit first: Kaggle runs only committed code")
    sha = git("rev-parse", "--short", "HEAD")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        archive = d / "pixelproof.zip.bin"  # Kaggle unpacks .zip uploads; the same bytes under another name
        subprocess.run(["git", "archive", "--format=zip", "--prefix=pixelproof/", "-o", str(archive), "HEAD"],
                       cwd=ROOT, check=True)
        (d / "COMMIT").write_text(sha + "\n", encoding="utf-8")
        (d / "dataset-metadata.json").write_text(json.dumps(
            {"title": CODE, "id": f"{USER}/{CODE}", "licenses": [{"name": "other"}]}), encoding="utf-8")
        if kaggle("datasets", "status", f"{USER}/{CODE}", check=False).returncode == 0:
            kaggle("datasets", "version", "-p", str(d), "-m", f"code {sha}")
        else:
            kaggle("datasets", "create", "-p", str(d))  # private unless --public
    for _ in range(90):  # Kaggle can report ready before it serves the new version
        with tempfile.TemporaryDirectory() as d:
            r = kaggle("datasets", "download", f"{USER}/{CODE}", "-f", "COMMIT", "-p", d, check=False)
            got = [p for p in Path(d).rglob("*") if p.is_file()]
            if r.returncode == 0 and got:
                data = got[0].read_bytes()
                if data[:2] == b"PK":
                    with zipfile.ZipFile(got[0]) as z:
                        data = z.read(z.namelist()[0])
                if data.decode().strip() == sha:
                    print(f"Kaggle serves code {sha}", flush=True)
                    return sha
        time.sleep(10)
    sys.exit("Kaggle did not serve the new code within 15 minutes")


def notebook(sha: str, train_args: str, init: str | None = None, module: str = "experiments.train_a2",
             out_flag: str = "--out", out: str = "/kaggle/working/out") -> str:
    init_line = (f'init = ["--init", glob.glob("/kaggle/input/**/{init}", recursive=True)[0]]\n' if init
                 else "init = []\n")
    return f'''import os, subprocess, sys, zipfile, glob
{init_line}src = glob.glob("/kaggle/input/**/pixelproof.zip.bin", recursive=True)[0]
zipfile.ZipFile(src).extractall("/tmp/code")
code = "/tmp/code/pixelproof"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", {", ".join(repr(p) for p in PINS)}], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", code], check=True)
env = {{**os.environ, "PIXELPROOF_COMMIT": "{sha}", "PYTHONUNBUFFERED": "1"}}
r = subprocess.run([sys.executable, "-m", "{module}", {train_args}, *init, "{out_flag}", "{out}"],
                   cwd=code, env=env)
sys.exit(r.returncode)
'''


def push_weights(paths: list[str]) -> None:
    """Trained weights as the private dataset <user>/pixelproof-weights (E5 fine-tunes from them)."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for p in paths:
            shutil.copy2(p, d / Path(p).name)
        (d / "dataset-metadata.json").write_text(json.dumps(
            {"title": WEIGHTS, "id": f"{USER}/{WEIGHTS}", "licenses": [{"name": "other"}]}), encoding="utf-8")
        if kaggle("datasets", "status", f"{USER}/{WEIGHTS}", check=False).returncode == 0:
            kaggle("datasets", "version", "-p", str(d), "-m", "weights")
        else:
            kaggle("datasets", "create", "-p", str(d))
    print(f"uploaded {USER}/{WEIGHTS}")


def start(name: str, sha: str, train_args: str, init: str | None = None, source: str | None = None,
          gpu: bool = True) -> None:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "run.py").write_text(source or notebook(sha, train_args, init), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/{name}", "title": name, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [f"{USER}/{CODE}"] + ([f"{USER}/{WEIGHTS}"] if init else []), "competition_sources": [],
            "kernel_sources": []}), encoding="utf-8")
        r = kaggle("kernels", "push", "-p", str(d), check=False)
    reply = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        if any(s in reply for s in NETWORK_ERRORS):
            raise Offline(reply.splitlines()[-1] if reply else "no reply")
        sys.exit(f"kaggle kernels push failed:\n{reply}")
    if "error" in reply.lower():  # the CLI exits 0 even when Kaggle refuses the push
        raise PushRefused(reply.splitlines()[-1])
    print(f"started {USER}/{name} at code {sha}", flush=True)


class PushRefused(RuntimeError):
    """Kaggle refused a notebook push (e.g. 'Maximum batch CPU session count of 5 reached')."""


class Offline(PushRefused):
    """The push never reached Kaggle (no network): the queue waits and retries, like a refusal."""


NETWORK_ERRORS = ("NameResolutionError", "getaddrinfo failed", "Max retries exceeded", "ConnectionError",
                  "Connection aborted", "timed out after")


def shard_name(exp: str, i: int, n: int) -> str:
    return f"pixelproof-{exp}-a1-{i}of{n}"


def start_shards(exp: str, n: int, hours: float, only: list[int] | None = None, wait: int = 600) -> None:
    """Stage a1 of a map as n CPU notebooks (4 cores, no GPU quota), each stopping new cells after `hours`.

    Kaggle runs at most 5 CPU sessions at once: a refused shard is retried every `wait` seconds until it starts.
    """
    sha = push_code()
    pending = list(only if only is not None else range(n))
    while pending:
        i = pending[0]
        args = ", ".join(repr(x) for x in [exp, "--stage", "a1", "--shard", f"{i}/{n}", "--workers", "4",
                                           "--deadline-hours", str(hours)])
        src = notebook(sha, args, module="experiments.run_map", out_flag="--out-dir", out="/kaggle/working/a1")
        try:
            start(shard_name(exp, i, n), sha, "", source=src, gpu=False)
            pending.pop(0)
        except PushRefused as err:
            print(f"{time.strftime('%H:%M')} {shard_name(exp, i, n)} waits: {err}", flush=True)
            time.sleep(wait)


def pull_shards(exp: str, n: int) -> None:
    dest = ROOT / "results" / "a1"
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        name = shard_name(exp, i, n)
        st = status(name)
        if "COMPLETE" not in st:
            print(f"{name}: {st}")
            continue
        with tempfile.TemporaryDirectory() as d:
            kaggle("kernels", "output", f"{USER}/{name}", "-p", d, timeout=3600)
            got = list(Path(d).rglob(f"{exp}.shard{i}of{n}.jsonl"))
            if not got:
                print(f"{name}: no rows in the output")
                continue
            shutil.copy2(got[0], dest / got[0].name)
            print(f"{name}: {len(got[0].read_text(encoding='utf-8').splitlines())} cells")


def status(name: str) -> str:
    r = kaggle("kernels", "status", f"{USER}/{name}", check=False)
    out = (r.stdout + r.stderr).strip().splitlines()
    return out[-1] if out else ""


def pull(name: str) -> None:
    sys.path.insert(0, str(ROOT))
    from experiments import ledger
    with tempfile.TemporaryDirectory() as d:
        kaggle("kernels", "output", f"{USER}/{name}", "-p", d, timeout=7200)
        d = Path(d)
        logs = list(d.rglob("a2_*_train.json"))
        if not logs:
            sys.exit(f"{name}: no training log in the output (see {USER}/{name} on Kaggle)")
        models = ROOT / "results" / "models"
        models.mkdir(parents=True, exist_ok=True)
        (ROOT / "results" / "a2").mkdir(parents=True, exist_ok=True)
        for log in logs:
            info = json.loads(log.read_text(encoding="utf-8"))
            weights = log.with_name(log.name.replace("_train.json", ".pt"))
            tag = name.removeprefix("pixelproof-")
            dest = models / f"{tag}.pt"
            shutil.copy2(weights, dest)
            shutil.copy2(log, ROOT / "results" / "a2" / f"{tag}_train.json")
            digest = hashlib.sha256(dest.read_bytes()).hexdigest()
            ledger.record(f"train_{tag}", {k: info[k] for k in ("op", "batch", "lr", "fixed", "init")},
                          {k: info[k] for k in ("steps", "params", "best_dev_greedy_char_acc", "device", "torch")},
                          {"weights_sha256": digest, "kaggle_kernel": f"{USER}/{name}"},
                          git={"commit": info["commit"], "dirty": False, "where": "kaggle"})
            print(f"{tag}: {info['steps']} steps, best dev greedy char acc {info['best_dev_greedy_char_acc']:.4f}, "
                  f"weights {digest[:12]}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("push-code")
    t = sub.add_parser("train")
    t.add_argument("op", choices=("mosaic", "blur"))
    t.add_argument("--minutes", type=float, required=True)
    t.add_argument("--name", default=None)
    t.add_argument("--extra", default="", help="more train_a2 arguments, e.g. '--batch 192'")
    t.add_argument("--fixed", default=None, help="E5: JSON of the one setting to fine-tune on")
    t.add_argument("--init", default=None, help="E5: weights file name in the weights dataset")
    sub.add_parser("push-weights").add_argument("paths", nargs="+")
    sh = sub.add_parser("shards")
    sh.add_argument("exp")
    sh.add_argument("n", type=int)
    sh.add_argument("--hours", type=float, default=10.5)
    sh.add_argument("--only", default=None, help="comma-separated shard numbers to start")
    ps = sub.add_parser("pull-shards")
    ps.add_argument("exp")
    ps.add_argument("n", type=int)
    for c in ("status", "pull"):
        sub.add_parser(c).add_argument("name")
    a = ap.parse_args(argv)
    if a.cmd == "push-code":
        push_code()
    elif a.cmd == "train":
        sha = push_code()
        args = ["--op", a.op, "--minutes", str(a.minutes), *a.extra.split()]
        if a.fixed:
            args += ["--fixed", a.fixed]
        start(a.name or f"pixelproof-a2-{a.op}", sha, ", ".join(repr(x) for x in args), a.init)
    elif a.cmd == "push-weights":
        push_weights(a.paths)
    elif a.cmd == "shards":
        start_shards(a.exp, a.n, a.hours, [int(x) for x in a.only.split(",")] if a.only else None)
    elif a.cmd == "pull-shards":
        pull_shards(a.exp, a.n)
    elif a.cmd == "status":
        print(status(a.name))
    else:
        pull(a.name)


if __name__ == "__main__":
    main()
