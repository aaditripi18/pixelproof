"""Run A2 training (and E5 fine-tuning) as private Kaggle GPU notebooks.

    python scripts/kaggle.py push-code                      HEAD as the private dataset <user>/pixelproof-code
    python scripts/kaggle.py train mosaic --minutes 230     push code, start notebook pixelproof-a2-mosaic
    python scripts/kaggle.py status pixelproof-a2-mosaic
    python scripts/kaggle.py pull pixelproof-a2-mosaic      weights -> results/models/, log -> results/a2/, ledger line
    python scripts/kaggle.py handoff FRIEND [--exp e5|e8]   specialist notebooks for a friend's own account
    python scripts/kaggle.py pull NAME --owner FRIEND       a friend's finished notebook (shared with this account)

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
HANDOFF = ROOT.parent / "pixelproof_handoff"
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


def write_kernel(d: Path, owner: str, name: str, source: str, gpu: bool, weights: bool) -> None:
    """run.py and kernel-metadata.json: a private notebook of `owner` reading this account's datasets."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(source, encoding="utf-8", newline="\n")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{name}", "title": name, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [f"{USER}/{CODE}"] + ([f"{USER}/{WEIGHTS}"] if weights else []),
        "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8", newline="\n")


def start(name: str, sha: str, train_args: str, init: str | None = None, source: str | None = None,
          gpu: bool = True) -> None:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write_kernel(d, USER, name, source or notebook(sha, train_args, init), gpu, bool(init))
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
    """Stage a1 of a map as n CPU notebooks (4 cores, no GPU quota), each stopping new cells after `hours`."""
    jobs = []
    for i in (only if only is not None else range(n)):
        jobs.append((shard_name(exp, i, n), [exp, "--stage", "a1", "--shard", f"{i}/{n}", "--workers", "4",
                                             "--deadline-hours", str(hours)]))
    queue(jobs, wait)


def queue(jobs: list[tuple[str, list[str]]], wait: int = 600) -> None:
    """Start each (notebook name, run_map arguments) job. Kaggle runs at most 5 CPU sessions at once: a refused
    or offline push is retried every `wait` seconds until it starts."""
    sha = push_code()
    pending = list(jobs)
    while pending:
        name, argv = pending[0]
        src = notebook(sha, ", ".join(repr(x) for x in argv), module="experiments.run_map", out_flag="--out-dir",
                       out="/kaggle/working/a1")
        try:
            start(name, sha, "", source=src, gpu=False)
            pending.pop(0)
        except PushRefused as err:
            print(f"{time.strftime('%H:%M')} {name} waits: {err}", flush=True)
            time.sleep(wait)


def slow(cell) -> bool:
    """Cells that can outlast a 12 h Kaggle session on one core (E2a: hex at blur 8 took 11.9 h, blur 12 32.6 h in
    pieces; hex mosaic 16 took 10.5 h, 20 took 11.9 h and no whole 24 px cell finished)."""
    if cell.op == "blur":
        return cell.param >= 6
    return cell.kind == "hex" and cell.param >= 16


def rest_jobs(exp: str, per: int = 4, prefix: str = "rest", skip: tuple[int, list[int]] | None = None,
              skip_cells: set[int] | None = None, pieces: int = 8) -> list[tuple[str, list[str]]]:
    """The cells of a map not yet in results/a1 (main file, shards, parts), `per` to a notebook: with one cell per
    core and no deadline, each cell has a whole 12 h session. Slowest kinds first (blur, then hex). A slow() cell
    is split into `pieces` string pieces, `per` pieces to a notebook. `skip` = (n, shards): leave out the cells of
    shards i/n still running; skip_cells: cells held by other running notebooks."""
    sys.path.insert(0, str(ROOT))
    from experiments.run_map import A1_DIR, CELLS, _load
    done = {}
    for f in sorted(A1_DIR.glob(f"{exp}*.jsonl")):
        done.update(_load(f))
    every = CELLS[exp]()
    busy = {i for k in skip[1] for i in range(k, len(every), skip[0])} if skip else set()
    busy |= skip_cells or set()
    missing = [i for i, c in enumerate(every) if c.key() not in done and i not in busy]
    missing.sort(key=lambda i: (every[i].op != "blur", every[i].kind != "hex", i))
    jobs, whole, n = [], [], 0
    for i in missing:
        if not slow(every[i]):
            whole.append(i)
            continue
        todo = [k for k in range(pieces) if f"{every[i].key()}#{k}/{pieces}" not in done]
        for j in range(0, len(todo), per):
            ids = ",".join(str(k) for k in todo[j:j + per])
            jobs.append((f"pixelproof-{exp}-a1-{prefix}{n}", [exp, "--stage", "a1", "--cells", str(i), "--pieces",
                         str(pieces), "--piece-ids", ids, "--tag", f"{prefix}{n}", "--workers", str(per)]))
            n += 1
    for j in range(0, len(whole), per):
        idx = ",".join(str(i) for i in whole[j:j + per])
        jobs.append((f"pixelproof-{exp}-a1-{prefix}{n}", [exp, "--stage", "a1", "--cells", idx, "--tag",
                                                          f"{prefix}{n}", "--workers", str(per)]))
        n += 1
    return jobs


def pull_shards(exp: str, names: list[str]) -> None:
    """Rows from finished notebooks into results/a1. A cancelled notebook (Kaggle's 12 h limit) keeps the rows
    it wrote, so those are pulled too; its missing cells go to `rest`."""
    dest = ROOT / "results" / "a1"
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        st = status(name)
        if not any(k in st for k in ("COMPLETE", "CANCEL", "ERROR")):
            print(f"{name}: {st}")
            continue
        with tempfile.TemporaryDirectory() as d:
            kaggle("kernels", "output", f"{USER}/{name}", "-p", d, timeout=3600)
            got = list(Path(d).rglob(f"{exp}.*.jsonl"))
            if not got:
                print(f"{name}: no rows in the output ({st})")
                continue
            shutil.copy2(got[0], dest / got[0].name)
            print(f"{name}: {len(got[0].read_text(encoding='utf-8').splitlines())} cells ({st.split('.')[-1]})")


def status(name: str) -> str:
    r = kaggle("kernels", "status", f"{USER}/{name}", check=False)
    out = (r.stdout + r.stderr).strip().splitlines()
    return out[-1] if out else ""


def e5_train_args(t: dict, minutes: int) -> str:
    """train_a2's arguments for an E5 target (see experiments.e5_specialist)."""
    from experiments.e5_specialist import fixed
    return ", ".join(repr(x) for x in ["--op", t["op"], "--minutes", str(minutes), "--fixed", fixed(t)])


def e5_init(op: str) -> str:
    """E5 fine-tunes the general model the maps were scored with (the continued checkpoint)."""
    return f"a2-{op}-continued.pt"


def handoff(friend: str, todo: list[dict], minutes: int, sha: str, root: Path = HANDOFF) -> list[Path]:
    """One folder per E5 target under <root>/<friend>/: the friend pushes it from their own account."""
    out = []
    for t in todo:
        d = root / friend / f"pixelproof-{t['name']}"
        write_kernel(d, friend, d.name, notebook(sha, e5_train_args(t, minutes), e5_init(t["op"])), True, True)
        out.append(d)
    return out


def public_owner(owner: str) -> str:
    """The ledger is public: it names the project's own Kaggle account, and records any other account as "friend"."""
    return owner if owner == USER else "friend"


def pull(name: str, owner: str = USER) -> None:
    sys.path.insert(0, str(ROOT))
    from experiments import ledger
    with tempfile.TemporaryDirectory() as d:
        kaggle("kernels", "output", f"{owner}/{name}", "-p", d, timeout=7200)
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
                          {"weights_sha256": digest, "kaggle_kernel": f"{public_owner(owner)}/{name}"},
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
    ps.add_argument("--rest", type=int, default=0, help="also pull the first N rest notebooks")
    rs = sub.add_parser("rest")
    rs.add_argument("exp")
    rs.add_argument("--per", type=int, default=4)
    rs.add_argument("--prefix", default="rest")
    rs.add_argument("--dry-run", action="store_true")
    rs.add_argument("--skip-shards", default=None, help="N:i,j,...: leave out cells of shards i/N still running")
    rs.add_argument("--skip-cells", default=None, help="comma-separated cells held by other running notebooks")
    rs.add_argument("--pieces", type=int, default=8)
    sub.add_parser("status").add_argument("name")
    pl = sub.add_parser("pull")
    pl.add_argument("name")
    pl.add_argument("--owner", default=USER, help="the account that ran it (a friend's)")
    ho = sub.add_parser("handoff")
    ho.add_argument("friend")
    ho.add_argument("--exp", choices=("e5", "e8"), default="e8")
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
        names = [shard_name(a.exp, i, a.n) for i in range(a.n)] + [f"pixelproof-{a.exp}-a1-rest{j}" for j in range(a.rest)]
        pull_shards(a.exp, names)
    elif a.cmd == "rest":
        skip = None
        if a.skip_shards:
            n, ks = a.skip_shards.split(":")
            skip = (int(n), [int(k) for k in ks.split(",")])
        sc = {int(x) for x in a.skip_cells.split(",")} if a.skip_cells else None
        jobs = rest_jobs(a.exp, a.per, a.prefix, skip, sc, a.pieces)
        for name, argv in jobs:
            print(name, " ".join(argv))
        if not a.dry_run:
            queue(jobs)
    elif a.cmd == "status":
        print(status(a.name))
    elif a.cmd == "handoff":
        sys.path.insert(0, str(ROOT))
        from experiments import e5_specialist, e8_specialist, ledger
        last = {line["experiment"]: line for line in ledger.read()}
        if "e1" not in last or "e1b" not in last:
            sys.exit("E1 and E1b need ledger lines first (run their final stages)")
        mod = e5_specialist if a.exp == "e5" else e8_specialist
        todo = mod.targets(last["e1"], last["e1b"])
        if not todo:
            sys.exit(f"{a.exp.upper()} has no targets: nothing to train")
        minutes = e5_specialist.minutes(len(todo)) if a.exp == "e5" else e8_specialist.MINUTES
        for d in handoff(a.friend, todo, minutes, push_code()):
            print(f"wrote {d}")
    else:
        pull(a.name, a.owner)


if __name__ == "__main__":
    main()
