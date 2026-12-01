"""The CI workflows stay cheap: the repository is private, so every job uses the owner's monthly allowance."""

import re
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
STANDARD = {"ubuntu-latest", "windows-latest", "macos-latest"}


def _text(name):
    """A workflow without its comments."""
    lines = (WORKFLOWS / name).read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def _triggers(text):
    block = text.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
    return re.findall(r"^  (\w+):", block, re.M)


def _jobs(text):
    return re.findall(r"^  (\w+):$", text.split("\njobs:\n", 1)[1], re.M)


def test_only_the_two_known_workflows_exist():
    assert sorted(p.name for p in WORKFLOWS.iterdir()) == ["ci.yml", "full.yml"]


def test_a_push_starts_one_linux_job_on_the_oldest_python():
    t = _text("ci.yml")
    assert _triggers(t) == ["push", "pull_request"] and "branches: [main]" in t
    assert _jobs(t) == ["test"] and "matrix" not in t
    assert re.findall(r"runs-on: (.+)", t) == ["ubuntu-latest"]
    assert re.findall(r'python-version: "(.+)"', t) == ["3.11"]
    for step in ("python -m pytest", "git diff --exit-code", "pip_audit", "bandit"):
        assert step in t
    # both triggers skip the same files, and nothing the tests or the generated pages depend on
    assert re.findall(r"paths-ignore: \[(.+)\]", t) == ["PLAN.md, CHANGELOG.md, LICENSE"] * 2


def test_the_tested_python_is_the_oldest_supported_and_gets_a_fixed_pillow():
    """Regression: on Python 3.10 pip installs Pillow 12.3.0 (42 known advisories); 13.0 needs Python 3.11."""
    p = (WORKFLOWS.parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    oldest = re.search(r'requires-python = ">=(.+?)"', p).group(1)
    assert oldest == "3.11" and f'python-version: "{oldest}"' in _text("ci.yml")
    assert f'python: ["{oldest}",' in _text("full.yml") and '"pillow>=13.0"' in p


def test_the_full_matrix_starts_only_by_hand():
    t = _text("full.yml")
    assert _triggers(t) == ["workflow_dispatch"] and _jobs(t) == ["test"]
    assert set(re.search(r"os: \[(.+)\]", t).group(1).split(", ")) == STANDARD
    assert re.search(r"python: \[(.+)\]", t).group(1) == '"3.11", "3.12", "3.13"'


def test_no_paid_runners_schedules_stored_files_or_unbounded_jobs():
    for name in ("ci.yml", "full.yml"):
        t = _text(name)
        assert all(r in STANDARD or r == "${{ matrix.os }}" for r in re.findall(r"runs-on: (.+)", t))
        for banned in ("schedule", "upload-artifact", "actions/cache", "cache:"):
            assert banned not in t, (name, banned)
        assert "cancel-in-progress: true" in t and len(re.findall(r"timeout-minutes: \d+", t)) == len(_jobs(t))
