"""The example in examples/ does what its README says."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kernel_judge import Candidate, preflight, settings
from kernel_judge.selftest import check_task
from kernel_judge.storage.sqlite import SqliteStore
from kernel_judge.tasks.base import load_task
from tests.helpers import judge_candidate

EXAMPLE = Path(__file__).parents[1] / "examples" / "residual_gelu"
KERNELS = sorted((EXAMPLE / "kernels").glob("*.json"))


@pytest.fixture
def example():
    with settings.using(settings.load(EXAMPLE / "kernel_judge.toml")) as s:
        yield s


def test_example_task_is_sound(example):
    task = load_task("residual_gelu")
    assert check_task(task, verbose=False) == []
    assert "{{" not in task.readme() and "gelu(y[i])" in task.readme()


def test_example_kernels_compile(example):
    assert len(KERNELS) == 2
    for f in KERNELS:
        r = preflight.run(preflight.normalize(Candidate.load(f).to_dict()))
        assert r["ok"], f"{f.name}: {r.get('detail')}"


@pytest.mark.gpu
def test_gpu_example_verdicts(example, tmp_path):
    store = SqliteStore(tmp_path / "judge.db")
    good = judge_candidate(Candidate.load(EXAMPLE / "kernels" / "fused.json"), store)
    assert good["verdict"] == "ACCEPT" and good["speedup"] > 1, good["summary"]
    assert json.loads(good["result"])["checks"]["no_spills"]["local_bytes"] == {"residual_gelu": 0}
    wrong = judge_candidate(Candidate.load(EXAMPLE / "kernels" / "skips_tail.json"), store)
    assert (wrong["category"], wrong["public_detail"]) == ("CORRECTNESS", "hidden case failed: odd length"), wrong["summary"]
