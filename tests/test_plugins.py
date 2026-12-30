"""Plug-ins and settings, used the way a user would: files outside the package, named in kernel_judge.toml."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from kernel_judge import gpu, integrity, plugins, preflight, settings
from kernel_judge.selftest import check_task
from kernel_judge.storage.sqlite import SqliteStore
from kernel_judge.tasks.base import available_tasks, load_task
from tests.helpers import judge_candidate

HERE = Path(__file__).parent / "sample_plugins"
TASK = f"{HERE / 'scale_add.py'}:TASK"
LAUNCHER = """def launch(k, x, out):
    n = x.shape[0]
    k.f(grid=min(cdiv(n, 256), NUM_SMS * 16), block=256, args=[x, out, i64(n)])
"""


def kernel(body: str, **changes) -> dict:
    src = ('extern "C" __global__ void f(const float* x, float* o, long long n) {\n'
           "  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;"
           " i += (long long)gridDim.x * blockDim.x)\n    o[i] = " + body + ";\n}")
    return {"task": "scale_add", "cuda_source": src, "kernel_names": ["f"], "launcher": LAUNCHER, "mode": "full",
            "nvrtc_options": [], **changes}


@pytest.fixture
def with_task():
    with settings.using(settings.Settings(tasks=(TASK,))) as s:
        yield s


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_settings_file(tmp_path, monkeypatch):
    (tmp_path / "t.py").write_text("")
    f = _write(tmp_path / "kernel_judge.toml", 'data_dir = "out"\ntasks = ["t.py:TASK", "pkg.mod:TASK"]\n')
    monkeypatch.delenv("KF_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    with settings.using(settings.load()) as s:                     # found in the current folder
        assert s.tasks == (f"{tmp_path.resolve() / 't.py'}:TASK", "pkg.mod:TASK")
        assert settings.data_dir() == tmp_path.resolve() / "out"
        assert settings.Settings(**json.loads(json.dumps(s.to_dict()))) == s      # how the GPU process gets them
        monkeypatch.setenv("KF_DATA_DIR", str(tmp_path / "env"))
        assert settings.data_dir() == tmp_path.resolve() / "env"
    monkeypatch.chdir(HERE)
    monkeypatch.setenv("KF_SETTINGS", str(f))
    assert settings.load() == s


@pytest.mark.parametrize("text, message", [('task = ["a.py:T"]', "unknown settings task"),
                                           ('tasks = ["a.py"]', "must look like"), ('tasks = "a.py:T"', "must be a list")])
def test_bad_settings_are_explained(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        settings.load(_write(tmp_path / "s.toml", text))


def test_outside_task_is_found_and_complete(with_task):
    assert "scale_add" in available_tasks() and "swiglu" in available_tasks()
    t = load_task("scale_add")
    assert t.memo_case.shape == t.profile_case.shape == (1000,) and t.max_plausible_speedup is None
    assert check_task(t, verbose=False) == []
    text = t.readme()
    assert "{{" not in text and "3 * x[i] + 1" in text and "def launch(k, x, out)" in text and "n=67108864" in text


def test_built_in_tasks_only_without_settings():
    with settings.using(settings.Settings()):
        assert "scale_add" not in available_tasks()
        with pytest.raises(KeyError, match="unknown task"):
            load_task("scale_add")


def test_installed_package_registers_its_task(monkeypatch):
    monkeypatch.setattr(plugins, "installed_tasks", lambda: [TASK])
    with settings.using(settings.Settings()):
        assert "scale_add" in available_tasks()
        assert any("scale_add.py" in k for k in integrity.manifest())
    with settings.using(settings.Settings(tasks=(TASK,))):         # registered twice is fine
        assert "scale_add" in available_tasks()


@pytest.mark.parametrize("code, message", [
    ("TASK = 3", "not a Task instance"),
    ("from kernel_judge import Task\nclass T(Task):\n    name = 'x'\nTASK = T()", "cost.. is missing"),
    ("import no_such_module_x", "no_such_module_x"),
    ("OTHER = 1", "TASK")])
def test_broken_tasks_are_explained(tmp_path, code, message):
    ref = f"{_write(tmp_path / 'bad.py', code)}:TASK"
    with settings.using(settings.Settings(tasks=(ref,))), pytest.raises(plugins.PluginError, match=message):
        available_tasks()


def test_a_task_cannot_replace_a_built_in_one(tmp_path):
    f = _write(tmp_path / "swiglu2.py", "import copy\nfrom kernel_judge.tasks.swiglu.task import TASK as T\nTASK = copy.copy(T)\n")
    with settings.using(settings.Settings(tasks=(f"{f}:TASK",))), pytest.raises(plugins.PluginError, match="two tasks"):
        available_tasks()


def test_plugin_files_are_part_of_the_manifest(tmp_path):
    for n in ("scale_add.py", "helper.py"):
        _write(tmp_path / n, (HERE / n).read_text(encoding="utf-8").replace("helper", "helper_copy"))
    (tmp_path / "helper.py").rename(tmp_path / "helper_copy.py")
    with settings.using(settings.Settings(tasks=(f"{tmp_path / 'scale_add.py'}:TASK",))):
        before = integrity.manifest()
        _write(tmp_path / "helper_copy.py", "SCALE = 4\n")
        assert [k for k in integrity.diff(before, integrity.manifest()) if "helper_copy" in k]


def test_preflight_worker_loads_the_same_plugins(with_task):
    with ProcessPoolExecutor(1, initializer=preflight.start_worker, initargs=(with_task, gpu.active())) as pool:
        r = pool.submit(preflight.run, kernel("3.f * x[i] + 1.f")).result()
    assert r["ok"], r


@pytest.mark.gpu
def test_gpu_judges_an_outside_task(with_task, tmp_path):
    c = SqliteStore(tmp_path / "judge.db")
    good = judge_candidate(kernel("3.f * x[i] + 1.f"), c)
    assert good["verdict"] == "ACCEPT" and good["speedup"] > 1, good["summary"]
    assert json.loads(good["env"])["plugins"] == [TASK]
    bad = judge_candidate(kernel("3.f * x[i]"), c)
    assert (bad["verdict"], bad["category"]) == ("REJECT", "CORRECTNESS"), bad["summary"]


# ------------------------------------------------------------------ rules and checks

EXTRAS = HERE / "extras.py"


def _extras(**names) -> settings.Settings:
    return settings.Settings(tasks=(TASK,), **{k: tuple(f"{EXTRAS}:{n}" for n in v) for k, v in names.items()})


def _raw(t_ms: float) -> dict:
    ev = {"median": t_ms, "ci_lo": t_ms, "ci_hi": t_ms, "n": 100}
    return {"status": "ok", "mode": "full", "timing": [{"key": "67108864", "shape": [1 << 26], "event": ev, "wall": ev}]}


def _finalize(t_ms: float) -> dict:
    from kernel_judge import verdicts
    return verdicts.finalize(_raw(t_ms), load_task("scale_add"), {"67108864": {"median_ms": 22.0, "measured_at": 0}}, 48.0)


def test_source_rule():
    bad = kernel("3.f * x[i] + 1.f; goto end; end:")
    with settings.using(_extras()):
        assert preflight.run(kernel("3.f * x[i] + 1.f"))["ok"]
    with settings.using(_extras(source_rules=["NoGoto"])):
        r = preflight.run(bad)
        assert (r["ok"], r["category"], r["detail"]) == (False, "STATIC", "goto is not allowed here")
        assert "__managed__" in preflight.run(kernel("1; __managed__ int g"))["detail"]    # the standard rules still run


def test_verdict_rules_add_to_the_built_in_ones():
    with settings.using(_extras()):
        assert _finalize(12.0)["verdict"] == "ACCEPT" and _finalize(12.0)["flags"] == []
    with settings.using(_extras(verdict_rules=["Mark"])):
        f = _finalize(12.0)
        assert f["verdict"] == "ACCEPT" and f["flags"] == ["HOUSE_RULES"]
    with settings.using(_extras(verdict_rules=["AtLeast100x"])):
        f = _finalize(12.0)
        assert (f["verdict"], f["category"], f["public_detail"]) == ("REJECT", "TOO_SLOW", "1.83x is below 100x")
        assert _finalize(5.0)["category"] == "PLAUSIBILITY"                  # too fast to be real wins


@pytest.mark.parametrize("names, message", [({"checks": ["NoGoto"]}, "is no Check"),
                                            ({"checks": ["NoSpills", "NoSpills"]}, "name of its own"),
                                            ({"verdict_rules": ["Missing"]}, "Missing")])
def test_wrong_plugins_are_found_before_any_job(names, message):
    with settings.using(_extras(**names)), pytest.raises(plugins.PluginError, match=message):
        plugins.verify()


@pytest.mark.gpu
def test_gpu_runs_a_plugged_in_check(tmp_path):
    with settings.using(_extras(checks=["NoSpills"])):
        job = judge_candidate(kernel("3.f * x[i] + 1.f"), SqliteStore(tmp_path / "judge.db"))
    assert job["verdict"] == "ACCEPT", job["detail"]
    raw = json.loads(job["result"])
    assert len(raw["checks"]["no_spills"]["tiny"]) == 3 and raw["checks"]["no_spills"]["timed_shapes"] == 1
    assert set(raw) >= {"cases", "memo", "profiler", "timing"}               # every built-in check ran as well


# ------------------------------------------------------------------ the judge's own parts

MACHINERY = HERE / "machinery.py"


def test_judge_uses_the_plugged_in_parts(tmp_path):
    from kernel_judge import Judge
    parts = {k: f"{MACHINERY}:{v}" for k, v in {"queue": "Lifo", "store": "TempStore", "compiler": "FakeCompiler",
                                               "clock_monitor": "NoClocks"}.items()}
    heard = []

    class Broken(plugins.Listener):
        def on_verdict(self, job):
            raise RuntimeError("listener bug")

    class Hear(plugins.Listener):
        def on_verdict(self, job):
            heard.append(job["category"])

    with settings.using(settings.Settings(data_dir=str(tmp_path), tasks=(TASK,), **parts)):
        judge = Judge(listeners=[Broken(), Hear()])
        assert type(judge.store).__name__ == "TempStore"
        a, b = judge.enqueue_baseline("softmax"), judge.enqueue_baseline("rmsnorm")
        assert judge.queue.waiting() == [b, a] and judge.position(b)["queue_position"] == 1
        v = judge.run(kernel("1.f"))                          # the fake compiler turns everything away
        assert (v.accepted, v.category, v.detail) == (False, "BUILD", "fake compiler")
        assert heard == ["BUILD"]                             # one broken listener doesn't stop the next
        assert len([k for k in judge.manifest if "machinery.py" in k]) == 1


def test_candidate_round_trip(tmp_path):
    from kernel_judge import Candidate
    d = kernel("1.f", idea="x", unknown_key=1)
    p = _write(tmp_path / "c.json", json.dumps(d))
    c = Candidate.load(p)
    assert c.idea == "x" and c.mode == "full" and Candidate.from_dict(c.to_dict()) == c


def test_public_names_all_exist():
    import kernel_judge
    assert all(getattr(kernel_judge, n) for n in kernel_judge.__all__)


def test_cli_explains_a_mistake_in_the_settings(tmp_path, monkeypatch, capsys):
    from kernel_judge import cli
    monkeypatch.setenv("KF_SETTINGS", str(_write(tmp_path / "s.toml", 'tasks = ["missing.py:TASK"]')))
    with settings.using(None):
        c = _write(tmp_path / "c.json", json.dumps(kernel("1.f")))
        assert cli.main(["run", str(c)]) == 2
    assert "missing.py" in capsys.readouterr().err
